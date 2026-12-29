"""Offline unit tests for SwingLab Intel-endian C3D and RW3 parsers (#17914)."""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.shared.python.motion_capture import swinglab_parsers as sp

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def _make_c3d(pts: np.ndarray, labels: tuple[str, ...], **kw: Any) -> bytes:
    def p(g: int, n: str, dt: int, dm: tuple[int, ...], pl: bytes) -> bytes:
        nb = n.encode("ascii")
        if g < 0:
            return struct.pack("<bb", len(nb), g) + nb + struct.pack("<hb", 3, 0)
        b = struct.pack("<bB", dt, len(dm)) + bytes(dm) + pl + b"\x00"
        return struct.pack("<bb", len(nb), g) + nb + struct.pack("<h", 2 + len(b)) + b

    u, rate, sc = kw.get("units", "mm"), kw.get("rate", 120.0), kw.get("scale", -1.0)
    proc, na, ns = kw.get("proc", 84), kw.get("na", 2), kw.get("ns", 4)
    occ, cyc, (nt, nm, _) = kw.get("occ"), kw.get("cyc"), pts.shape
    hdr, w = bytearray(512), max(len(s) for s in labels)
    hdr[0], hdr[1] = 2, 0x50
    lraw = b"".join(s.ljust(w).encode("ascii") for s in labels)
    pm = bytearray(struct.pack("<BBBB", 1, 80, 2, proc)) + p(-1, "POINT", 0, (), b"")
    ints = [("USED", kw.get("used", nm)), ("FRAMES", kw.get("frames", nt))]
    for k, v in (*ints, ("DATA_START", 4)):
        pm += p(1, k, 2, (), struct.pack("<h", v))
    for k, v in (("SCALE", sc), ("RATE", rate)):
        pm += p(1, k, 4, (), struct.pack("<f", v))
    strs = [("UNITS", (len(u),), u.encode("ascii")), ("LABELS", (w, len(labels)), lraw)]
    for k, dm, pl in (*strs, ("X_SCREEN", (2,), b"+X"), ("Y_SCREEN", (2,), b"+Z")):
        pm += p(1, k, -1, dm, pl)
    pm += p(-2, "ANALOG", 0, (), b"") + p(2, "USED", 2, (), struct.pack("<h", na))
    pm += p(2, "RATE", 4, (), struct.pack("<f", rate * ns))
    pm += struct.pack("<bb3sh", 3, 1, b"BAD", cyc) if cyc is not None else b"\x00\x00"
    dat, f32 = bytearray(), sc <= 0.0 or not math.isfinite(sc)
    for t in range(nt):
        for m in range(nm):
            x, y, z = (float(v) for v in pts[t, m])
            if f32:
                dat += struct.pack("<4f", x, y, z, -1.0 if occ == (t, m) else 769.0)
            else:
                ix, iy, iz = round(x / sc), round(y / sc), round(z / sc)
                dat += struct.pack("<4h", ix, iy, iz, -1 if occ == (t, m) else 769)
        for s in range(ns):
            for a in range(max(na, 0)):
                v = float(t * 10 + s + a)
                dat += struct.pack("<f" if f32 else "<h", v if f32 else int(v))
    return bytes(hdr) + bytes(pm).ljust(1024, b"\x00") + bytes(dat)


def _make_rw3(pts: np.ndarray, labels: tuple[str, ...], rate: float = 120.0) -> str:
    cols = "\t".join(f"{lb}|{ax}" for lb in labels for ax in ("X", "Y", "Z"))
    rows = "\r\n".join("\t".join(f"{v:.8f}" for v in fr.ravel()) for fr in pts)
    h = f"\ufeff[Units]\r\nm\r\n[Sample Rate]\r\n{rate}\r\n[Samples]\r\n{pts.shape[0]}"
    return f"{h}\r\n[Items]\r\n{len(labels)}\r\n[Data]\r\n{cols}\r\n{rows}\r\n"


def test_matched_rw3_and_c3d_precision_float32_and_int16() -> None:
    labels = ("LASI", "RASI")
    f0 = [[0.125, -0.250, 0.910], [0.325, -0.240, 0.915]]
    pts = np.array([f0, [[0.130, -0.245, 0.912], [0.330, -0.235, 0.918]]])
    rw3 = sp.parse_rw3_text(_make_rw3(pts, labels, 120.0))
    f32 = sp.parse_c3d_bytes(_make_c3d(pts * 1000.0, labels, scale=-1.0))
    i16 = sp.parse_c3d_bytes(_make_c3d(pts * 1000.0, labels, scale=0.1))
    assert f32.marker_labels == i16.marker_labels == rw3.marker_labels == labels
    assert rw3.positions_m.shape == f32.positions_m.shape == (2, 2, 3)
    assert i16.positions_m.shape == (2, 2, 3)
    assert abs(f32.sample_rate_hz - rw3.sample_rate_hz) <= 1e-6
    assert np.max(np.abs(f32.positions_m - rw3.positions_m)) <= 1e-5
    assert np.max(np.abs(i16.positions_m - rw3.positions_m)) <= 0.5 * 0.1 * 1e-3 + 1e-6
    assert not f32.positions_m.flags.writeable and not rw3.positions_m.flags.writeable
    assert f32.analog_data is not None and f32.analog_data.shape == (2, 2, 4)
    assert f32.analog_data[1, 1, 3] == pytest.approx(14.0)
    assert f32.camera_masks is not None and int(f32.camera_masks[0, 0]) == 0x03
    assert i16.residuals is not None and i16.residuals[0, 0] == pytest.approx(1e-4)
    assert f32.advisory_screen_axes == ("+X", "+Z")


@pytest.mark.parametrize("proc", [85, 86, 0, 99])
def test_rejects_dec_sgi_and_unknown_processor_types(proc: int) -> None:
    with pytest.raises(sp.UnsupportedProcessorError):
        sp.parse_c3d_bytes(_make_c3d(np.zeros((1, 1, 3)), ("M1",), proc=proc))


def test_occluded_marker_nan_and_numeric_edge_cases() -> None:
    pts = np.array([[[100.0, 200.0, 300.0]]], dtype=np.float64)
    for sc in (-1.0, 0.1):
        occ = sp.parse_c3d_bytes(_make_c3d(pts, ("M1",), scale=sc, occ=(0, 0)))
        assert np.all(np.isnan(occ.positions_m[0, 0]))
        assert occ.residuals is not None and occ.residuals[0, 0] == -1.0
    bad = [("scale", 0.0), ("scale", math.inf), ("rate", math.nan), ("used", -1)]
    for k, v in (*bad, ("frames", -5), ("na", -2), ("units", "bad")):
        with pytest.raises(sp.ParserError):
            sp.parse_c3d_bytes(_make_c3d(pts, ("M1",), **{k: v}))


def test_rejects_truncated_cyclic_and_path_boundaries(tmp_path: Path) -> None:
    pts = np.zeros((1, 1, 3), dtype=np.float64)
    good = _make_c3d(pts, ("M1",))
    bad_blobs = [b"", b"\x00" * 511, good[:-1], _make_c3d(pts, ("M1",), cyc=0)]
    for blob in (*bad_blobs, _make_c3d(pts, ("M1",), cyc=-4)):
        with pytest.raises(sp.CorruptBinaryError):
            sp.parse_c3d_bytes(blob)
    (root := tmp_path / "sandbox").mkdir()
    (out := tmp_path / "outside.c3d").write_bytes(good)
    (ok := root / "ok.rw3").write_text(_make_rw3(pts, ("M1",)), encoding="utf-8")
    assert sp.parse_rw3_file(ok, allowed_root=root).positions_m.shape == (1, 1, 3)
    with pytest.raises(sp.PathBoundaryError):
        sp.parse_c3d_file(root / ".." / "outside.c3d", allowed_root=root)
    with pytest.raises(sp.ParserError):
        sp.parse_c3d_file(True, allowed_root=root)  # type: ignore[arg-type]
    try:
        (link := root / "escape.c3d").symlink_to(out)
    except OSError:
        return
    with pytest.raises(sp.PathBoundaryError):
        sp.parse_c3d_file(link, allowed_root=root)


def test_rw3_control_chars_nonfinite_and_raw_label_preservation() -> None:
    pts, lbl = np.zeros((1, 1, 3)), ("<b>M1</b>",)
    assert sp.parse_rw3_text(_make_rw3(pts, lbl)).marker_labels == lbl
    with pytest.raises(sp.ParserError):
        sp.parse_rw3_text(_make_rw3(pts, ("BAD\x00LBL",)))
    for tok in ("NaN", "1e400", "inf"):
        with pytest.raises(sp.ParserError):
            sp.parse_rw3_text(_make_rw3(pts, ("M1",)).replace("0.00000000", tok, 1))
