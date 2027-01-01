"""Offline unit tests for SwingLab Intel-endian C3D and RW3 parsers (#17914)."""

from __future__ import annotations

import math
import os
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
    nan_gap = kw.get("nan_gap")
    nan_gap_w4 = kw.get("nan_gap_w4", 0.0)
    nan_gap_xyz = kw.get("nan_gap_xyz", (math.nan, math.nan, math.nan))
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
    if kw.get("zero_last_offset"):
        nb = b"RATE"
        body = struct.pack("<bB", 4, 0) + struct.pack("<f", rate * ns) + b"\x00"
        pm += struct.pack("<bb", len(nb), 2) + nb + struct.pack("<h", 0) + body
    else:
        pm += p(2, "RATE", 4, (), struct.pack("<f", rate * ns))
        pm += (
            struct.pack("<bb3sh", 3, 1, b"BAD", cyc) if cyc is not None else b"\x00\x00"
        )
    dat, f32 = bytearray(), sc <= 0.0 or not math.isfinite(sc)
    for t in range(nt):
        for m in range(nm):
            x, y, z = (float(v) for v in pts[t, m])
            if f32:
                if nan_gap == (t, m):
                    dat += struct.pack("<4f", *nan_gap_xyz, nan_gap_w4)
                else:
                    dat += struct.pack("<4f", x, y, z, -1.0 if occ == (t, m) else 769.0)
            else:
                ix, iy, iz = round(x / sc), round(y / sc), round(z / sc)
                dat += struct.pack("<4h", ix, iy, iz, -1 if occ == (t, m) else 769)
        for s in range(ns):
            for a in range(max(na, 0)):
                v = float(t * 10 + s + a)
                dat += struct.pack("<f" if f32 else "<h", v if f32 else int(v))
    return bytes(hdr) + bytes(pm).ljust(1024, b"\x00") + bytes(dat)


def _make_rw3(
    pts: np.ndarray,
    labels: tuple[str, ...],
    rate: float = 120.0,
    *,
    units: str = "cms",
    declared_samples: int | None = None,
    axes: np.ndarray | None = None,
) -> str:
    channels = ("X", "Y", "Z", "Xx", "Xy", "Xz", "Yx", "Yy", "Yz")
    cols = "\t".join(f"{lb}|{ch}" for lb in labels for ch in channels) + "\t"
    nt, nm, _ = pts.shape
    if axes is None:
        axes = np.broadcast_to(
            np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float64), (nt, nm, 6)
        )
    rows = "\r\n".join(
        "\t".join(
            f"{v:.8f}"
            for m in range(nm)
            for v in (*pts[t, m].tolist(), *axes[t, m].tolist())
        )
        for t in range(nt)
    )
    samples = nt if declared_samples is None else declared_samples
    h = (
        f"\ufeff[Units]\r\n{units}\r\n[Sample Rate]\r\n{rate}\r\n"
        f"[Samples]\r\n{samples}\r\n[Items]\r\n{len(labels)}\r\n[Subitems]\r\n9"
    )
    return f"{h}\r\n[Data]\r\n{cols}\r\n{rows}\r\n"


def test_matched_rw3_and_c3d_precision_float32_and_int16() -> None:
    labels = ("LASI", "RASI")
    f0 = [[0.125, -0.250, 0.910], [0.325, -0.240, 0.915]]
    pts = np.array([f0, [[0.130, -0.245, 0.912], [0.330, -0.235, 0.918]]])
    rw3 = sp.parse_rw3_text(_make_rw3(pts * 100.0, labels, 120.0, units="cms"))
    f32 = sp.parse_c3d_bytes(_make_c3d(pts * 1000.0, labels, scale=-1.0))
    i16 = sp.parse_c3d_bytes(_make_c3d(pts * 1000.0, labels, scale=0.1))
    assert f32.marker_labels == i16.marker_labels == rw3.marker_labels == labels
    assert rw3.positions_m.shape == f32.positions_m.shape == (2, 2, 3)
    assert i16.positions_m.shape == (2, 2, 3)
    assert abs(f32.sample_rate_hz - rw3.sample_rate_hz) <= 1e-6
    assert np.max(np.abs(f32.positions_m - rw3.positions_m)) <= 1e-5
    assert np.max(np.abs(i16.positions_m - rw3.positions_m)) <= 0.5 * 0.1 * 1e-3 + 1e-6
    assert not f32.positions_m.flags.writeable and not rw3.positions_m.flags.writeable
    assert rw3.rotations is not None and rw3.rotations.shape == (2, 2, 3, 3)
    assert not rw3.rotations.flags.writeable
    np.testing.assert_allclose(rw3.rotations[0, 0], np.eye(3), atol=1e-12)
    assert f32.rotations is None
    assert f32.analog_data is not None and f32.analog_data.shape == (2, 2, 4)
    assert f32.analog_data[1, 1, 3] == pytest.approx(14.0)
    assert f32.camera_masks is not None and int(f32.camera_masks[0, 0]) == 0x03
    assert i16.residuals is not None and i16.residuals[0, 0] == pytest.approx(1e-4)
    assert f32.advisory_screen_axes == ("+X", "+Z")


def test_rw3_nine_channel_cms_rotations_and_extra_row() -> None:
    labels = ("RHand", "RUprArm")
    pts_cm = np.array(
        [
            [[10.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            [[13.0, 4.0, 0.0], [0.0, 0.0, 0.0]],
        ],
        dtype=np.float64,
    )
    axes = np.array(
        [
            [[1.0, 0.0, 0.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]],
            [[0.0, 1.0, 0.0, -1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]],
        ],
        dtype=np.float64,
    )
    # One extra observed row beyond [Samples]=1 must be accepted and retained.
    text = _make_rw3(pts_cm, labels, 200.0, units="cms", declared_samples=1, axes=axes)
    traj = sp.parse_rw3_text(text)
    assert traj.sample_rate_hz == pytest.approx(200.0)
    assert traj.marker_labels == labels
    assert traj.positions_m.shape == (2, 2, 3)
    np.testing.assert_allclose(traj.positions_m[0, 0], [0.10, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(traj.positions_m[1, 0], [0.13, 0.04, 0.0], atol=1e-12)
    assert traj.rotations is not None and traj.rotations.shape == (2, 2, 3, 3)
    expected_rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    np.testing.assert_allclose(traj.rotations[1, 0], expected_rot, atol=1e-12)

    # Two extra rows beyond [Samples] must still fail closed.
    pts3 = np.zeros((3, 2, 3), dtype=np.float64)
    with pytest.raises(sp.ParserError):
        sp.parse_rw3_text(
            _make_rw3(pts3, labels, 200.0, units="cms", declared_samples=1)
        )


def test_c3d_accepts_zero_next_offset_terminator_and_bounds_checks_payload() -> None:
    pts = np.array([[[125.0, -250.0, 910.0]]], dtype=np.float64)
    blob = _make_c3d(pts, ("LASI",), rate=120.0, na=2, ns=4, zero_last_offset=True)
    traj = sp.parse_c3d_bytes(blob)
    assert traj.marker_labels == ("LASI",)
    assert traj.analog_rate_hz == pytest.approx(480.0)
    assert traj.analog_data is not None and traj.analog_data.shape == (1, 2, 4)
    np.testing.assert_allclose(
        traj.positions_m[0, 0], [0.125, -0.250, 0.910], atol=1e-5
    )

    # Truncated final parameter with next_offset=0 must still raise CorruptBinaryError.
    p_hdr = bytearray(512)
    p_hdr[0], p_hdr[1] = 2, 0x50
    trunc_pm = (
        struct.pack("<BBBB", 1, 80, 1, 84)
        + struct.pack("<bb5shb", 5, -1, b"POINT", 3, 0)
        + struct.pack("<bb4shbB", 4, 1, b"RATE", 0, 4, 0)
        + b"\x00\x00"  # only 2 of 4 float32 bytes present
    )
    with pytest.raises(sp.CorruptBinaryError):
        sp.parse_c3d_bytes(bytes(p_hdr) + trunc_pm)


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


def test_c3d_nan_xyz_residual_zero_parses_as_gap() -> None:
    pts = np.array([[[100.0, 200.0, 300.0]], [[110.0, 210.0, 310.0]]], dtype=np.float64)
    traj = sp.parse_c3d_bytes(_make_c3d(pts, ("M1",), scale=-1.0, nan_gap=(1, 0)))
    np.testing.assert_allclose(traj.positions_m[0, 0], [0.1, 0.2, 0.3], atol=1e-12)
    assert np.all(np.isnan(traj.positions_m[1, 0]))
    assert traj.residuals is not None and traj.residuals[1, 0] == -1.0
    assert traj.camera_masks is not None and int(traj.camera_masks[1, 0]) == 0


@pytest.mark.parametrize(
    "bad_xyz",
    [(math.nan, 200.0, 300.0), (100.0, math.nan, 300.0), (100.0, 200.0, math.inf)],
)
def test_c3d_partial_nan_or_inf_xyz_still_rejected(bad_xyz: tuple[float, ...]) -> None:
    pts = np.array([[list(bad_xyz)]], dtype=np.float64)
    with pytest.raises(sp.ParserError):
        sp.parse_c3d_bytes(_make_c3d(pts, ("M1",), scale=-1.0))


@pytest.mark.parametrize("w4", [769.0, 1e30, math.nan, math.inf])
def test_c3d_all_nan_xyz_nonzero_residual_still_rejected(w4: float) -> None:
    pts = np.array([[[100.0, 200.0, 300.0]]], dtype=np.float64)
    with pytest.raises(sp.CorruptBinaryError):
        sp.parse_c3d_bytes(
            _make_c3d(pts, ("M1",), scale=-1.0, nan_gap=(0, 0), nan_gap_w4=w4)
        )


@pytest.mark.parametrize(
    "bad_xyz",
    [(math.nan, 200.0, 300.0), (100.0, math.nan, 300.0), (100.0, 200.0, math.inf)],
)
def test_c3d_partial_nan_or_inf_xyz_residual_zero_still_rejected(
    bad_xyz: tuple[float, ...],
) -> None:
    pts = np.array([[[100.0, 200.0, 300.0]]], dtype=np.float64)
    with pytest.raises(sp.CorruptBinaryError):
        sp.parse_c3d_bytes(
            _make_c3d(
                pts,
                ("M1",),
                scale=-1.0,
                nan_gap=(0, 0),
                nan_gap_w4=0.0,
                nan_gap_xyz=bad_xyz,
            )
        )


def test_c3d_all_nan_xyz_negative_residual_parses_as_gap() -> None:
    pts = np.array([[[100.0, 200.0, 300.0]]], dtype=np.float64)
    traj = sp.parse_c3d_bytes(
        _make_c3d(pts, ("M1",), scale=-1.0, nan_gap=(0, 0), nan_gap_w4=-1.0)
    )
    assert np.all(np.isnan(traj.positions_m[0, 0]))
    assert traj.residuals is not None and traj.residuals[0, 0] == -1.0


def test_rejects_truncated_cyclic_and_path_boundaries(tmp_path: Path) -> None:
    pts = np.zeros((1, 1, 3), dtype=np.float64)
    good = _make_c3d(pts, ("M1",))
    bad_blobs = [b"", b"\x00" * 511, good[:-1], _make_c3d(pts, ("M1",), cyc=0)]
    for blob in (*bad_blobs, _make_c3d(pts, ("M1",), cyc=-4)):
        with pytest.raises(sp.CorruptBinaryError):
            sp.parse_c3d_bytes(blob)
    (root := tmp_path / "sandbox").mkdir()
    (out := tmp_path / "outside.c3d").write_bytes(good)
    (ok := root / "ok.rw3").write_bytes(_make_rw3(pts, ("M1",)).encode("utf-8"))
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


def test_untyped_corrupt_inputs_raise_parser_error() -> None:
    with pytest.raises(sp.ParserError):
        sp.parse_rw3_text("\ud800")

    pts: np.ndarray = np.zeros((1, 1, 3), dtype=np.float64)
    # Build a valid C3D then patch ANALOG:RATE to an extreme float (1e30) while POINT:RATE=1.0
    blob = bytearray(_make_c3d(pts, ("M1",), rate=1.0, na=1, ns=1))
    # Patch the ANALOG:RATE float32 payload (last occurrence of 1.0f in the param block)
    marker = (
        b"RATE"
        + struct.pack("<h", 9)
        + struct.pack("<bB", 4, 0)
        + struct.pack("<f", 1.0)
    )
    idx = blob.rfind(marker)
    assert idx != -1
    payload_pos = idx + len(marker) - 4
    blob[payload_pos : payload_pos + 4] = struct.pack("<f", 1e30)
    with pytest.raises(sp.CorruptBinaryError):
        sp.parse_c3d_bytes(bytes(blob))


@pytest.mark.parametrize(
    ("rate", "ns"),
    [
        (29.97, 20),
        (59.94, 20),
        (119.88, 20),
        (239.76, 20),
        (59.94, 10),
        (60.0, 20),
    ],
)
def test_c3d_accepts_ntsc_analog_rates(rate: float, ns: int) -> None:
    pts = np.array([[[100.0, 200.0, 300.0]]], dtype=np.float64)
    traj = sp.parse_c3d_bytes(_make_c3d(pts, ("M1",), rate=rate, na=1, ns=ns))
    assert traj.analog_data is not None
    assert traj.analog_data.shape == (1, 1, ns)


def test_c3d_accepts_float32_step_below_point_rate_and_rejects_bad_ratios() -> None:
    pts = np.array([[[100.0, 200.0, 300.0]]], dtype=np.float64)
    rate_f32 = float(np.float32(59.94))
    one_ulp_below = float(np.nextafter(np.float32(59.94), np.float32(0.0)))
    blob = bytearray(_make_c3d(pts, ("M1",), rate=rate_f32, na=1, ns=1))
    marker = (
        b"RATE"
        + struct.pack("<h", 9)
        + struct.pack("<bB", 4, 0)
        + struct.pack("<f", rate_f32)
    )
    idx = blob.rfind(marker)
    assert idx != -1
    payload_pos = idx + len(marker) - 4
    blob[payload_pos : payload_pos + 4] = struct.pack("<f", one_ulp_below)
    traj = sp.parse_c3d_bytes(bytes(blob))
    assert traj.analog_data is not None
    assert traj.analog_data.shape == (1, 1, 1)

    for bad_ratio in (0.5, 0.999, 1.5):
        bad_blob = bytearray(blob)
        bad_blob[payload_pos : payload_pos + 4] = struct.pack(
            "<f", rate_f32 * bad_ratio
        )
        with pytest.raises(sp.CorruptBinaryError):
            sp.parse_c3d_bytes(bytes(bad_blob))


def test_file_reads_wrap_missing_loop_and_unlink_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pts = np.zeros((1, 1, 3), dtype=np.float64)
    root = tmp_path / "sandbox"
    root.mkdir()
    c3d_bytes = _make_c3d(pts, ("M1",))

    # Missing files raise PathBoundaryError, never bare FileNotFoundError.
    with pytest.raises(sp.PathBoundaryError):
        sp.parse_c3d_file(root / "missing.c3d", allowed_root=root)
    with pytest.raises(sp.PathBoundaryError):
        sp.parse_rw3_file(root / "missing.rw3", allowed_root=root)

    # Symlink loops raising RuntimeError during resolve() map to PathBoundaryError.
    real_resolve = Path.resolve

    def _raise_loop(self: Path, strict: bool = False) -> Path:
        if self.name == "loop.c3d":
            raise RuntimeError("Symlink loop from loop.c3d")
        return real_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", _raise_loop)
    with pytest.raises(sp.PathBoundaryError):
        sp.parse_c3d_file(root / "loop.c3d", allowed_root=root)
    monkeypatch.setattr(Path, "resolve", real_resolve)

    # File deleted after resolve() raises PathBoundaryError, never FileNotFoundError.
    victim = root / "vanish.c3d"
    victim.write_bytes(c3d_bytes)

    def _unlink_after_resolve(self: Path, strict: bool = False) -> Path:
        resolved = real_resolve(self, strict=strict)
        if self == victim and victim.exists():
            victim.unlink()
        return resolved

    monkeypatch.setattr(Path, "resolve", _unlink_after_resolve)
    with pytest.raises(sp.PathBoundaryError):
        sp.parse_c3d_file(victim, allowed_root=root)


def test_file_reads_enforce_bounded_fd_on_growth_and_symlink_swap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pts = np.zeros((1, 1, 3), dtype=np.float64)
    root = tmp_path / "sandbox"
    root.mkdir()
    c3d_bytes = _make_c3d(pts, ("M1",))
    rw3_bytes = _make_rw3(pts, ("M1",)).encode("utf-8")
    rw3_path = root / "ok.rw3"
    rw3_path.write_bytes(rw3_bytes)
    real_resolve = Path.resolve

    # RW3 file path parses the bounded bytes without reopening the caller's path.
    seen_paths: list[Path] = []
    orig_load = sp.RW3Adapter.load

    def _spy_load(self: Any, path: Path, calibration: Any = None) -> Any:
        seen_paths.append(path)
        return orig_load(self, path, calibration)

    monkeypatch.setattr(sp.RW3Adapter, "load", _spy_load)
    sp.parse_rw3_file(rw3_path, allowed_root=root)
    assert seen_paths and seen_paths[-1].resolve() != rw3_path.resolve()

    # Growth past MAX_FILE_BYTES after resolve() is rejected for both RW3 and C3D.
    monkeypatch.setattr(sp, "MAX_FILE_BYTES", 200)
    for name, payload, parser in (
        ("grow.rw3", rw3_bytes + b" " * 400, sp.parse_rw3_file),
        ("grow.c3d", c3d_bytes + b"\x00" * 400, sp.parse_c3d_file),
    ):
        target = root / name
        target.write_bytes(b"x" * 100)

        def _grow(
            self: Path,
            strict: bool = False,
            *,
            _t: Path = target,
            _p: bytes = payload,
        ) -> Path:
            resolved = real_resolve(self, strict=strict)
            if self == _t:
                _t.write_bytes(_p)
            return resolved

        monkeypatch.setattr(Path, "resolve", _grow)
        with pytest.raises(sp.ParserError):
            parser(target, allowed_root=root)
        monkeypatch.setattr(Path, "resolve", real_resolve)


def test_file_rejects_symlink_swap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "sandbox"
    root.mkdir()
    real_resolve = Path.resolve
    c3d_bytes = _make_c3d(np.zeros((1, 1, 3)), ("M1",))
    # Symlink swap after resolve() must raise PathBoundaryError (when symlinks allowed).
    outside = tmp_path / "outside_swap.c3d"
    outside.write_bytes(c3d_bytes)
    swap = root / "swap.c3d"
    swap.write_bytes(c3d_bytes)
    swapped = False
    _require_symlinks(tmp_path, outside)

    def _swap(self: Path, strict: bool = False) -> Path:
        nonlocal swapped
        resolved = real_resolve(self, strict=strict)
        if self == swap and not swapped:
            swap.unlink()
            try:
                swap.symlink_to(outside)
                swapped = True
            except OSError:
                swap.write_bytes(c3d_bytes)
        return resolved

    monkeypatch.setattr(Path, "resolve", _swap)
    try:
        sp.parse_c3d_file(swap, allowed_root=root)
    except sp.PathBoundaryError:
        assert swapped
    else:
        assert not swapped


def test_directory_path_does_not_leak_file_descriptors(tmp_path: Path) -> None:
    root = tmp_path / "sandbox"
    subdir = root / "subdir"
    subdir.mkdir(parents=True)
    fd_dir = Path("/proc/self/fd")
    before = len(os.listdir(fd_dir)) if fd_dir.is_dir() else None
    for _ in range(25):
        with pytest.raises(sp.PathBoundaryError):
            sp.parse_rw3_file(subdir, allowed_root=root)
        with pytest.raises(sp.PathBoundaryError):
            sp.parse_c3d_file(subdir, allowed_root=root)
    if before is not None:
        after = len(os.listdir(fd_dir))
        assert after == before


def _require_symlinks(tmp_path: Path, target: Path) -> None:
    probe = tmp_path / "link_probe"
    try:
        probe.symlink_to(target, target_is_directory=target.is_dir())
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("Windows symlink privilege unavailable")
        raise
    probe.unlink()


def test_non_dir_fd_fallback_rejects_parent_directory_swap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pts = np.zeros((1, 1, 3), dtype=np.float64)
    c3d_bytes = _make_c3d(pts, ("M1",))
    root = tmp_path / "sandbox"
    sub = root / "sub"
    sub.mkdir(parents=True)
    target = sub / "sample.c3d"
    target.write_bytes(c3d_bytes)

    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    outside_file = outside_dir / "sample.c3d"
    outside_file.write_bytes(c3d_bytes)

    # Force the Windows-style non-dir_fd fallback branch.
    monkeypatch.setattr(os, "supports_dir_fd", frozenset())

    # Normal (unswapped) read still succeeds in the fallback branch.
    assert sp.parse_c3d_file(target, allowed_root=root).positions_m.shape == (1, 1, 3)

    # Swap parent directory with symlink to outside_dir right before os.open().
    _require_symlinks(tmp_path, outside_dir)
    real_open = os.open
    moved = root / "sub_orig"
    swapped = False

    def _swap_parent_before_open(
        path: Any, flags: int, mode: int = 0o777, *, dir_fd: int | None = None
    ) -> int:
        nonlocal swapped
        if not swapped and Path(path) == target.resolve(strict=False):
            sub.rename(moved)
            sub.symlink_to(outside_dir)
            swapped = True
        return real_open(path, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(os, "open", _swap_parent_before_open)
    with pytest.raises(sp.PathBoundaryError):
        sp.parse_c3d_file(target, allowed_root=root)
    assert swapped


def test_non_dir_fd_fallback_rejects_parent_swap_and_restore_before_resolve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pts = np.zeros((1, 1, 3), dtype=np.float64)
    inside_bytes = _make_c3d(pts, ("INSIDE",))
    outside_bytes = _make_c3d(pts, ("OUTSIDE",))
    root = tmp_path / "sandbox"
    sub = root / "sub"
    sub.mkdir(parents=True)
    target = sub / "sample.c3d"
    target.write_bytes(inside_bytes)

    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    (outside_dir / "sample.c3d").write_bytes(outside_bytes)

    monkeypatch.setattr(os, "supports_dir_fd", frozenset())

    _require_symlinks(tmp_path, outside_dir)
    real_open = os.open
    real_resolve = Path.resolve
    expected = target.resolve(strict=True)
    moved = root / "sub_orig"
    swapped = False
    restored = False

    def _swap_before_open(
        path: Any, flags: int, mode: int = 0o777, *, dir_fd: int | None = None
    ) -> int:
        nonlocal swapped
        if not swapped and Path(path) == expected:
            sub.rename(moved)
            sub.symlink_to(outside_dir, target_is_directory=True)
            swapped = True
        return real_open(path, flags, mode, dir_fd=dir_fd)

    def _restore_before_resolve(self: Path, strict: bool = False) -> Path:
        nonlocal restored
        if swapped and not restored and self == expected:
            sub.unlink()
            moved.rename(sub)
            restored = True
        return real_resolve(self, strict=strict)

    monkeypatch.setattr(os, "open", _swap_before_open)
    monkeypatch.setattr(Path, "resolve", _restore_before_resolve)
    with pytest.raises(sp.PathBoundaryError):
        sp.parse_c3d_file(target, allowed_root=root)
    assert swapped and restored


def test_file_reads_wrap_lone_surrogate_path_as_path_boundary_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "sandbox"
    root.mkdir()
    with pytest.raises(sp.PathBoundaryError):
        sp.parse_c3d_file(root / "\ud800.c3d", allowed_root=root)
    with pytest.raises(sp.PathBoundaryError):
        sp.parse_rw3_file(root / "\ud800.rw3", allowed_root=root)
    with pytest.raises(sp.PathBoundaryError):
        sp.parse_c3d_file(root / "ok.c3d", allowed_root=Path(str(root) + "\ud800"))

    def _raise_surrogate(self: Path, strict: bool = False) -> Path:
        raise UnicodeEncodeError("utf-8", "\ud800", 0, 1, "surrogates not allowed")

    monkeypatch.setattr(Path, "resolve", _raise_surrogate)
    with pytest.raises(sp.PathBoundaryError):
        sp.parse_c3d_file(root / "ok.c3d", allowed_root=root)


def test_reject_overlapping_data_section() -> None:
    raw = bytearray(_make_c3d(np.ones((1, 1, 3)), ("A",)))
    offset = raw.index(b"DATA_START") + len(b"DATA_START") + 4
    struct.pack_into("<h", raw, offset, 2)
    with pytest.raises(sp.CorruptBinaryError):
        sp.parse_c3d_bytes(raw)


def test_coaching_import_retains_c3d_gaps_and_rejects_ambiguous_labels() -> None:
    from src.motion_capture.swinglab_coaching import viewer_text

    points = np.array([[[250, 0, 1000]], [[100, 50, 50]]])
    raw = _make_c3d(points, ("Hand",), occ=(1, 0))
    rows = viewer_text(sp.parse_c3d_bytes(raw)).splitlines()
    assert rows[3] == "120.0"
    assert rows[-3:] == ["Hand|X\tHand|Y\tHand|Z", "0.25\t0.0\t1.0", "\t\t"]
    with pytest.raises(ValueError, match="label"):
        viewer_text(sp.parse_c3d_bytes(_make_c3d(points, ("Hand|X",))))
