"""Adversarial Band 2 regression tests for SwingLab C3D and RW3 parsers (#17947)."""

from __future__ import annotations

import math
import os
import struct
import tempfile
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.shared.python.motion_capture import swinglab_parsers as sp
from src.shared.python.motion_capture.swinglab_parsers import (
    CorruptBinaryError,
    ParsedMocapTrajectory,
    ParserError,
    PathBoundaryError,
    UnsupportedProcessorError,
    _flt,
    _map_rw3_trajectory,
    _safe_file,
    parse_c3d_bytes,
    parse_c3d_file,
    parse_rw3_text,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def _param_rec(
    gid: int,
    name: str,
    dt: int,
    dims: tuple[int, ...],
    payload: bytes,
    *,
    zero_step: bool = False,
) -> bytes:
    nb = name.encode("ascii")
    body = struct.pack("<bB", dt, len(dims)) + bytes(dims) + payload
    step = 0 if zero_step else 2 + len(body)
    return struct.pack("<bb", len(nb), gid) + nb + struct.pack("<h", step) + body


def _group_rec(gid: int, name: str) -> bytes:
    nb = name.encode("ascii")
    return struct.pack("<bb", len(nb), -gid) + nb + struct.pack("<h", 2)


def _minimal_c3d(
    *,
    scale: float = -0.1,
    frames: int = 1,
    long_frames: float | None = None,
    used: int = 1,
    rate: float = 120.0,
    w4_val: float = 256.0,
    xyz_vals: tuple[float, float, float] = (100.0, 200.0, 300.0),
    proc: int = 84,
    data_start: int = 3,
    n_param_blocks: int = 1,
    labels: tuple[str, ...] | None = None,
    analog_used: int = 0,
    analog_rate: float = 0.0,
    analog_format: str | None = None,
    analog_raw: bytes = b"",
    extra_params: bytes = b"",
) -> bytes:
    hdr = bytearray(512)
    hdr[0], hdr[1] = 2, 0x50
    pblk = bytearray([1, 80, n_param_blocks, proc])
    pblk += _group_rec(1, "POINT")
    pblk += _param_rec(1, "DATA_START", 2, (), struct.pack("<H", data_start))
    frames_fmt = "<h" if frames < 0 else "<H"
    pblk += _param_rec(1, "FRAMES", 2, (), struct.pack(frames_fmt, frames))
    if long_frames is not None:
        pblk += _param_rec(1, "LONG_FRAMES", 4, (), struct.pack("<f", long_frames))
    pblk += _param_rec(1, "USED", 2, (), struct.pack("<h", used))
    pblk += _param_rec(1, "SCALE", 4, (), struct.pack("<f", scale))
    pblk += _param_rec(1, "RATE", 4, (), struct.pack("<f", rate))
    pblk += _param_rec(1, "UNITS", -1, (2,), b"mm")
    lbls = labels if labels is not None else tuple(f"M{i + 1}" for i in range(used))
    width = max((len(s) for s in lbls), default=1)
    for chunk_idx in range(0, max(len(lbls), 1), 255):
        chunk = lbls[chunk_idx : chunk_idx + 255]
        pname = "LABELS" if chunk_idx == 0 else f"LABELS{chunk_idx // 255 + 1}"
        raw_lbls = b"".join(s.ljust(width).encode("ascii") for s in chunk)
        pblk += _param_rec(1, pname, -1, (width, len(chunk)), raw_lbls)
    if analog_used or analog_rate or analog_format is not None:
        pblk += _group_rec(2, "ANALOG")
        pblk += _param_rec(2, "USED", 2, (), struct.pack("<h", analog_used))
        pblk += _param_rec(2, "RATE", 4, (), struct.pack("<f", analog_rate))
        if analog_format is not None:
            fb = analog_format.encode("ascii")
            pblk += _param_rec(2, "FORMAT", -1, (len(fb),), fb)
    pblk += extra_params
    pblk += b"\x00\x00"
    target_p_size = max(n_param_blocks * 512, len(pblk))
    pblk.extend(b"\x00" * (target_p_size - len(pblk)))
    n_data_frames = int(long_frames) if long_frames is not None else max(frames, 0)
    data = bytearray()
    for _ in range(n_data_frames):
        for _m in range(max(used, 0)):
            if scale < 0:
                data += struct.pack("<ffff", *xyz_vals, w4_val)
            else:
                data += struct.pack(
                    "<hhhh",
                    int(xyz_vals[0]),
                    int(xyz_vals[1]),
                    int(xyz_vals[2]),
                    int(w4_val),
                )
        data += analog_raw
    pad_to_data = max(0, (data_start - 1) * 512 - (512 + len(pblk)))
    return bytes(hdr) + bytes(pblk) + (b"\x00" * pad_to_data) + bytes(data)


def _valid_dto(**overrides: Any) -> ParsedMocapTrajectory:
    pos = np.zeros((1, 1, 3), dtype=np.float64)
    pos.setflags(write=False)
    kw: dict[str, Any] = {
        "source_format": "c3d",
        "sample_rate_hz": 120.0,
        "marker_labels": ("M1",),
        "positions_m": pos,
        "residuals": None,
        "camera_masks": None,
        "analog_data": None,
        "analog_rate_hz": 0.0,
        "advisory_screen_axes": None,
        "rotations": None,
    }
    kw.update(overrides)
    return ParsedMocapTrajectory(**kw)


# --- F-01 & F-10: _safe_file / bounded read / Windows hazards ---


def test_safe_file_rejects_windows_reserved_unc_ads_and_symlink_root(
    tmp_path: Path,
) -> None:
    real_root = tmp_path / "real"
    real_root.mkdir()
    target = real_root / "cap.c3d"
    target.write_bytes(b"x" * 16)
    for bad in (
        str(target) + ":ads",
        r"\\server\share\cap.c3d",
        "//server/share/cap.c3d",
        real_root / "CON",
        real_root / "NUL.c3d",
        real_root / "aux.rw3",
        real_root / "COM1",
        real_root / "LPT9.txt",
    ):
        with pytest.raises(PathBoundaryError):
            _safe_file(bad, real_root)
    with pytest.raises(PathBoundaryError):
        _safe_file(target, real_root / ".." / "real")
    link_root = tmp_path / "link_root"
    try:
        link_root.symlink_to(real_root)
    except OSError:
        return
    with pytest.raises(PathBoundaryError):
        _safe_file(link_root / "cap.c3d", link_root)
    intra_link = real_root / "intra.c3d"
    intra_link.symlink_to(target)
    with pytest.raises(PathBoundaryError):
        _safe_file(intra_link, real_root)


def test_read_file_bounded_against_post_stat_growth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "root"
    root.mkdir()
    cap = root / "cap.c3d"
    cap.write_bytes(_minimal_c3d(scale=-0.1, frames=1))
    monkeypatch.setattr(sp, "MAX_FILE_BYTES", 600)
    monkeypatch.setattr(
        Path,
        "read_bytes",
        lambda self: (_ for _ in ()).throw(
            AssertionError("read_bytes must not be used")
        ),
    )
    real_fstat = os.fstat

    def _spoof_fstat(fd: int) -> Any:
        st = real_fstat(fd)
        return SimpleNamespace(
            st_mode=st.st_mode, st_size=100, st_ino=st.st_ino, st_dev=st.st_dev
        )

    monkeypatch.setattr(os, "fstat", _spoof_fstat)
    with pytest.raises(CorruptBinaryError):
        parse_c3d_file(cap, allowed_root=root)


# --- F-02: Int16 scale overflow finiteness ---


def test_c3d_int16_scale_overflow_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sp._UNITS, "mm", 1e308)
    raw = _minimal_c3d(scale=1e30, frames=1, w4_val=257)
    with pytest.raises(CorruptBinaryError):
        parse_c3d_bytes(raw)


# --- F-03 & F-13: Float32 word-4 rint carry, 7-bit mask parity, no warning ---


def test_c3d_float32_w4_fractional_and_above_int16_max_rejected() -> None:
    with pytest.raises(ParserError):
        parse_c3d_bytes(_minimal_c3d(scale=-0.1, frames=1, w4_val=255.6))
    with pytest.raises(ParserError):
        parse_c3d_bytes(_minimal_c3d(scale=-0.1, frames=1, w4_val=40000.0))
    f32 = parse_c3d_bytes(_minimal_c3d(scale=-0.1, frames=1, w4_val=float(0x7F01)))
    i16 = parse_c3d_bytes(_minimal_c3d(scale=0.1, frames=1, w4_val=0x7F01))
    assert f32.camera_masks is not None and int(f32.camera_masks[0, 0]) == 0x7F
    assert i16.camera_masks is not None and int(i16.camera_masks[0, 0]) == 0x7F


def test_c3d_occluded_inf_xyz_emits_no_runtime_warning() -> None:
    raw = _minimal_c3d(
        scale=-0.1, frames=1, w4_val=-1.0, xyz_vals=(math.inf, -math.inf, math.nan)
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        out = parse_c3d_bytes(raw)
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert np.all(np.isnan(out.positions_m[0, 0]))


def test_c3d_dec_processor_rejected() -> None:
    with pytest.raises(UnsupportedProcessorError):
        parse_c3d_bytes(_minimal_c3d(proc=85))


# --- F-04, F-05, F-06: RW3 nt==0, in-memory/caught errors, SO(3) & bool ---


def test_rw3_empty_frames_preserves_3d_shape_and_rejects_mismatch() -> None:
    traj = SimpleNamespace(rate_hz=120.0, marker_names=("M1",), frames=[], rotations=[])
    out = _map_rw3_trajectory(traj)  # type: ignore[arg-type]
    assert out.positions_m.shape == (0, 1, 3)
    assert out.rotations is not None and out.rotations.shape == (0, 1, 3, 3)
    bad = SimpleNamespace(
        rate_hz=120.0, marker_names=("M1",), frames=[], rotations=[{"M1": np.eye(3)}]
    )
    with pytest.raises(ParserError):
        _map_rw3_trajectory(bad)  # type: ignore[arg-type]


def test_rw3_text_parses_in_memory_and_wraps_all_adapter_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _forbid_tmp(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("tempfile must not be used")

    monkeypatch.setattr(tempfile, "TemporaryDirectory", _forbid_tmp)
    with pytest.raises(ParserError):
        parse_rw3_text("\ufeff[Data]\nbad\tnot_a_number\n")

    def _boom(self: Any, raw: bytes, calibration: Any = None) -> Any:
        raise KeyError("missing key")

    monkeypatch.setattr(sp.RW3Adapter, "load_bytes", _boom)
    with pytest.raises(ParserError):
        parse_rw3_text("[Units]\nm\n")


def test_rw3_bool_nonfinite_and_non_so3_rotations_rejected() -> None:
    refl = np.array(
        [[[[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]]], dtype=np.float64
    )
    refl.setflags(write=False)
    with pytest.raises(ParserError):
        _valid_dto(source_format="rw3", rotations=refl)
    scaled = np.array([[[2.0 * np.eye(3)]]]).reshape(1, 1, 3, 3)
    scaled.setflags(write=False)
    with pytest.raises(ParserError):
        _valid_dto(source_format="rw3", rotations=scaled)
    inf_pos = np.array([[[math.inf, 0.0, 0.0]]], dtype=np.float64)
    inf_pos.setflags(write=False)
    with pytest.raises(ParserError):
        _valid_dto(source_format="c3d", positions_m=inf_pos)
    bool_traj = SimpleNamespace(
        rate_hz=120.0,
        marker_names=("M1",),
        frames=[SimpleNamespace(markers={"M1": SimpleNamespace(x=True, y=0.0, z=0.0)})],
        rotations=[{"M1": np.eye(3).tolist()}],
    )
    with pytest.raises(ParserError):
        _map_rw3_trajectory(bool_traj)  # type: ignore[arg-type]
    bool_rot_traj = SimpleNamespace(
        rate_hz=120.0,
        marker_names=("M1",),
        frames=[SimpleNamespace(markers={"M1": SimpleNamespace(x=0.0, y=0.0, z=0.0)})],
        rotations=[{"M1": [[True, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]}],
    )
    with pytest.raises(ParserError):
        _map_rw3_trajectory(bool_rot_traj)  # type: ignore[arg-type]


# --- F-07, F-08, F-09, F-11, F-12, F-14 ---


def test_c3d_negative_frames_rejected_and_long_frames_supported() -> None:
    with pytest.raises(CorruptBinaryError):
        parse_c3d_bytes(_minimal_c3d(scale=-0.1, frames=-1))
    raw_lf = _minimal_c3d(scale=-0.1, frames=-1, long_frames=2.0)
    out = parse_c3d_bytes(raw_lf)
    assert out.positions_m.shape == (2, 1, 3)


def test_c3d_analog_rate_overflow_and_huge_ns_rejected() -> None:
    raw = _minimal_c3d(
        scale=-0.1, frames=0, rate=1e-30, analog_used=1, analog_rate=1e30
    )
    with pytest.raises(CorruptBinaryError):
        parse_c3d_bytes(raw)


def test_c3d_int16_unsigned_analog_format() -> None:
    raw = _minimal_c3d(
        scale=0.1,
        frames=1,
        rate=100.0,
        analog_used=1,
        analog_rate=100.0,
        analog_format="UNSIGNED",
        analog_raw=struct.pack("<H", 65535),
    )
    out = parse_c3d_bytes(raw)
    assert out.analog_data is not None and out.analog_data[0, 0, 0] == 65535.0
    with pytest.raises(CorruptBinaryError):
        parse_c3d_bytes(
            _minimal_c3d(
                scale=0.1,
                frames=1,
                rate=100.0,
                analog_used=1,
                analog_rate=100.0,
                analog_format="BOGUS",
                analog_raw=struct.pack("<H", 1),
            )
        )


def test_c3d_labels2_over_255_and_duplicate_labels_rejected() -> None:
    raw_260 = _minimal_c3d(
        scale=-0.1, frames=1, used=260, n_param_blocks=4, data_start=6
    )
    out = parse_c3d_bytes(raw_260)
    assert len(out.marker_labels) == 260 and out.marker_labels[259] == "M260"
    with pytest.raises(ParserError):
        parse_c3d_bytes(_minimal_c3d(scale=-0.1, frames=1, used=2, labels=("M1", "M1")))
    pos2 = np.zeros((1, 2, 3), dtype=np.float64)
    pos2.setflags(write=False)
    with pytest.raises(ParserError):
        _valid_dto(marker_labels=("M1", "M1"), positions_m=pos2)


def test_flt_overflow_and_negative_zero_normalized() -> None:
    with pytest.raises(ParserError):
        _flt(10**400, pos=True)
    z = _flt(-0.0, pos=False)
    assert z == 0.0 and math.copysign(1.0, z) == 1.0
    dto = _valid_dto(analog_rate_hz=-0.0)
    assert math.copysign(1.0, dto.analog_rate_hz) == 1.0


def test_c3d_param_block_bounds_and_data_start_overlap_rejected() -> None:
    with pytest.raises(CorruptBinaryError):
        parse_c3d_bytes(
            _minimal_c3d(scale=-0.1, frames=1, n_param_blocks=2, data_start=3)
        )
    # Final step=0 record whose payload extends past p_off + n_param_blocks * 512.
    overflow_rec = _param_rec(1, "EXTRA", -1, (250,), b"A" * 250, zero_step=True)
    hdr = bytearray(512)
    hdr[0], hdr[1] = 2, 0x50
    pblk = bytearray([1, 80, 1, 84]) + _group_rec(1, "POINT")
    pblk += b"\x00" * (400 - len(pblk))
    # Place the overflowing zero-step record right after valid headers inside block 1
    pblk2 = bytearray([1, 80, 1, 84]) + _group_rec(1, "POINT")
    pblk2 += _param_rec(1, "PAD", -1, (250,), b"P" * 250)
    pblk2 += overflow_rec
    # Ensure pblk2 is > 512 bytes so the payload crosses the 512-byte param block end
    assert len(pblk2) > 512
    with pytest.raises(CorruptBinaryError):
        parse_c3d_bytes(bytes(hdr) + bytes(pblk2) + b"\x00" * 512)


def test_dto_validates_residuals_masks_and_analog_invariants() -> None:
    bad_mask = np.array([[0x80]], dtype=np.uint16)
    bad_mask.setflags(write=False)
    with pytest.raises(ParserError):
        _valid_dto(camera_masks=bad_mask)
    writable_res = np.array([[0.0]], dtype=np.float64)
    with pytest.raises(ParserError):
        _valid_dto(residuals=writable_res)
    inf_an = np.array([[[math.inf]]], dtype=np.float64)
    inf_an.setflags(write=False)
    with pytest.raises(ParserError):
        _valid_dto(analog_data=inf_an)
