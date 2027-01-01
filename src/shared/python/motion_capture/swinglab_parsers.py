"""Pure-Python Intel-endian C3D and RW3 parsers for SwingLab (#17914)."""

from __future__ import annotations

import math
import os
import stat
import struct
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

import numpy as np

from src.shared.python.motion_pipeline.sources.rw3_adapter import (
    RW3Adapter,
    RW3Trajectory,
    UnverifiedRW3SchemaError,
)

MAX_FILE_BYTES: Final[int] = 32 * 1024 * 1024
MAX_FRAMES: Final[int] = 200_000
MAX_POINTS: Final[int] = 1024
MAX_ANALOG_CHANNELS: Final[int] = 128
MAX_PARAM_STEPS: Final[int] = 4096
_UNITS: Final[dict[str, float]] = {"mm": 1e-3, "cm": 1e-2, "m": 1.0}
_DT_SZ: Final[dict[int, int]] = {-1: 1, 1: 1, 2: 2, 4: 4}
_PMap = dict[tuple[str, str], tuple[int, tuple[int, ...], bytes]]

if sys.platform == "win32":
    import ctypes as _ctypes
    from ctypes import wintypes as _wintypes

    _WIN_GET_FINAL_PATH = _ctypes.WinDLL(
        "kernel32", use_last_error=True
    ).GetFinalPathNameByHandleW
    _WIN_GET_FINAL_PATH.argtypes = [
        _wintypes.HANDLE,
        _wintypes.LPWSTR,
        _wintypes.DWORD,
        _wintypes.DWORD,
    ]
    _WIN_GET_FINAL_PATH.restype = _wintypes.DWORD


class ParserError(ValueError):
    """Base fail-closed error for SwingLab motion-capture parsers."""


class UnsupportedProcessorError(ParserError):
    """Raised when a C3D file declares a non-Intel processor format."""


class CorruptBinaryError(ParserError):
    """Raised when C3D binary framing, bounds, or numeric values are invalid."""


class PathBoundaryError(ParserError):
    """Raised when a file path escapes its allowed root or fails safety checks."""


def _req(cond: bool, msg: str, err: type[ParserError] = CorruptBinaryError) -> None:
    if not cond:
        raise err(msg)


def _flt(v: object, pos: bool, err: type[ParserError] = ParserError) -> float:
    _req(not isinstance(v, (bool, np.bool_)), "Boolean not allowed", err)
    if not isinstance(v, (int, float, np.integer, np.floating)):
        raise err("Expected numeric value")
    out = float(v)
    _req(math.isfinite(out) and (out > 0.0 if pos else out >= 0.0), "Bad float", err)
    return out


@dataclass(frozen=True, slots=True)
class ParsedMocapTrajectory:
    """Immutable SI-unit motion-capture trajectory returned by SwingLab parsers.

    Notes:
        For C3D files, ``analog_data`` holds raw sample values; ``ANALOG:SCALE``,
        ``ANALOG:GEN_SCALE``, and ``ANALOG:OFFSET`` are not applied.
        For RW3 files, ``rotations`` holds read-only per-frame 3x3 segment rotation
        matrices with shape ``(n_frames, n_markers, 3, 3)``; for C3D files,
        ``rotations`` is ``None``.
    """

    source_format: Literal["c3d", "rw3"]
    sample_rate_hz: float
    marker_labels: tuple[str, ...]
    positions_m: np.ndarray
    residuals: np.ndarray | None
    camera_masks: np.ndarray | None
    analog_data: np.ndarray | None
    analog_rate_hz: float
    advisory_screen_axes: tuple[str, str] | None
    rotations: np.ndarray | None = None

    def __post_init__(self) -> None:
        _req(self.source_format in ("c3d", "rw3"), "Invalid format", ParserError)
        _flt(self.sample_rate_hz, True)
        _flt(self.analog_rate_hz, False)
        p = self.positions_m
        ok = p.ndim == 3 and p.shape[2] == 3 and p.dtype == np.float64
        ok = ok and not p.flags.writeable and len(self.marker_labels) == p.shape[1]
        _req(ok, "Invalid positions_m or labels", ParserError)
        if self.rotations is not None:
            r = self.rotations
            ok_r = (
                r.ndim == 4
                and r.shape == (p.shape[0], p.shape[1], 3, 3)
                and r.dtype == np.float64
                and not r.flags.writeable
            )
            _req(ok_r, "Invalid rotations", ParserError)


def _normalize_boundary_path(path: Path) -> Path:
    if sys.platform != "win32":
        return path
    raw = str(path)
    if raw.startswith("\\\\?\\UNC\\"):
        return Path("\\\\" + raw[8:])
    if raw.startswith("\\\\?\\"):
        return Path(raw[4:])
    return path


def _fd_final_path(fd: int) -> Path:
    """Return the kernel-resolved canonical path of an open file descriptor."""
    if sys.platform == "win32":
        import msvcrt

        handle = msvcrt.get_osfhandle(fd)
        size = 512
        while size <= 65536:
            buf = _ctypes.create_unicode_buffer(size)
            length = int(_WIN_GET_FINAL_PATH(handle, buf, size, 0))
            if length == 0:
                raise _ctypes.WinError(_ctypes.get_last_error())
            if length < size:
                return _normalize_boundary_path(Path(buf.value))
            size = length + 1
        raise OSError("Final path length exceeds buffer limit")
    proc_fd = f"/proc/self/fd/{fd}"
    if os.path.islink(proc_fd):
        return Path(os.readlink(proc_fd))
    import fcntl

    f_getpath = getattr(fcntl, "F_GETPATH", None)
    if isinstance(f_getpath, int):
        raw = fcntl.fcntl(fd, f_getpath, bytes(4096))
        return Path(os.fsdecode(raw.split(b"\x00", 1)[0]))
    raise OSError("Cannot resolve open descriptor path on this platform")


def _open_safe_fd(rr: Path, rel: Path) -> int:
    parts = rel.parts
    _req(bool(parts), "Path boundary violation", PathBoundaryError)
    o_bin = getattr(os, "O_BINARY", 0)
    o_nof = getattr(os, "O_NOFOLLOW", 0)
    o_nb = getattr(os, "O_NONBLOCK", 0)
    if os.open in os.supports_dir_fd:
        o_dir = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
        cur = os.open(rr, o_dir)
        try:
            for part in parts[:-1]:
                nxt = os.open(part, o_dir | o_nof, dir_fd=cur)
                os.close(cur)
                cur = nxt
            return os.open(parts[-1], os.O_RDONLY | o_nof | o_nb | o_bin, dir_fd=cur)
        finally:
            os.close(cur)
    cur_p = rr
    for part in parts:
        cur_p = cur_p / part
        _req(not cur_p.is_symlink(), "Path boundary violation", PathBoundaryError)
    fd = os.open(cur_p, os.O_RDONLY | o_nof | o_nb | o_bin)
    try:
        lst, fst = cur_p.lstat(), os.fstat(fd)
        resolved = cur_p.resolve(strict=True)
        fd_path = _fd_final_path(fd)
        expected = _normalize_boundary_path(cur_p)
        expected_root = _normalize_boundary_path(rr)
        same = (
            not stat.S_ISLNK(lst.st_mode)
            and resolved == cur_p
            and fd_path == expected
            and fd_path.is_relative_to(expected_root)
            and (lst.st_dev, lst.st_ino) == (fst.st_dev, fst.st_ino)
        )
        _req(same, "Path boundary violation", PathBoundaryError)
    except Exception:
        os.close(fd)
        raise
    return fd


def _read_safe_bytes(path: Path | str, root: Path | str) -> bytes:
    ok_p = isinstance(path, (str, Path)) and isinstance(root, (str, Path))
    ok_b = not any(isinstance(x, (bool, np.bool_)) for x in (path, root))
    _req(ok_p and ok_b, "Path args must be Path or str", ParserError)
    bad = "\x00" in f"{path}{root}" or ".." in Path(path).parts
    _req(not bad, "Unsafe path component", PathBoundaryError)
    try:
        rr, rp = Path(root).resolve(strict=True), Path(path).resolve(strict=True)
    except (OSError, RuntimeError, UnicodeError) as exc:
        raise PathBoundaryError("Cannot resolve path") from exc
    ok_r = rr.is_dir() and rp.is_relative_to(rr)
    _req(ok_r, "Path boundary violation", PathBoundaryError)
    try:
        fd = _open_safe_fd(rr, rp.relative_to(rr))
    except (OSError, UnicodeError) as exc:
        raise PathBoundaryError("Cannot open path") from exc
    try:
        st = os.fstat(fd)
        _req(stat.S_ISREG(st.st_mode), "Path boundary violation", PathBoundaryError)
        _req(0 < st.st_size <= MAX_FILE_BYTES, "File size out of bounds")
        handle = os.fdopen(fd, "rb")
    except OSError as exc:
        os.close(fd)
        raise PathBoundaryError("Cannot read path") from exc
    except Exception:
        os.close(fd)
        raise
    try:
        with handle:
            data = handle.read(MAX_FILE_BYTES + 1)
    except OSError as exc:
        raise PathBoundaryError("Cannot read path") from exc
    _req(0 < len(data) <= MAX_FILE_BYTES, "File size out of bounds")
    return data


def _walk_params(data: bytes, offset: int) -> _PMap:
    cur, seen, groups = offset + 4, set(), {}
    recs: list[tuple[int, str, int, tuple[int, ...], bytes]] = []
    for _ in range(MAX_PARAM_STEPS):
        _req(cur not in seen and cur + 2 <= len(data), "Param cycle/truncation")
        seen.add(cur)
        nlen, gid = struct.unpack_from("<bb", data, cur)
        if nlen == 0 or gid == 0:
            break
        ne = cur + 2 + abs(nlen)
        _req(ne + 2 <= len(data), "Truncated param header")
        try:
            name = data[cur + 2 : ne].decode("ascii").strip().upper()
        except UnicodeDecodeError as exc:
            raise CorruptBinaryError("Non-ASCII param name") from exc
        step = struct.unpack_from("<h", data, ne)[0]
        _req(step == 0 or 2 <= step <= len(data) - ne, "Invalid param next_offset")
        bound = len(data) if step == 0 else ne + step
        if gid < 0:
            groups[abs(gid)] = name
        else:
            _req(ne + 4 <= bound, "Truncated param payload")
            dt, nd = struct.unpack_from("<bB", data, ne + 2)
            ps = ne + 4 + nd
            _req(dt in _DT_SZ and ps <= bound, "Bad param dtype/dims")
            dm = tuple(data[ne + 4 : ps])
            pe = ps + _DT_SZ[dt] * math.prod(dm)
            _req(pe <= bound, "Param payload overflow")
            recs.append((gid, name, dt, dm, data[ps:pe]))
        if step == 0:
            break
        cur = ne + step
    else:
        raise CorruptBinaryError("Parameter step limit exceeded")
    return {(groups[g], n): (dt, dm, pl) for g, n, dt, dm, pl in recs if g in groups}


def _analog_samples_per_frame(analog_rate: float, point_rate: float) -> int:
    """Require a bounded integral number of analog samples per point frame."""
    ratio = analog_rate / point_rate
    _req(
        math.isfinite(ratio) and 0.0 < ratio <= MAX_FILE_BYTES,
        "Bad ANALOG:RATE ratio",
    )
    samples = round(ratio)
    _req(
        samples >= 1 and abs(ratio - samples) <= 1e-6 * samples,
        "Bad ANALOG:RATE ratio",
    )
    return samples


def _param_section_bounds(raw: bytes) -> tuple[int, int]:
    """Return validated ``(start, end)`` byte offsets of the parameter section.

    Postcondition: ``0 < start < end <= len(raw)`` and the processor is Intel (84).
    """
    ok_h = 512 <= len(raw) <= MAX_FILE_BYTES and raw[0] >= 2 and raw[1] == 0x50
    _req(ok_h and (p_off := (raw[0] - 1) * 512) + 4 <= len(raw), "Bad C3D header")
    _req(raw[p_off + 3] == 84, "Unsupported C3D processor", UnsupportedProcessorError)
    blocks = raw[p_off + 2]
    param_end = p_off + blocks * 512
    _req(blocks > 0 and param_end <= len(raw), "Invalid parameter section")
    return p_off, param_end


def _f32_occupancy(xyz: np.ndarray, w4: np.ndarray, occ: np.ndarray) -> np.ndarray:
    """Return occupancy including all-NaN float32 gaps, validating finite points.

    Some float32 writers code a missing sample as NaN XYZ with a residual
    word of 0 (not -1); ezc3d reads those as gaps (#18341). Only an all-NaN
    XYZ triple is a gap — partial NaN or Inf is corrupt.
    """
    occ = occ | (np.all(np.isnan(xyz), axis=2) & (w4 == 0.0))
    ok_f = bool(np.all(np.isfinite(w4)) and np.all(np.isfinite(xyz[~occ])))
    _req(ok_f and not np.any(w4[~occ] > 65535.0), "Invalid C3D float32 point")
    return occ


def parse_c3d_bytes(data: bytes | bytearray | memoryview) -> ParsedMocapTrajectory:
    """Parse an Intel little-endian (processor 84) C3D binary payload into SI meters.

    ``analog_data`` holds raw sample values; ``ANALOG:SCALE``, ``ANALOG:GEN_SCALE``,
    and ``ANALOG:OFFSET`` are not applied.
    """
    _req(isinstance(data, (bytes, bytearray, memoryview)), "C3D input must be bytes")
    raw = bytes(data)
    p_off, param_end = _param_section_bounds(raw)
    pm = _walk_params(raw[:param_end], p_off)

    def pf(g: str, n: str, d: float | None = None, *, unsigned: bool = False) -> float:
        rec = pm.get((g, n))
        if rec is None:
            _req(d is not None, f"Missing {g}:{n}")
            return 0.0 if d is None else d
        i2_fmt = "<H" if unsigned else "<h"
        fmt = {1: "<b", 2: i2_fmt, 4: "<f"}.get(rec[0])
        _req(fmt is not None and len(rec[2]) >= _DT_SZ[rec[0]], f"Bad {g}:{n}")
        return float(struct.unpack_from(str(fmt), rec[2], 0)[0])

    def ps(g: str, n: str) -> list[str]:
        rec = pm.get((g, n))
        if rec is None or rec[0] != -1:
            raise CorruptBinaryError(f"Bad char {g}:{n}")
        dm, pl = rec[1], rec[2]
        _req(len(dm) <= 1 or (len(dm) == 2 and dm[0] > 0), f"Bad dims {g}:{n}")
        try:
            if len(dm) <= 1:
                return [pl.decode("ascii")]
            w = dm[0]
            return [pl[i * w : i * w + w].decode("ascii") for i in range(dm[1])]
        except UnicodeDecodeError as exc:
            raise CorruptBinaryError(f"Non-ASCII {g}:{n}") from exc

    def pi(
        g: str,
        n: str,
        lo: int,
        hi: int,
        d: float | None = None,
        *,
        unsigned: bool = False,
    ) -> int:
        v = pf(g, n, d, unsigned=unsigned)
        _req(math.isfinite(v) and v.is_integer() and lo <= int(v) <= hi, f"Bad {g}:{n}")
        return int(v)

    d_start = pi("POINT", "DATA_START", 2, 65535, unsigned=True)
    _req((d_start - 1) * 512 >= param_end, "C3D data overlaps parameters")
    nt = pi("POINT", "FRAMES", 0, MAX_FRAMES, unsigned=True)
    nm = pi("POINT", "USED", 1, MAX_POINTS)
    na, scale = pi("ANALOG", "USED", 0, MAX_ANALOG_CHANNELS, 0.0), pf("POINT", "SCALE")
    _req(math.isfinite(scale) and scale != 0.0, "POINT:SCALE must be finite non-zero")
    rate = _flt(pf("POINT", "RATE"), True, CorruptBinaryError)
    uk = ps("POINT", "UNITS")[0].strip().lower()
    _req(uk in _UNITS, "Unsupported POINT:UNITS", ParserError)
    u2m, rlbls = _UNITS[uk], ps("POINT", "LABELS")
    _req(len(rlbls) >= nm, "Insufficient POINT:LABELS")
    lbls = tuple(s.strip() for s in rlbls[:nm])
    ok_l = all(s and s.isascii() and all(32 <= ord(c) != 127 for c in s) for s in lbls)
    _req(ok_l, "Bad C3D label", ParserError)
    arate = _flt(pf("ANALOG", "RATE", 0.0), False, CorruptBinaryError)
    ns = _analog_samples_per_frame(arate, rate) if na else 0
    adv: tuple[str, str] | None = None
    if ("POINT", "X_SCREEN") in pm and ("POINT", "Y_SCREEN") in pm:
        xs, ys = ps("POINT", "X_SCREEN")[0].strip(), ps("POINT", "Y_SCREEN")[0].strip()
        adv = (xs, ys) if xs and ys else None
    f32, off, sdt = scale < 0.0, (d_start - 1) * 512, "<f4" if scale < 0.0 else "<i2"
    try:
        dt_f = np.dtype(
            [("pts", sdt, (nm, 4))] + ([("an", sdt, (ns, na))] if na else [])
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise CorruptBinaryError("Invalid C3D frame layout") from exc
    _req(off + nt * dt_f.itemsize <= len(raw), "C3D data section truncated")
    buf = np.frombuffer(raw, dtype=dt_f, count=nt, offset=off)
    xyz = buf["pts"][:, :, :3].astype(np.float64)
    w4 = buf["pts"][:, :, 3].astype(np.float64) if f32 else buf["pts"][:, :, 3]
    occ, rsc = w4 < 0, abs(scale) * u2m
    if f32:
        occ = _f32_occupancy(xyz, w4, occ)
    pos = xyz * (u2m if f32 else rsc)
    w4i = np.where(occ, 0, (np.rint(w4) if f32 else w4).astype(np.int64))
    pos[occ] = np.nan
    masks = np.where(occ, 0, (w4i >> 8) & 0xFF).astype(np.uint16)
    res = np.where(occ, -1.0, (w4i & 0xFF) * rsc).astype(np.float64)
    an: np.ndarray | None = None
    if na > 0:
        an_arr = np.ascontiguousarray(np.swapaxes(buf["an"].astype(np.float64), 1, 2))
        _req(bool(np.all(np.isfinite(an_arr))), "Non-finite C3D analog")
        an_arr.setflags(write=False)
        an = an_arr
    for arr in (pos, res, masks):
        arr.setflags(write=False)
    a_hz = arate if na else 0.0
    return ParsedMocapTrajectory("c3d", rate, lbls, pos, res, masks, an, a_hz, adv)


def parse_c3d_file(path: Path | str, *, allowed_root: Path) -> ParsedMocapTrajectory:
    """Safely validate path boundaries and parse an Intel-endian C3D file."""
    return parse_c3d_bytes(_read_safe_bytes(path, allowed_root))


def _map_rw3_trajectory(traj: RW3Trajectory) -> ParsedMocapTrajectory:
    lbls = tuple(traj.marker_names)
    nt, nm = len(traj.frames), len(lbls)
    _req(0 <= nt <= MAX_FRAMES and 1 <= nm <= MAX_POINTS, "Counts", ParserError)
    ok_l = all(s and all(32 <= ord(c) != 127 for c in s) for s in lbls)
    _req(ok_l, "Bad RW3 label", ParserError)
    pos = np.asarray(
        [
            [[fr.markers[lb].x, fr.markers[lb].y, fr.markers[lb].z] for lb in lbls]
            for fr in traj.frames
        ],
        dtype=np.float64,
    )
    rots = np.asarray(
        [[rmap[lb] for lb in lbls] for rmap in traj.rotations],
        dtype=np.float64,
    )
    pos.setflags(write=False)
    rots.setflags(write=False)
    return ParsedMocapTrajectory(
        "rw3", float(traj.rate_hz), lbls, pos, None, None, None, 0.0, None, rots
    )


def _parse_rw3_bytes(raw: bytes) -> ParsedMocapTrajectory:
    _req(0 < len(raw) <= MAX_FILE_BYTES, "RW3 payload size out of bounds", ParserError)
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir) / "capture.rw3"
        tmp_path.write_bytes(raw)
        try:
            traj = RW3Adapter().load(tmp_path)
        except UnverifiedRW3SchemaError as exc:
            raise ParserError("Invalid RW3 data") from exc
    return _map_rw3_trajectory(traj)


def parse_rw3_text(text: str) -> ParsedMocapTrajectory:
    """Parse an RW3 sectioned text trajectory into SI meters via ``RW3Adapter``."""
    _req(isinstance(text, str), "RW3 input must be str", ParserError)
    try:
        raw = text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ParserError("RW3 input contains invalid Unicode") from exc
    return _parse_rw3_bytes(raw)


def parse_rw3_file(path: Path | str, *, allowed_root: Path) -> ParsedMocapTrajectory:
    """Safely validate path boundaries and parse an RW3 file via ``RW3Adapter``."""
    return _parse_rw3_bytes(_read_safe_bytes(path, allowed_root))
