"""Pure-Python Intel-endian C3D and RW3 parsers for SwingLab (#17914)."""

from __future__ import annotations

import math
import os
import stat
import struct
from collections.abc import Callable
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
MAX_ANALOG_PER_FRAME: Final[int] = 4096
MAX_PARAM_STEPS: Final[int] = 4096
_SO3_TOL: Final[float] = 1e-6
_WIN_RESERVED: Final[frozenset[str]] = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        "CONIN$",
        "CONOUT$",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)
_UNITS: Final[dict[str, float]] = {"mm": 1e-3, "cm": 1e-2, "m": 1.0}
_DT_SZ: Final[dict[int, int]] = {-1: 1, 1: 1, 2: 2, 4: 4}
_PMap = dict[tuple[str, str], tuple[int, tuple[int, ...], bytes]]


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
    try:
        out = float(v)
    except OverflowError as exc:
        raise err("Numeric overflow") from exc
    _req(math.isfinite(out) and (out > 0.0 if pos else out >= 0.0), "Bad float", err)
    return 0.0 if out == 0.0 else out


def _finite_scalar(v: object, err: type[ParserError] = ParserError) -> float:
    _req(not isinstance(v, (bool, np.bool_)), "Boolean not allowed", err)
    if not isinstance(v, (int, float, np.integer, np.floating)):
        raise err("Expected numeric value")
    try:
        out = float(v)
    except OverflowError as exc:
        raise err("Numeric overflow") from exc
    _req(math.isfinite(out), "Non-finite scalar", err)
    return 0.0 if out == 0.0 else out


def _validate_labels(labels: object, expected: int) -> None:
    if not isinstance(labels, tuple) or len(labels) != expected:
        raise ParserError("Bad labels")
    for item in labels:
        ok = (
            isinstance(item, str)
            and bool(item.strip())
            and all(32 <= ord(c) != 127 for c in item)
        )
        _req(ok, "Invalid marker label", ParserError)
    _req(len(set(labels)) == expected, "Duplicate marker labels", ParserError)


def _validate_so3(rots: np.ndarray) -> None:
    _req(bool(np.all(np.isfinite(rots))), "Non-finite rotations", ParserError)
    if rots.size == 0:
        return
    gram = np.matmul(np.swapaxes(rots, -1, -2), rots)
    orth_err = float(np.max(np.abs(gram - np.eye(3))))
    dets = np.linalg.det(rots)
    ok = orth_err <= _SO3_TOL and bool(np.all(np.abs(dets - 1.0) <= _SO3_TOL))
    _req(ok, "Rotations must belong to SO(3)", ParserError)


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
        object.__setattr__(self, "sample_rate_hz", _flt(self.sample_rate_hz, True))
        object.__setattr__(self, "analog_rate_hz", _flt(self.analog_rate_hz, False))
        p = self.positions_m
        ok_p = (
            isinstance(p, np.ndarray)
            and p.ndim == 3
            and p.shape[2] == 3
            and p.dtype == np.float64
            and not p.flags.writeable
        )
        _req(ok_p, "Invalid positions_m", ParserError)
        _validate_labels(self.marker_labels, p.shape[1])
        if self.source_format == "rw3":
            _req(bool(np.all(np.isfinite(p))), "Non-finite positions_m", ParserError)
        else:
            _req(not bool(np.any(np.isinf(p))), "Infinite positions_m", ParserError)
        if self.residuals is not None:
            res = self.residuals
            ok_res = (
                isinstance(res, np.ndarray)
                and res.shape == (p.shape[0], p.shape[1])
                and res.dtype == np.float64
                and not res.flags.writeable
                and bool(np.all(np.isfinite(res)))
                and bool(np.all((res == -1.0) | (res >= 0.0)))
            )
            _req(ok_res, "Invalid residuals", ParserError)
        if self.camera_masks is not None:
            cm = self.camera_masks
            ok_cm = (
                isinstance(cm, np.ndarray)
                and cm.shape == (p.shape[0], p.shape[1])
                and cm.dtype == np.uint16
                and not cm.flags.writeable
                and bool(np.all(cm <= 0x7F))
            )
            _req(ok_cm, "Invalid camera_masks", ParserError)
        if self.analog_data is not None:
            an = self.analog_data
            ok_an = (
                isinstance(an, np.ndarray)
                and an.ndim == 3
                and an.shape[0] == p.shape[0]
                and an.shape[1] >= 1
                and an.shape[2] >= 1
                and an.dtype == np.float64
                and not an.flags.writeable
                and bool(np.all(np.isfinite(an)))
            )
            _req(ok_an, "Invalid analog_data", ParserError)
        if self.advisory_screen_axes is not None:
            ax = self.advisory_screen_axes
            ok_ax = (
                isinstance(ax, tuple)
                and len(ax) == 2
                and all(isinstance(s, str) and bool(s.strip()) for s in ax)
            )
            _req(ok_ax, "Invalid advisory_screen_axes", ParserError)
        if self.rotations is not None:
            r = self.rotations
            ok_r = (
                isinstance(r, np.ndarray)
                and r.ndim == 4
                and r.shape == (p.shape[0], p.shape[1], 3, 3)
                and r.dtype == np.float64
                and not r.flags.writeable
            )
            _req(ok_r, "Invalid rotations", ParserError)
            _validate_so3(r)


def _check_path_syntax(val: Path | str) -> Path:
    raw = str(val)
    _req(bool(raw) and "\x00" not in raw, "Unsafe path component", PathBoundaryError)
    _req(not raw.startswith(("\\\\", "//")), "UNC path not allowed", PathBoundaryError)
    has_drive = (
        len(raw) >= 3 and raw[0].isalpha() and raw[1] == ":" and raw[2] in ("\\", "/")
    )
    _req(
        ":" not in (raw[2:] if has_drive else raw),
        "ADS path not allowed",
        PathBoundaryError,
    )
    p = Path(raw)
    _req(".." not in p.parts, "Parent traversal not allowed", PathBoundaryError)
    for part in p.parts:
        if part in ("/", "\\", p.anchor) or (len(part) >= 2 and part[1] == ":"):
            continue
        stem = part.split(".", 1)[0].rstrip(" ").upper()
        _req(stem not in _WIN_RESERVED, "Reserved device name", PathBoundaryError)
    return p


def _assert_no_symlinks(p: Path) -> None:
    cand = p if p.is_absolute() else Path.cwd() / p
    for anc in (cand, *cand.parents):
        if anc == anc.parent:
            break
        try:
            if anc.is_symlink():
                raise PathBoundaryError("Symlink component not allowed")
        except OSError as exc:
            raise PathBoundaryError("Cannot inspect path") from exc


def _validate_file_paths(path: Path | str, root: Path | str) -> tuple[Path, Path]:
    ok_p = isinstance(path, (str, Path)) and isinstance(root, (str, Path))
    ok_b = not any(isinstance(x, (bool, np.bool_)) for x in (path, root))
    _req(ok_p and ok_b, "Path args must be Path or str", ParserError)
    pp, pr = _check_path_syntax(path), _check_path_syntax(root)
    _assert_no_symlinks(pr)
    _assert_no_symlinks(pp)
    try:
        rr, rp = pr.resolve(strict=True), pp.resolve(strict=True)
    except OSError as exc:
        raise PathBoundaryError("Cannot resolve path") from exc
    _req(
        rr.is_dir() and rp.is_relative_to(rr),
        "Path boundary violation",
        PathBoundaryError,
    )
    return rr, rp


def _open_safe_fd(rr: Path, rp: Path) -> int:
    rel = rp.relative_to(rr).parts
    _req(bool(rel), "Path boundary violation", PathBoundaryError)
    o_nofollow = getattr(os, "O_NOFOLLOW", 0)
    o_dir = getattr(os, "O_DIRECTORY", 0)
    o_nonblock = getattr(os, "O_NONBLOCK", 0)
    o_binary = getattr(os, "O_BINARY", 0)
    if os.open in os.supports_dir_fd and o_nofollow and o_dir:
        dfd: int | None = None
        try:
            dfd = os.open(rr, os.O_RDONLY | o_dir | o_nofollow)
            for seg in rel[:-1]:
                nxt = os.open(seg, os.O_RDONLY | o_dir | o_nofollow, dir_fd=dfd)
                os.close(dfd)
                dfd = nxt
            return os.open(rel[-1], os.O_RDONLY | o_nofollow | o_nonblock, dir_fd=dfd)
        except OSError as exc:
            raise PathBoundaryError("Cannot open safe file") from exc
        finally:
            if dfd is not None:
                os.close(dfd)
    try:
        lst = os.lstat(rp)
    except OSError as exc:
        raise PathBoundaryError("Cannot stat file") from exc
    ok_l = not stat.S_ISLNK(lst.st_mode) and stat.S_ISREG(lst.st_mode)
    _req(ok_l, "Path boundary violation", PathBoundaryError)
    try:
        fd = os.open(rp, os.O_RDONLY | o_binary | o_nofollow)
    except OSError as exc:
        raise PathBoundaryError("Cannot open safe file") from exc
    try:
        st = os.fstat(fd)
        same = not (lst.st_ino and st.st_ino) or (
            st.st_ino == lst.st_ino and st.st_dev == lst.st_dev
        )
        _req(
            stat.S_ISREG(st.st_mode) and same,
            "Path boundary violation",
            PathBoundaryError,
        )
    except Exception:
        os.close(fd)
        raise
    return fd


def _safe_file(path: Path | str, root: Path | str) -> Path:
    rr, rp = _validate_file_paths(path, root)
    fd = _open_safe_fd(rr, rp)
    try:
        st = os.fstat(fd)
        _req(stat.S_ISREG(st.st_mode), "Path boundary violation", PathBoundaryError)
        _req(0 < st.st_size <= MAX_FILE_BYTES, "File size out of bounds")
    finally:
        os.close(fd)
    return rp


def _read_safe_bytes(path: Path | str, root: Path | str) -> bytes:
    rr, rp = _validate_file_paths(path, root)
    fd = _open_safe_fd(rr, rp)
    try:
        st = os.fstat(fd)
        _req(stat.S_ISREG(st.st_mode), "Path boundary violation", PathBoundaryError)
        _req(0 < st.st_size <= MAX_FILE_BYTES, "File size out of bounds")
        chunks: list[bytes] = []
        total = 0
        while total <= MAX_FILE_BYTES:
            chunk = os.read(fd, min(65536, MAX_FILE_BYTES + 1 - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
        _req(0 < total <= MAX_FILE_BYTES, "File size out of bounds")
        return b"".join(chunks)
    except OSError as exc:
        raise PathBoundaryError("Cannot read safe file") from exc
    finally:
        os.close(fd)


def _walk_params(data: bytes, offset: int, end: int | None = None) -> _PMap:
    limit = len(data) if end is None else min(len(data), end)
    cur, seen, groups = offset + 4, set(), {}
    recs: list[tuple[int, str, int, tuple[int, ...], bytes]] = []
    for _ in range(MAX_PARAM_STEPS):
        _req(cur not in seen and cur + 2 <= limit, "Param cycle/truncation")
        seen.add(cur)
        nlen, gid = struct.unpack_from("<bb", data, cur)
        if nlen == 0 or gid == 0:
            break
        ne = cur + 2 + abs(nlen)
        _req(ne + 2 <= limit, "Truncated param header")
        try:
            name = data[cur + 2 : ne].decode("ascii").strip().upper()
        except UnicodeDecodeError as exc:
            raise CorruptBinaryError("Non-ASCII param name") from exc
        step = struct.unpack_from("<h", data, ne)[0]
        _req(step == 0 or 2 <= step <= limit - ne, "Invalid param next_offset")
        bound = limit if step == 0 else ne + step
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


def _c3d_frame_count(pm: _PMap, pi_fn: Callable[[str, str, int, int], int]) -> int:
    rec = pm.get(("POINT", "LONG_FRAMES"))
    if rec is not None:
        dt, _, pl = rec
        if dt == 4 and len(pl) >= 4:
            val = float(struct.unpack_from("<f", pl, 0)[0])
            _req(math.isfinite(val) and val.is_integer(), "Bad POINT:LONG_FRAMES")
            nt = int(val)
        elif dt == 2 and len(pl) == 4:
            nt = int(struct.unpack_from("<i", pl, 0)[0])
        elif dt == 2 and len(pl) == 2:
            nt = int(struct.unpack_from("<h", pl, 0)[0])
        else:
            raise CorruptBinaryError("Bad POINT:LONG_FRAMES")
        _req(0 <= nt <= MAX_FRAMES, "POINT:LONG_FRAMES out of bounds")
        return nt
    return pi_fn("POINT", "FRAMES", 0, 65535)


def parse_c3d_bytes(data: bytes | bytearray | memoryview) -> ParsedMocapTrajectory:
    """Parse an Intel little-endian (processor 84) C3D binary payload into SI meters.

    ``analog_data`` holds raw sample values; ``ANALOG:SCALE``, ``ANALOG:GEN_SCALE``,
    and ``ANALOG:OFFSET`` are not applied.
    """
    _req(isinstance(data, (bytes, bytearray, memoryview)), "C3D input must be bytes")
    raw = bytes(data)
    ok_h = 512 <= len(raw) <= MAX_FILE_BYTES and raw[0] >= 2 and raw[1] == 0x50
    _req(ok_h and (p_off := (raw[0] - 1) * 512) + 4 <= len(raw), "Bad C3D header")
    _req(raw[p_off + 3] == 84, "Unsupported C3D processor", UnsupportedProcessorError)
    n_pblk = raw[p_off + 2]
    p_end = p_off + n_pblk * 512
    _req(n_pblk >= 1 and p_end <= len(raw), "Invalid C3D parameter block count")
    pm = _walk_params(raw, p_off, p_end)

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
    off = (d_start - 1) * 512
    _req(off >= p_end, "C3D DATA_START overlaps parameter blocks")
    nt = _c3d_frame_count(pm, pi)
    nm = pi("POINT", "USED", 1, MAX_POINTS)
    na, scale = pi("ANALOG", "USED", 0, MAX_ANALOG_CHANNELS, 0.0), pf("POINT", "SCALE")
    _req(math.isfinite(scale) and scale != 0.0, "POINT:SCALE must be finite non-zero")
    rate = _flt(pf("POINT", "RATE"), True, CorruptBinaryError)
    uk = ps("POINT", "UNITS")[0].strip().lower()
    _req(uk in _UNITS, "Unsupported POINT:UNITS", ParserError)
    u2m = _UNITS[uk]
    rlbls = list(ps("POINT", "LABELS"))
    suffix = 2
    while len(rlbls) < nm and ("POINT", f"LABELS{suffix}") in pm:
        rlbls.extend(ps("POINT", f"LABELS{suffix}"))
        suffix += 1
    _req(len(rlbls) >= nm, "Insufficient POINT:LABELS")
    lbls = tuple(s.strip() for s in rlbls[:nm])
    ok_l = (
        all(s and s.isascii() and all(32 <= ord(c) != 127 for c in s) for s in lbls)
        and len(set(lbls)) == nm
    )
    _req(ok_l, "Bad or duplicate C3D label", ParserError)
    arate = _flt(pf("ANALOG", "RATE", 0.0), False, CorruptBinaryError)
    ns = 0
    if na > 0:
        _req(arate > 0.0, "Bad ANALOG:RATE ratio")
        ratio = arate / rate
        _req(
            math.isfinite(ratio) and 1.0 <= ratio <= MAX_ANALOG_PER_FRAME,
            "Bad ANALOG:RATE ratio",
        )
        ns = round(ratio)
        ok_a = 1 <= ns <= MAX_ANALOG_PER_FRAME and abs(arate - ns * rate) <= 1e-6 * rate
        _req(ok_a, "Bad ANALOG:RATE ratio")
    adv: tuple[str, str] | None = None
    if ("POINT", "X_SCREEN") in pm and ("POINT", "Y_SCREEN") in pm:
        xs, ys = ps("POINT", "X_SCREEN")[0].strip(), ps("POINT", "Y_SCREEN")[0].strip()
        adv = (xs, ys) if xs and ys else None
    f32 = scale < 0.0
    sdt = "<f4" if f32 else "<i2"
    an_dt = sdt
    if ("ANALOG", "FORMAT") in pm:
        afmt = ps("ANALOG", "FORMAT")[0].strip().upper()
        _req(afmt in ("SIGNED", "UNSIGNED"), "Unsupported ANALOG:FORMAT")
        if not f32 and afmt == "UNSIGNED":
            an_dt = "<u2"
    dt_f = np.dtype([("pts", sdt, (nm, 4))] + ([("an", an_dt, (ns, na))] if na else []))
    _req(off + nt * dt_f.itemsize <= len(raw), "C3D data section truncated")
    buf = np.frombuffer(raw, dtype=dt_f, count=nt, offset=off)
    xyz = buf["pts"][:, :, :3].astype(np.float64)
    w4 = buf["pts"][:, :, 3].astype(np.float64) if f32 else buf["pts"][:, :, 3]
    occ = w4 < 0
    rsc = abs(scale) * u2m
    _req(math.isfinite(rsc) and rsc > 0.0, "POINT:SCALE overflow")
    if f32:
        w4_ok = w4[~occ]
        ok_f = (
            bool(np.all(np.isfinite(w4)))
            and bool(np.all(np.isfinite(xyz[~occ])))
            and bool(np.all(w4_ok <= 32767.0))
            and bool(np.all(w4_ok == np.trunc(w4_ok)))
        )
        _req(ok_f, "Invalid C3D float32 point")
    safe_xyz = np.where(occ[..., np.newaxis], 0.0, xyz)
    with np.errstate(over="ignore", invalid="ignore"):
        pos = safe_xyz * (u2m if f32 else rsc)
    _req(bool(np.all(np.isfinite(pos))), "Non-finite C3D position")
    pos[occ] = np.nan
    w4i = np.where(occ, 0, w4.astype(np.int64))
    masks = np.where(occ, 0, (w4i >> 8) & 0x7F).astype(np.uint16)
    with np.errstate(over="ignore", invalid="ignore"):
        res = np.where(occ, -1.0, (w4i & 0xFF) * rsc).astype(np.float64)
    _req(bool(np.all(np.isfinite(res))), "Non-finite C3D residual")
    an: np.ndarray | None = None
    if na > 0:
        an = np.ascontiguousarray(np.swapaxes(buf["an"].astype(np.float64), 1, 2))
        _req(bool(np.all(np.isfinite(an))), "Non-finite C3D analog")
        an.setflags(write=False)
    for arr in (pos, res, masks):
        arr.setflags(write=False)
    a_hz = arate if na else 0.0
    return ParsedMocapTrajectory("c3d", rate, lbls, pos, res, masks, an, a_hz, adv)


def parse_c3d_file(path: Path | str, *, allowed_root: Path) -> ParsedMocapTrajectory:
    """Safely validate path boundaries and parse an Intel-endian C3D file."""
    return parse_c3d_bytes(_read_safe_bytes(path, allowed_root))


def _extract_rot_matrix(raw_mat: object) -> list[list[float]]:
    if isinstance(raw_mat, np.ndarray):
        _req(
            raw_mat.shape == (3, 3)
            and raw_mat.dtype != np.bool_
            and np.issubdtype(raw_mat.dtype, np.number),
            "Invalid RW3 rotation matrix",
            ParserError,
        )
        return [[_finite_scalar(v) for v in row] for row in raw_mat.tolist()]
    if not isinstance(raw_mat, (list, tuple)) or len(raw_mat) != 3:
        raise ParserError("Invalid RW3 rotation matrix")
    out: list[list[float]] = []
    for row in raw_mat:
        if not isinstance(row, (list, tuple)) or len(row) != 3:
            raise ParserError("Invalid RW3 rotation row")
        out.append([_finite_scalar(v) for v in row])
    return out


def _map_rw3_trajectory(traj: RW3Trajectory) -> ParsedMocapTrajectory:
    try:
        lbls = tuple(traj.marker_names)
        frames = traj.frames
        rot_list = traj.rotations
        rate_val = traj.rate_hz
    except (AttributeError, TypeError) as exc:
        raise ParserError("Malformed RW3 trajectory") from exc
    nt, nm = len(frames), len(lbls)
    _req(0 <= nt <= MAX_FRAMES and 1 <= nm <= MAX_POINTS, "Counts", ParserError)
    _req(len(rot_list) == nt, "RW3 frame/rotation count mismatch", ParserError)
    _validate_labels(lbls, nm)
    rate = _flt(rate_val, True, ParserError)
    pos: np.ndarray
    rots: np.ndarray
    if nt == 0:
        pos = np.empty((0, nm, 3), dtype=np.float64)
        rots = np.empty((0, nm, 3, 3), dtype=np.float64)
    else:
        try:
            pos_rows = [
                [
                    [
                        _finite_scalar(fr.markers[lb].x),
                        _finite_scalar(fr.markers[lb].y),
                        _finite_scalar(fr.markers[lb].z),
                    ]
                    for lb in lbls
                ]
                for fr in frames
            ]
            rot_rows = [
                [_extract_rot_matrix(rmap[lb]) for lb in lbls] for rmap in rot_list
            ]
        except (KeyError, AttributeError, TypeError, IndexError, ValueError) as exc:
            if isinstance(exc, ParserError):
                raise
            raise ParserError("Invalid RW3 trajectory payload") from exc
        pos = np.asarray(pos_rows, dtype=np.float64)
        rots = np.asarray(rot_rows, dtype=np.float64)
    pos.setflags(write=False)
    rots.setflags(write=False)
    return ParsedMocapTrajectory(
        "rw3", rate, lbls, pos, None, None, None, 0.0, None, rots
    )


def _parse_rw3_bytes(raw: bytes) -> ParsedMocapTrajectory:
    _req(0 < len(raw) <= MAX_FILE_BYTES, "RW3 payload size out of bounds", ParserError)
    try:
        traj = RW3Adapter().load_bytes(raw)
    except (
        UnverifiedRW3SchemaError,
        ValueError,
        KeyError,
        OSError,
        IndexError,
        TypeError,
        UnicodeDecodeError,
        OverflowError,
        AttributeError,
    ) as exc:
        raise ParserError("Invalid RW3 data") from exc
    return _map_rw3_trajectory(traj)


def parse_rw3_text(text: str) -> ParsedMocapTrajectory:
    """Parse an RW3 sectioned text trajectory into SI meters via ``RW3Adapter``."""
    _req(isinstance(text, str), "RW3 input must be str", ParserError)
    try:
        raw = text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ParserError("Invalid RW3 UTF-8 text") from exc
    return _parse_rw3_bytes(raw)


def parse_rw3_file(path: Path | str, *, allowed_root: Path) -> ParsedMocapTrajectory:
    """Safely validate path boundaries and parse an RW3 file via ``RW3Adapter``."""
    return _parse_rw3_bytes(_read_safe_bytes(path, allowed_root))
