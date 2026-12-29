"""Pure-Python Intel-endian C3D and RW3 parsers for SwingLab (#17914)."""

from __future__ import annotations

import math
import stat
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

import numpy as np

MAX_FILE_BYTES: Final[int] = 32 * 1024 * 1024
MAX_FRAMES: Final[int] = 200_000
MAX_POINTS: Final[int] = 1024
MAX_ANALOG_CHANNELS: Final[int] = 128
MAX_PARAM_STEPS: Final[int] = 4096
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
    out = float(v)
    _req(math.isfinite(out) and (out > 0.0 if pos else out >= 0.0), "Bad float", err)
    return out


@dataclass(frozen=True, slots=True)
class ParsedMocapTrajectory:
    """Immutable SI-unit motion-capture trajectory returned by SwingLab parsers."""

    source_format: Literal["c3d", "rw3"]
    sample_rate_hz: float
    marker_labels: tuple[str, ...]
    positions_m: np.ndarray
    residuals: np.ndarray | None
    camera_masks: np.ndarray | None
    analog_data: np.ndarray | None
    analog_rate_hz: float
    advisory_screen_axes: tuple[str, str] | None

    def __post_init__(self) -> None:
        _req(self.source_format in ("c3d", "rw3"), "Invalid format", ParserError)
        _flt(self.sample_rate_hz, True)
        _flt(self.analog_rate_hz, False)
        p = self.positions_m
        ok = p.ndim == 3 and p.shape[2] == 3 and p.dtype == np.float64
        ok = ok and not p.flags.writeable and len(self.marker_labels) == p.shape[1]
        _req(ok, "Invalid positions_m or labels", ParserError)


def _safe_file(path: Path | str, root: Path | str) -> Path:
    ok_p = isinstance(path, (str, Path)) and isinstance(root, (str, Path))
    ok_b = not any(isinstance(x, (bool, np.bool_)) for x in (path, root))
    _req(ok_p and ok_b, "Path args must be Path or str", ParserError)
    bad = "\x00" in f"{path}{root}" or ".." in Path(path).parts
    _req(not bad, "Unsafe path component", PathBoundaryError)
    try:
        rr, rp = Path(root).resolve(strict=True), Path(path).resolve(strict=True)
    except OSError as exc:
        raise PathBoundaryError("Cannot resolve path") from exc
    st = rp.stat()
    ok_r = rr.is_dir() and rp.is_relative_to(rr) and stat.S_ISREG(st.st_mode)
    _req(ok_r, "Path boundary violation", PathBoundaryError)
    _req(0 < st.st_size <= MAX_FILE_BYTES, "File size out of bounds")
    return rp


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
        nxt = ne + struct.unpack_from("<h", data, ne)[0]
        _req(ne < nxt <= len(data), "Invalid param next_offset")
        if gid < 0:
            groups[abs(gid)] = name
        else:
            _req(ne + 4 <= nxt, "Truncated param payload")
            dt, nd = struct.unpack_from("<bB", data, ne + 2)
            ps = ne + 4 + nd
            _req(dt in _DT_SZ and ps <= nxt, "Bad param dtype/dims")
            dm = tuple(data[ne + 4 : ps])
            pe = ps + _DT_SZ[dt] * math.prod(dm)
            _req(pe <= nxt, "Param payload overflow")
            recs.append((gid, name, dt, dm, data[ps:pe]))
        cur = nxt
    else:
        raise CorruptBinaryError("Parameter step limit exceeded")
    return {(groups[g], n): (dt, dm, pl) for g, n, dt, dm, pl in recs if g in groups}


def parse_c3d_bytes(data: bytes | bytearray | memoryview) -> ParsedMocapTrajectory:
    """Parse an Intel little-endian (processor 84) C3D binary payload into SI meters."""
    _req(isinstance(data, (bytes, bytearray, memoryview)), "C3D input must be bytes")
    raw = bytes(data)
    ok_h = 512 <= len(raw) <= MAX_FILE_BYTES and raw[0] >= 2 and raw[1] == 0x50
    _req(ok_h and (p_off := (raw[0] - 1) * 512) + 4 <= len(raw), "Bad C3D header")
    _req(raw[p_off + 3] == 84, "Unsupported C3D processor", UnsupportedProcessorError)
    pm = _walk_params(raw, p_off)

    def pf(g: str, n: str, d: float | None = None) -> float:
        rec = pm.get((g, n))
        if rec is None:
            _req(d is not None, f"Missing {g}:{n}")
            return 0.0 if d is None else d
        fmt = {1: "<b", 2: "<h", 4: "<f"}.get(rec[0])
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

    def pi(g: str, n: str, lo: int, hi: int, d: float | None = None) -> int:
        v = pf(g, n, d)
        _req(math.isfinite(v) and v.is_integer() and lo <= int(v) <= hi, f"Bad {g}:{n}")
        return int(v)

    d_start = pi("POINT", "DATA_START", 2, 65535)
    nt, nm = pi("POINT", "FRAMES", 0, MAX_FRAMES), pi("POINT", "USED", 1, MAX_POINTS)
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
    ns = round(arate / rate) if na > 0 else 0
    ok_a = not na or (arate > 0.0 and ns >= 1 and abs(arate - ns * rate) <= 1e-6 * rate)
    _req(ok_a, "Bad ANALOG:RATE ratio")
    adv: tuple[str, str] | None = None
    if ("POINT", "X_SCREEN") in pm and ("POINT", "Y_SCREEN") in pm:
        xs, ys = ps("POINT", "X_SCREEN")[0].strip(), ps("POINT", "Y_SCREEN")[0].strip()
        adv = (xs, ys) if xs and ys else None
    f32, off, sdt = scale < 0.0, (d_start - 1) * 512, "<f4" if scale < 0.0 else "<i2"
    dt_f = np.dtype([("pts", sdt, (nm, 4))] + ([("an", sdt, (ns, na))] if na else []))
    _req(off + nt * dt_f.itemsize <= len(raw), "C3D data section truncated")
    buf = np.frombuffer(raw, dtype=dt_f, count=nt, offset=off)
    xyz = buf["pts"][:, :, :3].astype(np.float64)
    w4 = buf["pts"][:, :, 3].astype(np.float64) if f32 else buf["pts"][:, :, 3]
    occ, rsc = w4 < 0, abs(scale) * u2m
    if f32:
        ok_f = bool(np.all(np.isfinite(w4)) and np.all(np.isfinite(xyz[~occ])))
        _req(ok_f and not np.any(w4[~occ] > 65535.0), "Invalid C3D float32 point")
    pos = xyz * (u2m if f32 else rsc)
    w4i = np.where(occ, 0, (np.rint(w4) if f32 else w4).astype(np.int64))
    pos[occ] = np.nan
    masks = np.where(occ, 0, (w4i >> 8) & 0xFF).astype(np.uint16)
    res = np.where(occ, -1.0, (w4i & 0xFF) * rsc).astype(np.float64)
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
    return parse_c3d_bytes(_safe_file(path, allowed_root).read_bytes())


def parse_rw3_text(text: str) -> ParsedMocapTrajectory:
    """Parse an RW3 sectioned text trajectory into SI meters."""
    _req(isinstance(text, str), "RW3 input must be str", ParserError)
    secs: dict[str, list[str]] = {}
    cur: str | None = None
    for ln in text.removeprefix("\ufeff").replace("\r\n", "\n").splitlines():
        st = ln.strip()
        if st.startswith("[") and st.endswith("]") and "\t" not in st:
            cur = st[1:-1].strip().lower()
            secs.setdefault(cur, [])
        elif cur is not None and st:
            secs[cur].append(ln)
    req = ("units", "sample rate", "samples", "items", "data")
    _req(all(secs.get(k) for k in req), "Missing required RW3 section", ParserError)
    uk = secs["units"][0].strip().lower()
    _req(uk in _UNITS, "Unsupported RW3 units", ParserError)
    u2m, dl = _UNITS[uk], secs["data"]
    suf = "\t" if dl[0].endswith("\t") else ""
    cols = dl[0].removesuffix(suf).split("\t")
    try:
        rate = _flt(float(secs["sample rate"][0].strip()), True)
        nt, nm = int(secs["samples"][0].strip()), int(secs["items"][0].strip())
        _req(0 <= nt <= MAX_FRAMES and 1 <= nm <= MAX_POINTS, "Counts", ParserError)
        _req(len(cols) == 3 * nm and len(dl) - 1 == nt, "Shape mismatch", ParserError)
        lbls = tuple(cols[3 * i][:-2] for i in range(nm))
        for i, lb in enumerate(lbls):
            ok_t = cols[3 * i : 3 * i + 3] == [f"{lb}|X", f"{lb}|Y", f"{lb}|Z"]
            ok_c = bool(lb) and all(32 <= ord(c) != 127 for c in lb)
            _req(ok_t and ok_c, "Bad RW3 label", ParserError)
        rows = [[float(c) for c in r.removesuffix(suf).split("\t")] for r in dl[1:]]
    except (ValueError, OverflowError) as exc:
        raise ParserError("Invalid RW3 data") from exc
    ok_r = all(len(r) == 3 * nm and all(math.isfinite(v) for v in r) for r in rows)
    _req(ok_r, "Invalid RW3 row", ParserError)
    pos = np.asarray(rows, dtype=np.float64).reshape(nt, nm, 3) * u2m
    pos.setflags(write=False)
    return ParsedMocapTrajectory("rw3", rate, lbls, pos, None, None, None, 0.0, None)


def parse_rw3_file(path: Path | str, *, allowed_root: Path) -> ParsedMocapTrajectory:
    """Safely validate path boundaries and parse an RW3 text file."""
    try:
        return parse_rw3_text(_safe_file(path, allowed_root).read_text("utf-8"))
    except UnicodeDecodeError as exc:
        raise ParserError("RW3 file is not valid UTF-8") from exc
