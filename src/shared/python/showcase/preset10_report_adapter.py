"""Load hash-pinned Preset 10 stills for a package-relative Swing Report."""

import hashlib
import hmac
import json
import math
import re
import struct
import zlib
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, fields
from html import escape
from pathlib import Path
from types import MappingProxyType
from typing import Any, BinaryIO, Final, Literal, NoReturn

SCHEMA_VERSION: Final = "1.0"
PRESET_ID: Final = "10_ZTCF_ZVCF_Hand_Forces"
WIDTH_4K: Final = 3840
HEIGHT_4K: Final = 2160
PNG_SIGNATURE: Final = b"\x89PNG\r\n\x1a\n"
PNG_IHDR_HEADER: Final = b"\x00\x00\x00\rIHDR"
MAX_SAMPLE_TIME_DELTA_S: Final = 0.05
MAX_MANIFEST_BYTES: Final = 4 * 1024 * 1024
MAX_STILLS: Final = 32
MAX_MANIFEST_DEPTH: Final = 16
SHA256_RE = re.compile(r"^[0-9a-f]{64}\Z")
INVALID = "INVALID_METADATA"
UNSAFE = "UNSAFE_ASSET_PATH"


class Preset10ReportAdapterError(ValueError):
    def __init__(self, message: str, *, code: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code


def _fail(code: str) -> NoReturn:
    raise Preset10ReportAdapterError("Invalid Preset 10 package", code=code)


def _check(ok: object, code: str = INVALID) -> None:
    if not ok:
        _fail(code)


def validate_manifest_structure(
    payload: Any,
    *,
    max_depth: int = MAX_MANIFEST_DEPTH,
    allow_config_flags: bool = False,
) -> None:
    """Bound depth and reject cycles and booleans except optional render flags."""
    stack = [(payload, 0, False, False)]
    ancestors: set[int] = set()
    while stack:
        node, depth, exiting, flags = stack.pop()
        if exiting:
            ancestors.remove(id(node))
        elif isinstance(node, (Mapping, list, tuple)):
            _check(
                depth <= max_depth and id(node) not in ancestors,
                "MANIFEST_DEPTH_OR_CYCLE",
            )
            ancestors.add(id(node))
            stack.append((node, depth, True, flags))
            children = node.items() if isinstance(node, Mapping) else enumerate(node)
            for key, child in children:
                config = (
                    allow_config_flags
                    and depth == 0
                    and key == "extra_config"
                    and isinstance(child, Mapping)
                )
                stack.append((child, depth + 1, False, flags or config))
        elif isinstance(node, bool) and not flags:
            _fail("BOOL_NOT_ALLOWED")


def _text(x: Any, code: str = INVALID) -> str:
    _check(not isinstance(x, bool), "BOOL_NOT_ALLOWED")
    if not isinstance(x, str) or not x.strip():
        _fail(code)
    return x


def _number(x: Any) -> float:
    _check(not isinstance(x, bool), "BOOL_NOT_ALLOWED")
    try:
        _check(isinstance(x, (int, float)) and math.isfinite(x))
    except OverflowError:
        _fail(INVALID)
    return float(x) or 0.0


def _freeze(x: Any) -> Any:
    if isinstance(x, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in x.items()})
    if isinstance(x, (tuple, list)):
        return tuple(_freeze(v) for v in x)
    return _number(x) if isinstance(x, (int, float)) else x


@dataclass(frozen=True, slots=True)
class StillMetadata:
    interpolated_event_time_s: float
    rendered_sample_time_s: float
    force_n: tuple[float, float, float]
    moment_nm: tuple[float, float, float]
    dominance_index: float
    detector_settings: Mapping[str, Any]
    gravity_mps2: float
    allocation_provenance: str

    def __post_init__(self) -> None:
        _text(self.allocation_provenance)
        for field in fields(self):
            name = field.name
            x = getattr(self, name)
            if name == "allocation_provenance":
                continue
            if name == "detector_settings":
                _check(isinstance(x, Mapping) and x)
                validate_manifest_structure(x)
                value = _freeze(x)
            elif name in ("force_n", "moment_nm"):
                _check(isinstance(x, (tuple, list)) and len(x) == 3)
                value = tuple(_number(v) for v in x)
            else:
                value = _number(x)
            object.__setattr__(self, name, value)
        _check(abs(self.dominance_index) <= 1 and self.gravity_mps2 != 0)
        self.check_timing(MAX_SAMPLE_TIME_DELTA_S)

    def check_timing(self, limit_s: float) -> None:
        """Compare endpoints directly so adding the allowed offset stays inclusive."""
        start, end = sorted(
            (self.interpolated_event_time_s, self.rendered_sample_time_s)
        )
        _check(start >= 0.0 and end <= start + limit_s, "INVALID_TIMING")


@dataclass(frozen=True, slots=True)
class VerifiedStillAsset:
    still_id: str
    kind: Literal["keypoint", "transition"]
    label: str
    caption: str
    rel_path: str
    sha256: str
    width_px: int
    height_px: int
    metadata: StillMetadata

    def __post_init__(self) -> None:
        for x in (self.still_id, self.sha256):
            _check(SHA256_RE.fullmatch(_text(x)))
        _check(_text(self.kind) in ("keypoint", "transition"))
        _text(self.label)
        _text(self.caption)
        _check(isinstance(self.metadata, StillMetadata))
        for n, target in ((self.width_px, WIDTH_4K), (self.height_px, HEIGHT_4K)):
            _check(not isinstance(n, bool), "BOOL_NOT_ALLOWED")
            _check(isinstance(n, int) and n == target, "INVALID_4K_DIMENSIONS")
        path = _text(self.rel_path, UNSAFE)
        _check(not re.search(r"[:\\%?#\x00-\x1f]", path), UNSAFE)
        _check(
            all(p not in ("", ".", "..") and p == p.strip() for p in path.split("/")),
            UNSAFE,
        )


def _groups(
    mid: str, k: Sequence[VerifiedStillAsset], t: Sequence[VerifiedStillAsset]
) -> None:
    _check(
        SHA256_RE.fullmatch(_text(mid, "INVALID_MANIFEST_ID")), "INVALID_MANIFEST_ID"
    )
    _check(k, "MISSING_KEYPOINT")
    _check(len(k) + len(t) <= MAX_STILLS, "MAX_STILLS_EXCEEDED")
    for group, kind in ((k, "keypoint"), (t, "transition")):
        _check(all(isinstance(s, VerifiedStillAsset) and s.kind == kind for s in group))
    _check(len({s.still_id for s in (*k, *t)}) == len(k) + len(t), "DUPLICATE_STILL")


@dataclass(frozen=True, slots=True)
class Preset10ReportSection:
    manifest_id: str
    preset_id: str
    keypoint_stills: tuple[VerifiedStillAsset, ...]
    transition_stills: tuple[VerifiedStillAsset, ...]
    html_fragment: str

    def __post_init__(self) -> None:
        _check(self.preset_id == PRESET_ID, "INVALID_PRESET")
        _groups(self.manifest_id, self.keypoint_stills, self.transition_stills)


def render_preset10_stills_html(
    manifest_id: str,
    keypoint_stills: Sequence[VerifiedStillAsset],
    transition_stills: Sequence[VerifiedStillAsset],
) -> str:
    """Render escaped, package-relative HTML figures for verified Preset 10 stills."""
    _groups(manifest_id, keypoint_stills, transition_stills)

    def text(value: str) -> str:
        return escape(value, quote=True).replace("//", "&#47;&#47;")

    return "".join(
        f'<figure data-manifest-id="{manifest_id}" data-still-id="{s.still_id}" '
        f'data-still-kind="{s.kind}"><img src="{text(s.rel_path)}" '
        f'alt="{text(s.label)}"><figcaption>{text(s.caption)} '
        f"({text(s.metadata.allocation_provenance)})</figcaption></figure>"
        for s in (*keypoint_stills, *transition_stills)
    )


def _scanline_bytes(header: bytes, width: int, height: int) -> Iterator[int]:
    """Yield each inflated row length, including its filter and packed padding."""
    code = "INVALID_PNG_IMAGE"
    w, h, depth, color, compression, filtering, interlace = struct.unpack(
        ">IIBBBBB", header
    )
    _check((w, h) == (width, height), "INVALID_4K_DIMENSIONS")
    _check(compression == filtering == 0 and interlace in (0, 1), code)
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
    _check(color in channels and depth in (1, 2, 4, 8, 16), code)
    _check((color in (0, 3) or depth >= 8) and (color != 3 or depth <= 8), code)
    bits = depth * channels[color]
    # Each Adam7 pass starts at (x, y) and strides independently in each axis.
    passes = (
        (
            (0, 0, 8, 8),
            (4, 0, 8, 8),
            (0, 4, 4, 8),
            (2, 0, 4, 4),
            (0, 2, 2, 4),
            (1, 0, 2, 2),
            (0, 1, 1, 2),
        )
        if interlace
        else ((0, 0, 1, 1),)
    )
    return (
        1 + (len(range(x, width, dx)) * bits + 7) // 8
        for x, y, dx, dy in passes
        for _ in range(y, height, dy)
    )


def _image_data(stream: BinaryIO, depth: int, color: int) -> Iterator[bytes]:
    """Yield consecutive image data and check critical chunks and CRCs through IEND."""
    code = "INVALID_PNG_IMAGE"
    palette = started = ended = False
    while True:
        chunk = stream.read(8)
        _check(len(chunk) == 8, code)
        remaining, kind = struct.unpack(">I4s", chunk)
        _check(remaining < 2**31 and kind.isalpha() and kind[2:3].isupper(), code)
        if kind == b"IDAT":
            _check(not ended and (color != 3 or palette), code)
            started = True
        elif kind == b"PLTE":
            _check(not started and not palette and color not in (0, 4), code)
            entries, remainder = divmod(remaining, 3)
            _check(not remainder and 1 <= entries <= min(256, 2**depth), code)
            palette = True
        elif kind == b"IEND":
            _check(started and remaining == 0, code)
        else:
            _check(kind[:1].islower(), code)
            ended = started
        crc = zlib.crc32(kind)
        while remaining:
            block = stream.read(min(remaining, 65536))
            _check(block, code)
            crc = zlib.crc32(block, crc)
            remaining -= len(block)
            if kind == b"IDAT":
                yield block
        _check(stream.read(4) == struct.pack(">I", crc), code)
        if kind == b"IEND":
            _check(not stream.read(1), code)
            return


def _check_png(stream: BinaryIO, width: int, height: int) -> None:
    """Verify the zlib stream and each row filter across arbitrary block boundaries."""
    code = "INVALID_PNG_IMAGE"
    _check(stream.read(8) == PNG_SIGNATURE, code)
    _check(stream.read(8) == PNG_IHDR_HEADER, code)
    header = stream.read(13)
    _check(len(header) == 13, code)
    _check(stream.read(4) == struct.pack(">I", zlib.crc32(b"IHDR" + header)), code)
    rows = _scanline_bytes(header, width, height)
    pixels = zlib.decompressobj()
    until_filter = 0
    for block in _image_data(stream, header[8], header[9]):
        while block:
            try:
                decoded = pixels.decompress(block, 65536)
            except zlib.error:
                _fail(code)
            _check(not pixels.unused_data, code)
            while until_filter < len(decoded):
                row_size = next(rows, 0)
                _check(row_size and decoded[until_filter] <= 4, code)
                until_filter += row_size
            until_filter -= len(decoded)
            block = pixels.unconsumed_tail
    _check(pixels.eof and until_filter == 0 and next(rows, None) is None, code)


def _asset(root: Path, row: Any, limit_s: float) -> VerifiedStillAsset:
    _check(isinstance(row, dict))
    meta = row.get("metadata")
    keys = {f.name for f in fields(StillMetadata)}
    _check(isinstance(meta, dict) and keys <= meta.keys(), "MISSING_METADATA")
    asset = VerifiedStillAsset(**{**row, "metadata": StillMetadata(**meta)})
    asset.metadata.check_timing(limit_s)
    path = (root / asset.rel_path).resolve()
    _check(path.is_relative_to(root), UNSAFE)
    _check(path.is_file(), "MISSING_ASSET_FILE")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        _check(hmac.compare_digest(asset.sha256, digest), "ASSET_DIGEST_MISMATCH")
        stream.seek(0)
        _check_png(stream, asset.width_px, asset.height_px)
    return asset


def load_preset10_report_section(
    manifest_path: Path, package_root: Path, *, expected_manifest_id: str
) -> Preset10ReportSection:
    """Load, hash-verify, and render a Preset 10 stills section from a package manifest."""
    code = "INVALID_MANIFEST_ID"
    mid = _text(expected_manifest_id, code)
    _check(SHA256_RE.fullmatch(mid), code)
    try:
        root = package_root.resolve()
        path = manifest_path.resolve()
        _check(path.is_relative_to(root), UNSAFE)
        _check(path.stat().st_size <= MAX_MANIFEST_BYTES, "MANIFEST_TOO_LARGE")
        with path.open("rb") as stream:
            raw = stream.read(MAX_MANIFEST_BYTES + 1)
        _check(len(raw) <= MAX_MANIFEST_BYTES, "MANIFEST_TOO_LARGE")
        doc = json.loads(raw.decode(), parse_constant=lambda x: _fail(INVALID))
        validate_manifest_structure(doc, allow_config_flags=True)
        _check(
            isinstance(doc, dict) and doc.get("schema_version") == SCHEMA_VERSION,
            "INVALID_SCHEMA",
        )
        _check(doc.get("preset_id") == PRESET_ID, "INVALID_PRESET")
        _check(doc.pop("manifest_id", mid) == mid, "MANIFEST_ID_MISMATCH")
        data = json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False)
        digest = hashlib.sha256(data.encode()).hexdigest()
        _check(hmac.compare_digest(mid, digest), "MANIFEST_ID_MISMATCH")
        k, t = doc.get("keypoint_stills"), doc.get("transition_stills")
        _check(isinstance(k, list) and isinstance(t, list))
        _check(len(k) + len(t) <= MAX_STILLS, "MAX_STILLS_EXCEEDED")
        # Keep the legacy 50 ms ceiling (three frames at the writer's default
        # 60 fps). Faster renders must stay within the same three-frame window.
        fps = doc.get("fps", 60)
        _check(isinstance(fps, int) and fps > 0, "INVALID_FPS")
        limit_s = min(MAX_SAMPLE_TIME_DELTA_S, 3 / fps)
        kp = tuple(_asset(root, r, limit_s) for r in k)
        tr = tuple(_asset(root, r, limit_s) for r in t)
        html = render_preset10_stills_html(mid, kp, tr)
        return Preset10ReportSection(mid, PRESET_ID, kp, tr, html)
    except Preset10ReportAdapterError:
        raise
    except RecursionError:
        _fail("MANIFEST_DEPTH_OR_CYCLE")
    except (OSError, ValueError, TypeError, RuntimeError):
        _fail(INVALID)
