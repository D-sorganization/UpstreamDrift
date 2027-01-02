"""R10 staging-only datastore ingest manifest & realism__ declared-receipt parity gate (#12692).

This gate validates caller-declared receipts (digests, sizes, tile statistics,
and pose spreads) for staged artifacts; it does not open PNG/NPZ artifacts or
recompute pixels or poses. Producers upstream must compute the declared
numbers from the real artifacts. The one artifact read here is the held driver
head: the caller's pin must equal the digest of the committed file.
"""

from __future__ import annotations

import hashlib
import hmac
import importlib.util
import json
import math
import os
import re
import sys
import tempfile
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, fields
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final

import numpy as np

from src.shared.python.contracts import ContractViolationError

REQUIRED_CLUBS: Final = frozenset({"canonical_driver", "canonical_7iron"})
REQUIRED_ENGINES: Final = frozenset(
    {"mujoco", "pinocchio", "drake", "opensim", "myosuite"}
)
CANONICAL_KEYFRAMES: Final = ("address", "top", "downswing", "impact", "finish")
HELD_DRIVER_HEAD_RELPATH: Final[str] = "assets/club_heads/driver-head-460cc.xml"
_REPO_ROOT: Final = Path(__file__).resolve().parents[4]
MAX_POSE_SPREAD_RAD: Final[float] = 2.5e-3
EMPTY_SHA256: Final[str] = (
    "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
)
SCHEMA_VERSION: Final[str] = "r10-staging-ingest-manifest/1"

_STAGING_RE: Final = re.compile(r"\Astaging/r10/[a-z0-9._-]+(?:/[a-z0-9._-]+)*\Z")
_CLEAN_RE: Final = re.compile(r"\A[a-z0-9._-]+(?:/[a-z0-9._-]+)*\Z")
_SHA_RE: Final = re.compile(r"\A[0-9a-f]{64}\Z")
_RAW_EXTS: Final = (".c3d", ".mat", ".mp4", ".mov", ".avi")
_PRIV_PRE: Final = (
    "/users/",
    "/home/",
    "/tmp/",  # nosec B108 -- denylist literal; never opened as a temp dir
    "file://",
    "\\\\",
    "//",
)
_MIN_UTC: Final = datetime(2000, 1, 1, tzinfo=UTC)


class R10StagingContractError(ContractViolationError, ValueError):
    """Base contract violation for R10 staging ingest."""

    def __init__(self, message: str, value: Any = None) -> None:
        super().__init__("r10-staging", message, value)


class R10StagingPathError(R10StagingContractError): ...


class R10StagingBundleError(R10StagingContractError): ...


class R10ContactSheetParityError(R10StagingContractError): ...


class R10HeldAssetViolationError(R10StagingContractError): ...


class R10ProvenanceDelegationError(R10StagingContractError): ...


@dataclass(frozen=True, slots=True)
class ContactSheetPanelSpecV1:
    """Per-engine realism__ contact-sheet receipt and parity metrics."""

    engine_id: str
    contact_sheet_relpath: str
    sheet_sha256: str
    sheet_size_bytes: int
    keyframe_labels: tuple[str, ...]
    keyframe_indices: tuple[int, ...]
    tile_pixel_stds: np.ndarray
    adjacent_tile_l1_deltas: np.ndarray
    cross_engine_pose_spread_rad: float


@dataclass(frozen=True, slots=True)
class StagingClubBundleV1:
    """Staged canonical club bundle and provenance payload."""

    club_id: str
    frame_id: str
    units: str
    npz_relpath: str
    npz_sha256: str
    npz_size_bytes: int
    provenance_relpath: str
    provenance_sha256: str
    provenance_size_bytes: int
    clubhead_asset_relpath: str
    clubhead_access_mode: str
    clubhead_asset_sha256: str
    provenance_payload: Mapping[str, object]
    contact_sheet_panels: tuple[ContactSheetPanelSpecV1, ...]


@dataclass(frozen=True, slots=True)
class R10StagingIngestManifestV1:
    """Sealed R10 staging-only ingest manifest."""

    schema_version: str
    write_mode: str
    live_datastore_write_permitted: bool
    coordinate_frame: str
    units: str
    pinned_driver_head_sha256: str
    generated_at_utc: str
    clubs: Mapping[str, Mapping[str, object]]
    manifest_sha256: str


def _pos_int(v: Any, name: str) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
        raise R10StagingBundleError(f"{name} <= 0", v)
    return v


def _f64_scalar(v: Any, name: str) -> float:
    if isinstance(v, (bool, np.bool_)) or not isinstance(
        v, (int, float, np.integer, np.floating)
    ):
        raise R10StagingContractError(f"{name} not real", v)
    try:
        out = float(v)
    except OverflowError as exc:
        raise R10StagingContractError(f"{name} out of float range") from exc
    if not math.isfinite(out):
        raise R10StagingContractError(f"{name} not finite", v)
    if isinstance(v, (int, np.integer)) and int(out) != int(v):
        raise R10StagingContractError(f"{name} not exactly representable in float64", v)
    return 0.0 if out == 0.0 else out


def _has_bool(obj: object) -> bool:
    if isinstance(obj, (bool, np.bool_)):
        return True
    if isinstance(obj, (list, tuple)):
        return any(_has_bool(v) for v in obj)
    if isinstance(obj, np.ndarray) and obj.dtype == object:
        return any(_has_bool(v) for v in obj.flat)
    return False


def _f64_vec(arr: Any, name: str, n: int) -> np.ndarray:
    if isinstance(arr, (bool, np.bool_, str, bytes)):
        raise R10StagingContractError(f"{name} not 1D numeric")
    try:
        has_bool = _has_bool(arr)
    except RecursionError as exc:
        raise R10StagingContractError(f"{name} not 1D numeric") from exc
    if has_bool:
        raise R10StagingContractError(f"{name} must not contain bool")
    try:
        raw = np.asarray(arr)
    except (ValueError, TypeError, OverflowError, RecursionError) as exc:
        raise R10StagingContractError(f"{name} not 1D numeric") from exc
    ok = np.issubdtype(raw.dtype, np.integer) or np.issubdtype(raw.dtype, np.floating)
    if (
        np.issubdtype(raw.dtype, np.bool_)
        or not ok
        or raw.shape != (n,)
        or not bool(np.all(np.isfinite(raw)))
    ):
        raise R10StagingContractError(f"{name} invalid array")
    # Exact round-trip: int(float(x)) == x iff x is representable in float64.
    if np.issubdtype(raw.dtype, np.integer) and any(
        int(float(x)) != int(x) for x in raw.flat
    ):
        raise R10StagingContractError(f"{name} not exactly representable in float64")
    out = np.array(raw, dtype=np.float64, copy=True)
    if not bool(np.all(np.isfinite(out))):
        raise R10StagingContractError(f"{name} invalid array")
    out[out == 0.0] = 0.0
    out.setflags(write=False)
    return out


def _hex64(v: Any, name: str) -> str:
    if not isinstance(v, str) or not _SHA_RE.match(v) or v == EMPTY_SHA256:
        raise R10StagingBundleError(f"{name} bad sha256", v)
    return v


def _staging_path(p: Any, name: str) -> str:
    if not isinstance(p, str) or not p:
        raise R10StagingPathError(f"{name} empty", p)
    low = p.lower()
    if (
        "\\" in p
        or "." in p.split("/")
        or ".." in p.split("/")
        or (len(p) >= 2 and p[1] == ":")
        or low.startswith(_PRIV_PRE)
        or low.endswith(_RAW_EXTS)
        or not _STAGING_RE.match(p)
    ):
        raise R10StagingPathError(f"{name} forbidden", p)
    return p


def _asset_relpath(p: Any, name: str) -> str:
    """Validate a repo-relative clubhead asset path, rejecting any traversal."""
    if not isinstance(p, str) or not _CLEAN_RE.match(p):
        raise R10StagingPathError(f"{name} forbidden", p)
    if any(seg in (".", "..") for seg in p.split("/")):
        raise R10StagingPathError(f"{name} traversal", p)
    return p


def _default_provenance_validator(payload: Mapping[str, object]) -> None:
    script = _REPO_ROOT / "scripts" / "check_swing_provenance.py"
    spec = importlib.util.spec_from_file_location("check_swing_provenance", script)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {script}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    res = mod.assess_provenance(payload)
    if res.missing or res.unrecoverable:
        raise ValueError(f"provenance failed: {res.missing}, {res.status}")


_CLUB_RECORD_KEYS: Final = frozenset(
    {
        "frame_id",
        "units",
        "npz_relpath",
        "npz_sha256",
        "npz_size_bytes",
        "provenance_relpath",
        "provenance_sha256",
        "provenance_size_bytes",
        "clubhead_asset_relpath",
        "clubhead_access_mode",
        "clubhead_asset_sha256",
        "provenance_verified",
        "max_pose_spread_rad",
        "contact_sheet_panels",
    }
)
_PANEL_RECORD_KEYS: Final = frozenset(
    {
        "engine_id",
        "contact_sheet_relpath",
        "sheet_sha256",
        "sheet_size_bytes",
        "cross_engine_pose_spread_rad",
        "keyframe_labels",
        "keyframe_indices",
        "tile_pixel_stds",
        "adjacent_tile_l1_deltas",
    }
)


def _shallow_record(obj: Any, *exclude: str) -> dict[str, Any]:
    """Field mapping of a dataclass without ``asdict``'s recursive deep copy."""
    return {f.name: getattr(obj, f.name) for f in fields(obj) if f.name not in exclude}


def _committed_driver_head_sha256() -> str:
    """SHA-256 of the committed held driver head (LF line endings)."""
    try:
        data = (_REPO_ROOT / HELD_DRIVER_HEAD_RELPATH).read_bytes()
    except OSError as exc:
        raise R10HeldAssetViolationError("HELD_DRIVER_HEAD unreadable") from exc
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def _check_tile_evidence(
    labels: object,
    indices: object,
    stds: object,
    deltas: object,
    shared_indices: tuple[int, ...] | None,
) -> dict[str, Any]:
    """Validate one panel's keyframe and tile receipts; return sealed values."""
    if not isinstance(labels, (list, tuple)) or tuple(labels) != CANONICAL_KEYFRAMES:
        raise R10ContactSheetParityError("keyframe_labels mismatch")
    if not isinstance(indices, (list, tuple)):
        raise R10ContactSheetParityError("keyframe_indices must be a tuple")
    ix = tuple(indices)
    bad_ix = any(isinstance(i, bool) or not isinstance(i, int) for i in ix)
    if len(ix) != 5 or bad_ix or ix[0] < 0 or list(ix) != sorted(set(ix)):
        raise R10ContactSheetParityError("keyframe_indices invalid")
    if shared_indices is not None and ix != shared_indices:
        raise R10ContactSheetParityError("keyframe_indices differ across engines")
    std_vec = _f64_vec(stds, "tile_pixel_stds", 5)
    delta_vec = _f64_vec(deltas, "adjacent_tile_l1_deltas", 4)
    if float(np.min(std_vec)) < 1.0 or float(np.min(delta_vec)) < 1.0:
        raise R10ContactSheetParityError("tiles lack variance/delta >= 1.0")
    return {
        "keyframe_labels": CANONICAL_KEYFRAMES,
        "keyframe_indices": ix,
        "tile_pixel_stds": std_vec.tolist(),
        "adjacent_tile_l1_deltas": delta_vec.tolist(),
    }


def _check_panel_common(
    engine_id: object,
    contact_sheet_relpath: object,
    sheet_sha256: object,
    sheet_size_bytes: object,
    cross_engine_pose_spread_rad: object,
) -> tuple[str, float]:
    if not isinstance(engine_id, str):
        raise R10ContactSheetParityError("engine_id must be str", engine_id)
    rp = _staging_path(contact_sheet_relpath, "contact_sheet_relpath")
    base = rp.rsplit("/", 1)[-1]
    if not base.startswith("realism__") or not base.endswith(".png"):
        raise R10ContactSheetParityError("must be realism__*.png", rp)
    _hex64(sheet_sha256, "sheet_sha256")
    _pos_int(sheet_size_bytes, "sheet_size_bytes")
    sp = _f64_scalar(cross_engine_pose_spread_rad, "cross_engine_pose_spread_rad")
    if not 0.0 <= sp <= MAX_POSE_SPREAD_RAD:
        raise R10ContactSheetParityError(f"cross_engine_pose_spread_rad {sp}")
    return engine_id, sp


def _validate_panels(
    panels: tuple[ContactSheetPanelSpecV1, ...],
) -> tuple[float, list[dict[str, object]]]:
    seen, max_spread, out = [], 0.0, []
    seen_sheets: list[str] = []
    seen_sheet_shas: list[str] = []
    shared_ix: tuple[int, ...] | None = None
    if not isinstance(panels, tuple):
        raise R10ContactSheetParityError("contact_sheet_panels must be a tuple")
    for p in panels:
        if not isinstance(p, ContactSheetPanelSpecV1):
            raise R10ContactSheetParityError("panel must be ContactSheetPanelSpecV1")
        engine_id, sp = _check_panel_common(
            p.engine_id,
            p.contact_sheet_relpath,
            p.sheet_sha256,
            p.sheet_size_bytes,
            p.cross_engine_pose_spread_rad,
        )
        seen.append(engine_id)
        if p.contact_sheet_relpath in seen_sheets:
            raise R10ContactSheetParityError("duplicate contact sheet relpath")
        seen_sheets.append(p.contact_sheet_relpath)
        sheet_sha = _hex64(p.sheet_sha256, "sheet_sha256")
        if sheet_sha in seen_sheet_shas:
            raise R10ContactSheetParityError("duplicate contact sheet sha256")
        seen_sheet_shas.append(sheet_sha)
        if not isinstance(p.keyframe_labels, tuple) or not isinstance(
            p.keyframe_indices, tuple
        ):
            raise R10ContactSheetParityError("keyframe fields must be tuples")
        evidence = _check_tile_evidence(
            p.keyframe_labels,
            p.keyframe_indices,
            p.tile_pixel_stds,
            p.adjacent_tile_l1_deltas,
            shared_ix,
        )
        shared_ix = evidence["keyframe_indices"]
        max_spread = max(max_spread, sp)
        rec_p = _shallow_record(p)
        rec_p["cross_engine_pose_spread_rad"] = sp
        rec_p.update(evidence)
        out.append(rec_p)
    if len(seen) != len(REQUIRED_ENGINES) or set(seen) != REQUIRED_ENGINES:
        raise R10ContactSheetParityError(
            f"missing/extra engines: {sorted(REQUIRED_ENGINES - set(seen))}"
        )
    out.sort(key=lambda item: str(item["engine_id"]))
    return max_spread, out


def _check_club_common(
    club_id: str, rec: Mapping[str, object], pinned_sha: str
) -> None:
    if rec["frame_id"] != "z_up_rh" or rec["units"] != "SI":
        raise R10StagingBundleError("requires z_up_rh and SI")
    npz_p = _staging_path(rec["npz_relpath"], "npz_relpath")
    prov_p = _staging_path(rec["provenance_relpath"], "provenance_relpath")
    if not npz_p.endswith(".npz") or not prov_p.endswith(".provenance.json"):
        raise R10StagingBundleError("bad bundle extension")
    _hex64(rec["npz_sha256"], "npz_sha256")
    _hex64(rec["provenance_sha256"], "provenance_sha256")
    _pos_int(rec["npz_size_bytes"], "npz_size_bytes")
    _pos_int(rec["provenance_size_bytes"], "provenance_size_bytes")
    asset_sha = _hex64(rec["clubhead_asset_sha256"], "clubhead_asset_sha256")
    if rec["clubhead_access_mode"] != "readonly":
        raise R10HeldAssetViolationError("HELD_DRIVER_HEAD requires readonly")
    if club_id == "canonical_driver":
        if (
            rec["clubhead_asset_relpath"] != HELD_DRIVER_HEAD_RELPATH
            or not hmac.compare_digest(asset_sha, pinned_sha)
            or not hmac.compare_digest(pinned_sha, _committed_driver_head_sha256())
        ):
            raise R10HeldAssetViolationError("HELD_DRIVER_HEAD mismatch")
    else:
        _asset_relpath(rec["clubhead_asset_relpath"], "clubhead_asset_relpath")


def _validate_bundle(
    b: StagingClubBundleV1,
    pinned_sha: str,
    val: Callable[[Mapping[str, object]], object],
) -> dict[str, object]:
    rec = _shallow_record(b, "club_id", "provenance_payload", "contact_sheet_panels")
    _check_club_common(b.club_id, rec, pinned_sha)
    if (
        isinstance(b.provenance_payload, Mapping)
        and "club_id" in b.provenance_payload
        and b.provenance_payload["club_id"] != b.club_id
    ):
        raise R10ProvenanceDelegationError(
            "provenance payload club_id does not match bundle club_id",
            b.provenance_payload.get("club_id"),
        )
    try:
        verdict = val(b.provenance_payload)
    except Exception as exc:
        raise R10ProvenanceDelegationError(f"provenance failed: {exc}") from exc
    if verdict is not None:
        raise R10ProvenanceDelegationError(
            "provenance validator must raise on failure and return None", verdict
        )
    max_spread, panels_out = _validate_panels(b.contact_sheet_panels)
    rec.update(
        provenance_verified=True,
        max_pose_spread_rad=max_spread,
        contact_sheet_panels=panels_out,
    )
    return rec


def _validate_club_record(club_id: str, rec: object, pinned_sha: str) -> None:
    if not isinstance(rec, Mapping):
        raise R10StagingBundleError("club record must be Mapping")
    if set(rec.keys()) != _CLUB_RECORD_KEYS:
        raise R10StagingBundleError("club record keys mismatch")
    _check_club_common(club_id, rec, pinned_sha)
    if rec["provenance_verified"] is not True:
        raise R10ProvenanceDelegationError("provenance_verified must be True")
    max_spread = _f64_scalar(rec["max_pose_spread_rad"], "max_pose_spread_rad")
    if not 0.0 <= max_spread <= MAX_POSE_SPREAD_RAD:
        raise R10ContactSheetParityError(f"max_pose_spread_rad {max_spread}")
    panels = rec["contact_sheet_panels"]
    if not isinstance(panels, (list, tuple)):
        raise R10ContactSheetParityError("contact_sheet_panels must be a sequence")
    seen: list[str] = []
    seen_sheets: list[str] = []
    seen_sheet_shas: list[str] = []
    panel_max_spread = 0.0
    shared_ix: tuple[int, ...] | None = None
    for p in panels:
        if not isinstance(p, Mapping) or set(p.keys()) != _PANEL_RECORD_KEYS:
            raise R10ContactSheetParityError("panel record keys mismatch")
        engine_id, sp = _check_panel_common(
            p["engine_id"],
            p["contact_sheet_relpath"],
            p["sheet_sha256"],
            p["sheet_size_bytes"],
            p["cross_engine_pose_spread_rad"],
        )
        seen.append(engine_id)
        if p["contact_sheet_relpath"] in seen_sheets:
            raise R10ContactSheetParityError("duplicate contact sheet relpath")
        seen_sheets.append(str(p["contact_sheet_relpath"]))
        sheet_sha = _hex64(p["sheet_sha256"], "sheet_sha256")
        if sheet_sha in seen_sheet_shas:
            raise R10ContactSheetParityError("duplicate contact sheet sha256")
        seen_sheet_shas.append(sheet_sha)
        shared_ix = _check_tile_evidence(
            p["keyframe_labels"],
            p["keyframe_indices"],
            p["tile_pixel_stds"],
            p["adjacent_tile_l1_deltas"],
            shared_ix,
        )["keyframe_indices"]
        panel_max_spread = max(panel_max_spread, sp)
    if len(seen) != len(REQUIRED_ENGINES) or set(seen) != REQUIRED_ENGINES:
        raise R10ContactSheetParityError(
            f"missing/extra engines: {sorted(REQUIRED_ENGINES - set(seen))}"
        )
    if max_spread != panel_max_spread:
        raise R10ContactSheetParityError(
            f"max_pose_spread_rad {max_spread} != panel max {panel_max_spread}"
        )


def _valid_generated_at_utc(v: object) -> bool:
    """True iff ``v`` is a ``Z``-suffixed UTC ISO-8601 stamp at/after _MIN_UTC."""
    if not isinstance(v, str) or not v.endswith("Z") or any(c.isspace() for c in v):
        return False
    try:
        stamped = datetime.fromisoformat(v[:-1] + "+00:00")
    except ValueError:
        return False
    return (
        stamped.tzinfo is not None
        and stamped.utcoffset() == timedelta(0)
        and stamped >= _MIN_UTC
    )


def _seal_bytes(body: Mapping[str, object]) -> bytes:
    return json.dumps(
        body, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def build_r10_staging_manifest(
    bundles: Iterable[StagingClubBundleV1],
    *,
    pinned_driver_head_sha256: str,
    generated_at_utc: str,
    write_mode: str = "staging_only",
    live_datastore_write_permitted: bool = False,
    provenance_validator: Callable[[Mapping[str, object]], object] | None = None,
) -> R10StagingIngestManifestV1:
    """Validate paired canonical club bundles and seal an R10 staging-only manifest."""
    if write_mode != "staging_only" or live_datastore_write_permitted is not False:
        raise R10StagingPathError("R10 gate is staging_only")
    pinned_sha = _hex64(pinned_driver_head_sha256, "pinned_driver_head_sha256")
    if not _valid_generated_at_utc(generated_at_utc):
        raise R10StagingBundleError("invalid generated_at_utc", generated_at_utc)
    val = provenance_validator or _default_provenance_validator
    try:
        blist = list(bundles)
    except TypeError as exc:
        raise R10StagingBundleError(
            "bundles must be an iterable of StagingClubBundleV1"
        ) from exc
    if not all(isinstance(b, StagingClubBundleV1) for b in blist):
        raise R10StagingBundleError("bundles must be StagingClubBundleV1 items")
    cids = [b.club_id for b in blist]
    if not all(isinstance(c, str) for c in cids):
        raise R10StagingBundleError("club_id must be a str")
    if len(cids) != len(REQUIRED_CLUBS) or set(cids) != REQUIRED_CLUBS:
        raise R10StagingBundleError(f"clubs must match {sorted(REQUIRED_CLUBS)}", cids)
    clubs_out = {
        b.club_id: _validate_bundle(b, pinned_sha, val)
        for b in sorted(blist, key=lambda x: x.club_id)
    }
    body: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "write_mode": "staging_only",
        "live_datastore_write_permitted": False,
        "coordinate_frame": "z_up_rh",
        "units": "SI",
        "pinned_driver_head_sha256": pinned_sha,
        "generated_at_utc": generated_at_utc,
        "clubs": clubs_out,
    }
    return R10StagingIngestManifestV1(
        **body, manifest_sha256=hashlib.sha256(_seal_bytes(body)).hexdigest()
    )


def _manifest_invariants_hold(
    manifest: R10StagingIngestManifestV1,
    expected_driver_head_sha256: object = None,
) -> bool:
    """Re-check the staging-only invariants a forged, resealed body can flip."""
    if manifest.schema_version != SCHEMA_VERSION:
        return False
    if manifest.write_mode != "staging_only":
        return False
    if manifest.live_datastore_write_permitted is not False:
        return False
    if manifest.coordinate_frame != "z_up_rh" or manifest.units != "SI":
        return False
    if not _valid_generated_at_utc(manifest.generated_at_utc):
        return False
    pinned = manifest.pinned_driver_head_sha256
    if not isinstance(pinned, str) or not _SHA_RE.match(pinned):
        return False
    if pinned == EMPTY_SHA256:
        return False
    if expected_driver_head_sha256 is not None:
        if (
            not isinstance(expected_driver_head_sha256, str)
            or not _SHA_RE.match(expected_driver_head_sha256)
            or expected_driver_head_sha256 == EMPTY_SHA256
            or not hmac.compare_digest(expected_driver_head_sha256, pinned)
        ):
            return False
    clubs = manifest.clubs
    if not isinstance(clubs, Mapping):
        return False
    try:
        if set(clubs) != set(REQUIRED_CLUBS):
            return False
        for club_id, rec in clubs.items():
            _validate_club_record(club_id, rec, pinned)
    except (TypeError, R10StagingContractError):
        return False
    return True


def verify_r10_staging_manifest_digest(
    manifest: R10StagingIngestManifestV1,
    *,
    expected_driver_head_sha256: str | None = None,
) -> bool:
    """Verify the manifest SHA-256 seal and the staging-only invariants.

    The seal is an unkeyed digest, so a payload can be resealed after editing;
    the invariants are therefore re-checked here rather than trusted from the
    sealed body. Returns ``False`` for a malformed seal, an unserialisable
    payload, or any invariant the body no longer satisfies; raises
    ``R10StagingContractError`` only when ``manifest`` is not a manifest.

    The sealed driver-head pin must equal the committed head's digest.
    ``expected_driver_head_sha256`` additionally requires the pin to equal a
    caller-held digest.
    """
    if not isinstance(manifest, R10StagingIngestManifestV1):
        raise R10StagingContractError("manifest must be R10StagingIngestManifestV1")
    seal = manifest.manifest_sha256
    if not isinstance(seal, str) or not _SHA_RE.match(seal):
        return False
    try:
        body = asdict(manifest)
        body.pop("manifest_sha256", None)
        digest = hashlib.sha256(_seal_bytes(body)).hexdigest()
    except (TypeError, ValueError, OverflowError, RecursionError):
        return False
    if not hmac.compare_digest(digest, seal):
        return False
    return _manifest_invariants_hold(manifest, expected_driver_head_sha256)


def _is_r10_manifest(path: Path) -> bool:
    """True iff ``path`` is a readable earlier R10 staging manifest."""
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_bytes())
    except (OSError, ValueError, RecursionError):
        return False
    return isinstance(data, dict) and data.get("schema_version") == SCHEMA_VERSION


def write_r10_staging_manifest(
    manifest: R10StagingIngestManifestV1,
    output_path: Path,
    *,
    staging_root: Path,
    expected_driver_head_sha256: str | None = None,
) -> Path:
    """Atomically write a verified R10 staging manifest under ``staging_root``.

    ``output_path`` must resolve inside ``staging_root`` and inside the
    ``staging/r10`` namespace (either the root itself ends ``staging/r10``, or
    it ends ``staging`` and the path relative to it starts with ``r10``). Only
    an earlier R10 manifest may be overwritten. Any other destination raises
    ``R10StagingPathError`` before any directory is created.
    ``expected_driver_head_sha256`` is forwarded to the verifier.
    """
    if not verify_r10_staging_manifest_digest(
        manifest, expected_driver_head_sha256=expected_driver_head_sha256
    ):
        raise R10StagingContractError("invalid manifest digest")
    if not isinstance(output_path, Path):
        raise R10StagingPathError("output_path must be pathlib.Path", output_path)
    if not isinstance(staging_root, Path):
        raise R10StagingPathError("staging_root must be pathlib.Path", staging_root)
    if output_path.suffix != ".json":
        raise R10StagingPathError("output_path must be a .json manifest", output_path)
    if staging_root.is_symlink() or output_path.is_symlink():
        raise R10StagingPathError("symlink staging destination forbidden", output_path)
    try:
        root = staging_root.resolve()
        dest = output_path.resolve()
    except OSError as exc:
        raise R10StagingPathError(
            "unresolvable staging destination", output_path
        ) from exc
    if root == Path(root.anchor) or dest == root or root not in dest.parents:
        raise R10StagingPathError("output_path outside staging_root", output_path)
    rel_parts = dest.relative_to(root).parts
    root_is_r10 = len(root.parts) >= 2 and root.parts[-2:] == ("staging", "r10")
    under_r10 = root.name == "staging" and rel_parts[0] == "r10"
    if not (root_is_r10 or under_r10):
        raise R10StagingPathError(
            "output_path outside staging/r10 namespace", output_path
        )
    if dest.is_dir():
        raise R10StagingPathError("output_path is a directory", output_path)
    if dest.exists() and not _is_r10_manifest(dest):
        raise R10StagingPathError(
            "refusing to overwrite a non-manifest file", output_path
        )
    payload = (
        json.dumps(asdict(manifest), indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=dest.parent, suffix=".tmp")
    except OSError as exc:
        raise R10StagingPathError(
            "unwritable staging destination", output_path
        ) from exc
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as h:
            h.write(payload)
            h.flush()
            os.fsync(h.fileno())
        os.replace(tmp, dest)
    except OSError as exc:
        tmp.unlink(missing_ok=True)
        raise R10StagingPathError(
            "unwritable staging destination", output_path
        ) from exc
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    try:
        written_bytes = dest.read_bytes()
    except OSError as exc:
        raise R10StagingContractError(
            "written manifest could not be read back"
        ) from exc
    if written_bytes != payload:
        raise R10StagingContractError(
            "written manifest does not match serialized bytes"
        )
    return dest
