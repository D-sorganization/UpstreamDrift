"""Machine-readable evidence record bounded to the admitted interval.

Part of #15808 WP-4. The full-mesh evidence package pairs each MuJoCo video
with a deidentified record of what the admitted baseline actually shows:

- torque-channel extrema (value and time) for every joint;
- forward-replay errors of ``q`` and ``qd`` against the reference;
- the ``allocation-only`` / ``forward-replayed`` badge (contract item 3);
- provenance (code, model, model-lock hashes, controller, tolerances) and a
  SHA-256 digest of the record itself.

Every statistic uses only the frames the WP-0c admission block marks valid,
so no claim reaches past where admission ends. The badge is
``forward-replayed`` only when the pooled joint-position replay RMS is strictly
below the preregistered ``replay_joint_rms_rad``, the same rule the WP-1
baseline admission gate applies. Solution and parent identifiers, asset
hashes, environment, flight metrics and free-text assumptions are left out.

All checks raise explicitly, so the contract holds under ``python -O``.
Rendering the videos and CoP/CoG overlays is out of scope here.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.shared.python.optimization.admission import (
    FRAME_VALID,
    PREREGISTERED_TOLERANCES,
    TORQUE_CHANNELS,
)
from src.shared.python.optimization.solution_bundle import (
    SolutionBundle,
    validate_bundle_admission,
)

__all__ = [
    "ALLOCATION_ONLY",
    "EVIDENCE_SCHEMA",
    "FORWARD_REPLAYED",
    "AdmittedEvidenceError",
    "build_admitted_evidence",
    "evidence_to_json",
    "verify_admitted_evidence",
]

EVIDENCE_SCHEMA = "upstreamdrift.admitted_evidence.v1"
#: badge words shared with ``native_viewer_export.diagnostic_contract.ReplayBadge``
ALLOCATION_ONLY = "allocation-only"
FORWARD_REPLAYED = "forward-replayed"
REPLAY_TOLERANCE_KEY = "replay_joint_rms_rad"
#: (record key, reference array, rollout array) for each replayed quantity
_REPLAY_PAIRS = (("q", "q_ref", "q_rollout"), ("qd", "qd_ref", "qd_rollout"))
#: model-lock fields that are hashes, not names, and so are safe to publish
_MODEL_LOCK_HASHES = ("plant_hash", "controller_hash", "solver_hash")
_DIGEST_KEY = "digest_sha256"


class AdmittedEvidenceError(ValueError):
    """The bundle cannot support an admitted-interval evidence record."""


def _canonical_json(value: object) -> str:
    """Return compact, key-sorted strict JSON for ``value``."""
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise AdmittedEvidenceError(
            f"record values must be finite JSON: {exc}"
        ) from exc


def _admitted_mask(
    bundle: SolutionBundle,
) -> tuple[NDArray[np.bool_], dict[str, Any]]:
    """Validate the admission block; return its validity mask and the block."""
    if not isinstance(bundle, SolutionBundle):
        raise AdmittedEvidenceError("evidence needs a SolutionBundle")
    if bundle.admission is None:
        raise AdmittedEvidenceError(
            "bundle has no admission block; no quantitative claim is admitted"
        )
    validate_bundle_admission(bundle)
    return np.asarray(bundle.arrays[FRAME_VALID], dtype=bool), bundle.admission


def _channel_extrema(
    values: NDArray[np.float64], time: NDArray[np.float64], joints: tuple[str, ...]
) -> dict[str, dict[str, float]]:
    """Per-joint minimum, maximum (with times) and largest magnitude."""
    lo, hi = np.argmin(values, axis=0), np.argmax(values, axis=0)
    return {
        joint: {
            "min": float(values[lo[j], j]),
            "t_min": float(time[lo[j]]),
            "max": float(values[hi[j], j]),
            "t_max": float(time[hi[j]]),
            "max_abs": float(np.max(np.abs(values[:, j]))),
        }
        for j, joint in enumerate(joints)
    }


def _replay_errors(
    error: NDArray[np.float64], joints: tuple[str, ...]
) -> dict[str, Any]:
    """Pooled and per-joint RMS / max-abs of a rollout-minus-reference error."""
    return {
        "rms_pooled": float(np.sqrt(np.mean(error**2))),
        "per_joint": {
            joint: {
                "rms": float(np.sqrt(np.mean(error[:, j] ** 2))),
                "max_abs": float(np.max(np.abs(error[:, j]))),
            }
            for j, joint in enumerate(joints)
        },
    }


def _provenance(bundle: SolutionBundle, admission: dict[str, Any]) -> dict[str, Any]:
    """Deidentified provenance: code, model, model-lock hashes and controller."""
    lock = bundle.model_lock or {}
    return {
        "git_sha": bundle.git_sha,
        "model_hash": bundle.model_hash,
        "bundle_schema_version": bundle.schema_version,
        "model_lock_hashes": {
            key: lock[key] for key in _MODEL_LOCK_HASHES if key in lock
        },
        "controller": admission["controller"],
        "tolerances": dict(admission["tolerances"]),
    }


def build_admitted_evidence(bundle: SolutionBundle) -> dict[str, Any]:
    """Return the deidentified evidence record for ``bundle``'s admitted frames.

    Raises:
        AdmittedEvidenceError: ``bundle`` is not a bundle or has no admission.
        SolutionBundleError: the admission block breaks the WP-0c contract.

    Postconditions: every statistic uses only frames with ``frame_valid``;
    ``record["digest_sha256"]`` is the SHA-256 of the canonical JSON of the
    rest of the record.
    """
    mask, admission = _admitted_mask(bundle)
    arrays = bundle.arrays
    joints = tuple(bundle.joint_order)
    time = np.asarray(arrays["time"], dtype=float)
    admitted_time = time[mask]
    interval = admission["interval"]
    replay = {
        key: _replay_errors(
            np.asarray(arrays[rollout], dtype=float)[mask]
            - np.asarray(arrays[ref], dtype=float)[mask],
            joints,
        )
        for key, ref, rollout in _REPLAY_PAIRS
    }
    tolerance = float(PREREGISTERED_TOLERANCES[REPLAY_TOLERANCE_KEY])
    replay["q"]["tolerance_rad"] = tolerance
    replayed = replay["q"]["rms_pooled"] < tolerance
    record: dict[str, Any] = {
        "schema": EVIDENCE_SCHEMA,
        "badge": FORWARD_REPLAYED if replayed else ALLOCATION_ONLY,
        "joint_order": list(joints),
        "interval": {
            "t_start": float(interval["t_start"]),
            "t_end": float(interval["t_end"]),
            "n_recorded": int(time.shape[0]),
            "n_admitted": int(mask.sum()),
            "t_first_admitted": float(admitted_time[0]),
            "t_last_admitted": float(admitted_time[-1]),
        },
        "torque_extrema": {
            name: _channel_extrema(
                np.asarray(arrays[name], dtype=float)[mask], admitted_time, joints
            )
            for name in TORQUE_CHANNELS
        },
        "replay": replay,
        "provenance": _provenance(bundle, admission),
    }
    digest = hashlib.sha256(_canonical_json(record).encode("utf-8")).hexdigest()
    record[_DIGEST_KEY] = digest
    return record


def verify_admitted_evidence(
    bundle: SolutionBundle, record: dict[str, Any]
) -> dict[str, Any]:
    """Recompute ``record`` from ``bundle`` and fail closed on any drift.

    A record is accepted only when its key set, its own SHA-256 digest, and
    every value match a fresh :func:`build_admitted_evidence` result. Resealing
    a forged statistic therefore still fails, as does a record built from a
    different bundle. Comparison uses canonical JSON so ``True`` never passes
    for ``1`` and a JSON round-tripped record still verifies.

    Raises:
        AdmittedEvidenceError: non-dict, non-finite, unknown/missing keys,
            digest mismatch, or any value differing from recomputation.
        SolutionBundleError: the bundle breaks the WP-0c admission contract.
    """
    if not isinstance(record, dict):
        raise AdmittedEvidenceError("evidence record must be a dict")
    _canonical_json(record)
    expected = build_admitted_evidence(bundle)
    if set(record) != set(expected):
        raise AdmittedEvidenceError(
            f"evidence record keys must be {sorted(expected)}, "
            f"got {sorted(record, key=repr)}"
        )
    digest = record[_DIGEST_KEY]
    if not isinstance(digest, str):
        raise AdmittedEvidenceError("evidence record digest_sha256 must be a string")
    body = {k: v for k, v in record.items() if k != _DIGEST_KEY}
    recomputed_digest = hashlib.sha256(
        _canonical_json(body).encode("utf-8")
    ).hexdigest()
    if digest != recomputed_digest:
        raise AdmittedEvidenceError("evidence record digest_sha256 mismatch")
    if _canonical_json(record) != _canonical_json(expected):
        differing = sorted(
            k
            for k in expected
            if _canonical_json(record[k]) != _canonical_json(expected[k])
        )
        raise AdmittedEvidenceError(
            "evidence record does not match recomputation from bundle: "
            + ", ".join(differing)
        )
    return expected


def evidence_to_json(record: dict[str, Any]) -> str:
    """Serialise ``record`` as indented strict JSON (no ``NaN``/``Infinity``)."""
    if not isinstance(record, dict):
        raise AdmittedEvidenceError("evidence record must be a dict")
    _canonical_json(record)
    return json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n"
