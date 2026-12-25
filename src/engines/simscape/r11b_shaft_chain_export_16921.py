"""R11b Simscape R6 shaft-chain build export (#16921).

Projects the engine-neutral R6 :class:`ShaftChain` onto a sealed, deterministic
build target for the native Simscape revolute spring-damper shaft chain, so the
R2025b model is instantiated from the *same* shared spec MuJoCo already uses and
cannot introduce per-engine parameters (#12691 grooming; #17226 settled the GS3DX
shaft as ``rigid_only``, so this is the branch the issue asks for). Numbers come
from the shared chain document, never re-derived here. The artifact carries no
parity verdict: that belongs to ``r11b_linearized_chain_gate_16921``, which stays
``SKIPPED_HOST_UNAVAILABLE`` until an R2025b read-back exists.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

from src.engines.simscape.r11b_linearized_chain_gate_16921 import (
    normalise_native_body_name,
)
from src.shared.python.contracts import ContractViolationError
from src.shared.python.motion_matching.club_shaft_chain import (
    ShaftChain,
    clamped_shaft_document,
)

EXPORT_SCHEMA = "r11b_simscape_shaft_chain_build/v1"
REQUIRED_MATLAB_RELEASE = "R2025b"
EXPORT_FRAME_ID = "z_up_rh"
EXPORT_UNITS = "SI"
#: Link-count and SI windows mirrored from the landed parity gate (#17107), so an
#: export that could never feed that gate fails closed here instead.
MIN_LINKS = 2
MAX_LINKS = 32
MASS_RANGE_KG = (1.0e-4, 2.0)
SPRING_RANGE_N_M_RAD = (1.0e-6, 1.0e12)
MAX_MAGNITUDE = 1.0e150
SYMMETRY_ATOL = 1.0e-12
PARTITION_RTOL = 1.0e-9


class R11bExportContractError(ContractViolationError):
    """Base fail-closed error for the R11b Simscape chain build export."""

    def __init__(self, message: str, value: Any = None) -> None:
        super().__init__("r11b-export", message, value)


class R11bExportHygieneError(R11bExportContractError):
    """bool/NaN/±Inf/oversized/wrong-typed numeric payload rejected."""


class R11bExportSchemaError(R11bExportContractError):
    """Release, frame, units, schema or link-count lock violated."""


class R11bExportPerEngineParameterError(R11bExportContractError):
    """An exported value does not follow from the shared chain spec."""


def _real(value: Any, field: str) -> float:
    """Return ``value`` as a finite plain real, normalising -0.0 to 0.0."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise R11bExportHygieneError(f"{field} is not a plain real number", value)
    out = float(value) + 0.0
    if not math.isfinite(out) or abs(out) > MAX_MAGNITUDE:
        raise R11bExportHygieneError(f"{field} needs magnitude < 1e150", value)
    return out


def _vector(value: Any, field: str, width: int) -> list[float]:
    """Return ``value`` as a validated ``width``-long list of plain reals."""
    if isinstance(value, (str, bytes, bool)) or not isinstance(value, (list, tuple)):
        raise R11bExportHygieneError(f"{field} needs a {width}-vector", value)
    if len(value) != width:
        raise R11bExportHygieneError(f"{field} needs {width} entries", len(value))
    return [_real(v, f"{field}[{i}]") for i, v in enumerate(value)]


def _inertia_diag(tensor: Any, field: str) -> list[float]:
    """Return the principal diagonal of ``tensor``, failing closed on coupling."""
    if not isinstance(tensor, (list, tuple)) or len(tensor) != 3:
        raise R11bExportHygieneError(f"{field} needs a 3x3 inertia", None)
    rows = [_vector(row, f"{field}[{i}]", 3) for i, row in enumerate(tensor)]
    if any(
        abs(rows[r][c]) > SYMMETRY_ATOL for r in range(3) for c in range(3) if r != c
    ):
        raise R11bExportContractError(f"{field} inertia is not a principal frame", rows)
    return [rows[i][i] for i in range(3)]


def _placement_origin(placement: Any, field: str) -> list[float]:
    """Return the translation column of a 4x4 ``placement``."""
    if not isinstance(placement, (list, tuple)) or len(placement) != 4:
        raise R11bExportHygieneError(f"{field} needs a 4x4 placement", None)
    return _vector([placement[r][3] for r in range(3)], f"{field}.origin_m", 3)


def _solid(solid: dict[str, Any]) -> dict[str, Any]:
    """Validate one chain solid and project it for the native build."""
    name = str(solid["name"])
    mass = _real(solid["mass_kg"], f"{name}.mass_kg")
    if not MASS_RANGE_KG[0] <= mass <= MASS_RANGE_KG[1]:
        raise R11bExportHygieneError(f"{name} mass outside {MASS_RANGE_KG} kg", mass)
    return {
        "name": name,
        "mass_kg": mass,
        "com_m": _vector(solid["com_m"], f"{name}.com_m", 3),
        "inertia_com_diag_kg_m2": _inertia_diag(solid["inertia_com_kg_m2"], name),
        "origin_m": _placement_origin(solid["placement"], name),
    }


def _primitive(prim: dict[str, Any]) -> dict[str, Any]:
    """Validate one revolute axis with its spec spring and proportional damper."""
    kind = str(prim["primitive"])
    if kind not in ("Rx", "Ry", "Rz"):
        raise R11bExportSchemaError("primitive kind not Rx|Ry|Rz", kind)
    coord = str(prim["coordinate"])
    spring = _real(prim["stiffness_n_m_rad"], f"{coord}.stiffness_n_m_rad")
    if not SPRING_RANGE_N_M_RAD[0] <= spring <= SPRING_RANGE_N_M_RAD[1]:
        raise R11bExportHygieneError(f"{coord} stiffness outside the SI window", spring)
    damp = _real(prim["damping_n_m_s_rad"], f"{coord}.damping_n_m_s_rad")
    if damp < 0.0:
        raise R11bExportHygieneError(f"{coord} damping is negative", damp)
    return {
        "kind": kind,
        "coordinate": coord,
        "stiffness_n_m_rad": spring,
        "damping_n_m_s_rad": damp,
        "springref_rad": _real(prim["springref_rad"], f"{coord}.springref_rad"),
    }


def r11b_export_native_body_names(payload: dict[str, Any]) -> tuple[str, ...]:
    """Native frames the R2025b build creates: the clamp plus each chain link."""
    try:
        frames = [str(link["frame"]) for link in payload.get("links", ())]
    except (KeyError, TypeError) as exc:
        raise R11bExportSchemaError("links need a frame each", str(exc)) from exc
    return (str(payload.get("clamp_frame", "")), *frames)


def _require_locks(payload: dict[str, Any]) -> None:
    """Fail closed unless the artifact pins the governed release, frames, units."""
    if payload.get("schema") != EXPORT_SCHEMA:
        raise R11bExportSchemaError("unknown export schema", payload.get("schema"))
    if payload.get("matlab_release") != REQUIRED_MATLAB_RELEASE:
        raise R11bExportSchemaError(
            "the build pins R2025b", payload.get("matlab_release")
        )
    if (
        payload.get("frame_id") != EXPORT_FRAME_ID
        or payload.get("units") != EXPORT_UNITS
    ):
        raise R11bExportSchemaError(
            "the build pins z_up_rh/SI", payload.get("frame_id")
        )
    count = payload.get("n_links")
    if isinstance(count, bool) or not isinstance(count, int):
        raise R11bExportSchemaError("n_links needs a plain int", count)
    if not MIN_LINKS <= count <= MAX_LINKS:
        raise R11bExportSchemaError("n_links outside the parity window", count)
    rigid = [
        n
        for n in r11b_export_native_body_names(payload)
        if normalise_native_body_name(n) == "rigidshaft"
    ]
    if rigid:
        raise R11bExportPerEngineParameterError(
            "the export re-introduces the unreconciled native body", rigid
        )


def _check_shared_spec(chain: ShaftChain, joints: list[dict[str, Any]]) -> None:
    """Raise unless every exported spring and damper is the shared chain's own.

    The only guard that catches a per-engine multiplier smuggled into the shared
    document builder: it compares that builder against the chain, not itself.
    """
    for i, joint in enumerate(joints):
        kinds = [p["kind"] for p in joint["primitives"]]
        want = [chain.bend_stiffness[i]] * len(kinds)
        if chain.torsion:
            want[-1] = chain.twist_stiffness[i]
        if kinds[2:] != (["Ry"] if chain.torsion else []):
            raise R11bExportPerEngineParameterError(f"joint {i} axes", kinds)
        if [p["stiffness_n_m_rad"] for p in joint["primitives"]] != want:
            raise R11bExportPerEngineParameterError(f"joint {i} springs", want)
        damped = [chain.damping_beta_s * k for k in want]
        if [p["damping_n_m_s_rad"] for p in joint["primitives"]] != damped:
            raise R11bExportPerEngineParameterError(f"joint {i} damping", damped)


def _project(chain: ShaftChain) -> dict[str, Any]:
    """Return the validated build-target projection of ``chain``'s shared document."""
    document = clamped_shaft_document(chain)
    clamp_body = document["bodies"][1]
    links = [
        {
            "index": i,
            "frame": str(body["name"]),
            "solids": [_solid(solid) for solid in body["solids"]],
        }
        for i, body in enumerate(document["bodies"][2:])
    ]
    joints = [
        {
            "index": i,
            "name": str(joint["name"]),
            "parent_frame": str(joint["parent"]),
            "child_frame": str(joint["child"]),
            "origin_m": _placement_origin(joint["parent_to_base"], str(joint["name"])),
            "primitives": [_primitive(prim) for prim in joint["primitives"]],
        }
        for i, joint in enumerate(document["joints"][1:])
    ]
    if len(links) != chain.n_links or len(joints) != chain.n_links:
        raise R11bExportSchemaError("frame count disagrees with n_links", len(links))
    _check_shared_spec(chain, joints)
    span = _real(chain.span_m, "span_m")
    covered = _real(chain.joint_s_m[0], "joint_s_m[0]") + sum(
        _real(hi, "link_bounds_m") - _real(lo, "link_bounds_m")
        for lo, hi in chain.link_bounds_m
    )
    if abs(covered - span) > PARTITION_RTOL * max(span, 1.0):
        raise R11bExportPerEngineParameterError(
            "the chain does not partition its flexible span", covered
        )
    payload: dict[str, Any] = {
        "schema": EXPORT_SCHEMA,
        "matlab_release": REQUIRED_MATLAB_RELEASE,
        "frame_id": EXPORT_FRAME_ID,
        "units": EXPORT_UNITS,
        "club_name": str(chain.club.name),
        "flex": str(chain.record["flex"]),
        "profile_status": str(chain.record["profile_status"]),
        "n_links": chain.n_links,
        "span_m": span,
        "clamp_frame": str(clamp_body["name"]),
        "clamp_solids": [_solid(solid) for solid in clamp_body["solids"]],
        "links": links,
        "joints": joints,
        "record_sha256": "",
    }
    _require_locks(payload)
    return payload


def canonical_r11b_export_json(payload: dict[str, Any]) -> str:
    """Return the sorted-key RFC-8259 body of ``payload`` with the seal blanked.

    Raises :class:`R11bExportHygieneError` for NaN, ±Inf or non-JSON content.
    """
    body = dict(payload, record_sha256="")
    try:
        return json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise R11bExportHygieneError("payload is not strict JSON", str(exc)) from exc


def seal_r11b_export_sha256(payload: dict[str, Any]) -> str:
    """Return the SHA-256 of :func:`canonical_r11b_export_json`."""
    canonical = canonical_r11b_export_json(payload).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def export_r11b_simscape_chain_build(chain: ShaftChain) -> dict[str, Any]:
    """Return the sealed R2025b build target for the shared chain ``chain``.

    Precondition: ``chain`` is exactly a shared :class:`ShaftChain` with
    :data:`MIN_LINKS`..:data:`MAX_LINKS` links. Postcondition: the artifact
    projects the shared chain document field-for-field, partitions ``span_m``
    exactly, pins R2025b / ``z_up_rh`` / SI, and is sealed in-band.
    """
    if type(chain) is not ShaftChain:
        raise R11bExportContractError(
            "chain needs the shared ShaftChain type", type(chain).__name__
        )
    if isinstance(chain.n_links, bool) or not MIN_LINKS <= chain.n_links <= MAX_LINKS:
        raise R11bExportSchemaError("n_links outside the parity window", chain.n_links)
    payload = _project(chain)
    payload["record_sha256"] = seal_r11b_export_sha256(payload)
    return payload


def _first_divergence(payload: dict[str, Any], expected: dict[str, Any]) -> str:
    """Return the first top-level key whose canonical JSON differs, else ``""``."""
    for key in sorted(expected.keys() | payload.keys()):
        if key == "record_sha256":
            continue
        if key not in payload or key not in expected:
            return str(key)
        got = canonical_r11b_export_json({key: payload[key]})
        if got != canonical_r11b_export_json({key: expected[key]}):
            return str(key)
    return ""


def verify_r11b_export_record(payload: dict[str, Any], *, chain: ShaftChain) -> None:
    """Recompute ``payload`` from ``chain`` and raise on any divergence.

    The seal is checked against the artifact's own canonical JSON, then the
    governance locks, then the whole record (keys and values) is compared with
    its recomputation from the shared chain spec — so a rewritten-and-resealed
    record still fails.
    """
    if not isinstance(payload, dict) or not payload:
        raise R11bExportContractError(
            "payload needs the sealed export mapping", type(payload).__name__
        )
    if payload.get("record_sha256") != seal_r11b_export_sha256(payload):
        raise R11bExportContractError("record_sha256 does not seal the canonical JSON")
    _require_locks(payload)
    key = _first_divergence(payload, _project(chain))
    if key:
        raise R11bExportPerEngineParameterError(
            f"{key} was not recomputed from the shared chain spec", key
        )
