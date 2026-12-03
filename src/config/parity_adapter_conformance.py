"""Five-engine adapter conformance against the pinned A1 fixture (#15794 B3).

B1 made a ``verified`` cell of ``engine_capability_matrix.v2.json`` require a
fixture id and a tolerance id.  This module is the gate an adapter run must
pass before such a cell may be written.  It judges *evidence* -- what a Drake,
Pinocchio, OpenSim, MyoSuite, or Simscape run measured -- and never runs an
engine itself, so a missing engine is recorded with :func:`unavailable_verdict`
instead of being skipped or passed.

An evidence record conforms only when all of these hold:

* the engine is one of the five comparators (MuJoCo is the reference);
* the capability is in the v2 matrix, and its tolerance regime comes from
  the matrix, not from the caller;
* ``fixture_id`` equals :func:`a1_fixture_id`, which is derived from the
  committed A1 pin (schema, capture id, capture sha256);
* ``model_sha256`` is a 64-character hex digest;
* there is exactly one finite, non-negative value per bound registered in
  ``parity_tolerances.yaml``, each ``<=`` the registered maximum.  Error
  bounds and evaluation parameters (floors, thresholds) are both upper
  bounds in that record, so one comparison covers both;
* the provenance covers every engine: ``engine_version`` everywhere.
  Pinocchio constrained-contact evidence names its pinned external solver.
  Simscape offline goldens carry their own digest, are bound to the same
  fixture id and model hash, and flexible-shaft goldens declare the beam
  discretization.

Design by Contract:
    Preconditions: the v2 matrix, tolerance record, and A1 fixture are the
        committed documents; evidence fields have the declared types.
    Postconditions: verdicts are frozen; ``conforming`` is ``True`` only when
        ``violations`` is empty; :func:`verified_cell` refuses anything else.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from types import MappingProxyType
from typing import Any, Final

import yaml

from src.config.parity_tolerances_loader import (
    CONFIG_DIR,
    TOLERANCES_PATH,
    registered_maximum,
)
from src.motion_capture.a1_reference_fixture import load_fixture

MATRIX_PATH: Final = CONFIG_DIR / "engine_capability_matrix.v2.json"
REFERENCE_ENGINE: Final[str] = "mujoco"
_HEX64: Final = re.compile(r"[0-9a-f]{64}")
_CONSTRAINED_CONTACT: Final = frozenset({"grip_flexible_shaft", "ground_contact"})
_FLEXIBLE_SHAFT: Final[str] = "grip_flexible_shaft"


@lru_cache(maxsize=1)
def _matrix() -> Mapping[str, Any]:
    """Return the committed v2 capability matrix."""
    doc = json.loads(MATRIX_PATH.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or doc.get("schema_version") != "2.0.0":
        raise ValueError(f"{MATRIX_PATH.name} must be a schema 2.0.0 mapping")
    return doc


COMPARATOR_ENGINES: Final[tuple[str, ...]] = tuple(
    sorted(e for e in _matrix()["engines"] if e != REFERENCE_ENGINE)
)


def tolerance_id_for(capability: str) -> str:
    """Return the tolerance regime the v2 matrix assigns to ``capability``."""
    body = _matrix()["capabilities"].get(capability)
    if not isinstance(body, dict) or not isinstance(body.get("tolerance_id"), str):
        raise ValueError(f"capability {capability!r} is not in the v2 matrix")
    return str(body["tolerance_id"])


@lru_cache(maxsize=16)
def registered_bounds(tolerance_id: str) -> tuple[str, ...]:
    """Return the bound names recorded for ``tolerance_id``, in file order."""
    doc = yaml.safe_load(TOLERANCES_PATH.read_text(encoding="utf-8"))
    regime = doc.get("regimes", {}).get(tolerance_id)
    if not isinstance(regime, dict) or not isinstance(regime.get("bounds"), dict):
        raise ValueError(f"tolerance regime {tolerance_id!r} is not recorded")
    return tuple(str(b) for b in regime["bounds"])


@lru_cache(maxsize=1)
def a1_fixture_id() -> str:
    """Return ``<schema>#<capture id>@sha256:<digest>`` from the committed A1 pin."""
    fx = load_fixture()
    cap = fx["capture"]
    return f"{fx['schema']}#{cap['id']}@sha256:{cap['sha256']}"


@dataclass(frozen=True)
class ConformanceEvidence:
    """What one comparator adapter run measured against the A1 fixture."""

    engine: str
    capability: str
    fixture_id: str
    model_sha256: str
    measurements: Mapping[str, float]
    provenance: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate field types and freeze the two mappings."""
        for name in ("engine", "capability", "fixture_id", "model_sha256"):
            if not isinstance(getattr(self, name), str):
                raise ValueError(f"{name} must be a string")
        if not isinstance(self.measurements, Mapping) or not isinstance(
            self.provenance, Mapping
        ):
            raise ValueError("measurements and provenance must be mappings")
        meas = {str(k): float(v) for k, v in self.measurements.items()}
        prov = {str(k): str(v) for k, v in self.provenance.items()}
        object.__setattr__(self, "measurements", MappingProxyType(meas))
        object.__setattr__(self, "provenance", MappingProxyType(prov))

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable mapping."""
        return {
            "engine": self.engine,
            "capability": self.capability,
            "fixture_id": self.fixture_id,
            "model_sha256": self.model_sha256,
            "measurements": dict(self.measurements),
            "provenance": dict(self.provenance),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ConformanceEvidence:
        """Rebuild evidence from :meth:`to_dict` output, failing on missing keys."""
        keys = ("engine", "capability", "fixture_id", "model_sha256", "measurements")
        missing = [k for k in keys if k not in data]
        if missing:
            raise ValueError(f"conformance evidence missing keys: {missing}")
        return cls(
            engine=data["engine"],
            capability=data["capability"],
            fixture_id=data["fixture_id"],
            model_sha256=data["model_sha256"],
            measurements=data["measurements"],
            provenance=data.get("provenance", {}),
        )


@dataclass(frozen=True)
class ConformanceVerdict:
    """Fail-closed B3 verdict for one engine and capability."""

    engine: str
    capability: str
    conforming: bool
    fixture_id: str
    tolerance_id: str
    violations: tuple[str, ...] = ()


def _bound_violations(tol_id: str, measured: Mapping[str, float]) -> list[str]:
    """Check every registered bound is present, finite, non-negative, in budget."""
    bounds = registered_bounds(tol_id)
    out = [f"bound_missing:{b}" for b in bounds if b not in measured]
    out += [f"bound_unregistered:{b}" for b in measured if b not in bounds]
    for b in bounds:
        if b not in measured:
            continue
        value = measured[b]
        if not math.isfinite(value):
            out.append(f"bound_non_finite:{b}")
        elif value < 0.0:
            out.append(f"bound_negative:{b}")
        elif value > registered_maximum(tol_id, b):
            out.append(f"bound_exceeded:{b}")
    return out


def _required(prov: Mapping[str, str], *keys: str) -> list[str]:
    """Return ``provenance_missing`` findings for blank or absent keys."""
    return [f"provenance_missing:{k}" for k in keys if not prov.get(k, "").strip()]


def _simscape_violations(ev: ConformanceEvidence) -> list[str]:
    """Bind a Simscape offline golden to the fixture id and model hash."""
    prov = ev.provenance
    keys = ["offline_golden_sha256", "golden_fixture_id", "golden_model_sha256"]
    if ev.capability == _FLEXIBLE_SHAFT:
        keys.append("beam_discretization_elements")
    out = _required(prov, *keys)
    golden = prov.get("offline_golden_sha256")
    if golden is not None and not _HEX64.fullmatch(golden):
        out.append("offline_golden_sha256_invalid")
    if "golden_fixture_id" in prov and prov["golden_fixture_id"] != ev.fixture_id:
        out.append("golden_fixture_id_mismatch")
    if "golden_model_sha256" in prov and prov["golden_model_sha256"] != ev.model_sha256:
        out.append("golden_model_sha256_mismatch")
    beam = prov.get("beam_discretization_elements")
    if beam is not None and not (beam.isdigit() and int(beam) > 0):
        out.append("beam_discretization_invalid")
    return out


def _provenance_violations(ev: ConformanceEvidence) -> list[str]:
    """Apply the engine-specific provenance rules of the B3 work package."""
    out = _required(ev.provenance, "engine_version")
    if ev.engine == "pinocchio" and ev.capability in _CONSTRAINED_CONTACT:
        out += _required(ev.provenance, "external_solver", "external_solver_version")
    if ev.engine == "simscape":
        out += _simscape_violations(ev)
    return out


def evaluate_adapter_conformance(ev: ConformanceEvidence) -> ConformanceVerdict:
    """Judge one adapter run against the A1 fixture and its registered budget."""
    viols: list[str] = []
    if ev.engine not in COMPARATOR_ENGINES:
        viols.append(f"engine_not_comparator:{ev.engine}")
    try:
        tol_id = tolerance_id_for(ev.capability)
    except ValueError:
        tol_id = ""
        viols.append(f"capability_unknown:{ev.capability}")
    if ev.fixture_id != a1_fixture_id():
        viols.append("fixture_id_mismatch")
    if not _HEX64.fullmatch(ev.model_sha256):
        viols.append("model_sha256_invalid")
    if tol_id:
        viols += _bound_violations(tol_id, ev.measurements)
    viols += _provenance_violations(ev)
    v = tuple(viols)
    return ConformanceVerdict(ev.engine, ev.capability, not v, ev.fixture_id, tol_id, v)


def unavailable_verdict(
    engine: str, capability: str, reason: str
) -> ConformanceVerdict:
    """Record that ``engine`` could not run; such a verdict never conforms."""
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("an unavailable engine needs a stated reason")
    tol_id = tolerance_id_for(capability)
    return ConformanceVerdict(
        engine,
        capability,
        False,
        a1_fixture_id(),
        tol_id,
        (f"engine_unavailable:{reason.strip()}",),
    )


def verified_cell(verdict: ConformanceVerdict) -> dict[str, str]:
    """Return the B1 ``verified`` cell a conforming verdict justifies."""
    if not verdict.conforming or verdict.violations:
        raise ValueError(f"verdict does not conform: {verdict.violations}")
    return {
        "status": "verified",
        "fixture_id": verdict.fixture_id,
        "tolerance_id": verdict.tolerance_id,
    }
