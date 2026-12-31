"""NSX-94 cross-engine co-contraction trade-off evidence (issue #12723).

Builds a JSON summary of :func:`cocontraction_sweep` on the constructed OpenSim
Millard elbow and the pinned MyoSuite ``myoelbow_1dof6muscles`` model used in
``tests/unit/engines/*/test_muscle_mechanics_*.py``.  The ``myosuite`` row
records the model's SHA-256 and the MuJoCo version, and there is no stand-in
model: a missing ``myo_sim`` checkout raises.  The committed artifact
is validated in CI without engine installs; regeneration skips cleanly when an
engine is missing.

Every entry also carries the qualification of each frame its engine swept, so
a frame whose reserves carry the load is flagged ``NOT_QUALIFIED`` with the
reasons instead of being dropped from the evidence.

:func:`validate_tradeoff_report` binds each row to the one fixture its engine's
producer builds: an ``opensim`` row must be the constructed Millard elbow and a
``myosuite`` row the pinned ``myoelbow_1dof6muscles``, exactly once per engine.  A
published model, a stand-in or a hand-edited fixture name therefore fails closed
instead of passing as that engine's evidence.  The ``opensim`` row's model hash
and engine version are recorded only when an OpenSim 4.6 host regenerates it, so
its identity here is the declared construction, not a file digest.  It also
re-derives the trade-off from each row's own numbers: the stored monotonicity
flags are cross-checked, never trusted.

:func:`validate_closed_loop_variance` re-derives a serialised variance curve's
shape and requires the U-curve; only synthetic loops are checked so far, and the
committed engine evidence makes no closed-loop variance claim.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

from src.shared.python.loop_nullspace.muscle_cocontraction import (
    NON_CLAIMS,
    SweepConfig,
    SweepStatus,
    CocontractionSweep,
    cocontraction_sweep,
)
from src.shared.python.loop_nullspace.muscle_fiber import total_activation
from src.shared.python.loop_nullspace.muscle_frame import MuscleFrame
from src.shared.python.loop_nullspace.muscle_noise import muscle_noise_spec
from src.shared.python.loop_nullspace.muscle_stiffness import StiffnessModel
from src.shared.python.loop_nullspace.muscle_variance import (
    CocontractionVarianceCurve,
    VarianceShape,
    classify_variance_shape,
)

__all__ = [
    "DEFAULT_EVIDENCE_PATH",
    "build_tradeoff_report",
    "closed_loop_variance_block",
    "load_tradeoff_report",
    "myosuite_elbow_model_path",
    "validate_closed_loop_variance",
    "validate_tradeoff_report",
    "write_tradeoff_report",
]

_REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_EVIDENCE_PATH = (
    _REPO_ROOT
    / "docs/research/loop_nullspace/evidence/nsx94_cocontraction_tradeoff.json"
)
_SCHEMA = "nsx94_cocontraction_tradeoff/v1"
_REQUIRED_ENGINES = frozenset({"opensim", "myosuite"})
_OPENSIM_FIXTURE = "constructed-millard-elbow"
_KAPPA = 0.05
_DT = 1e-3
_N_LEVELS = 7
_LINEARITY_LIMIT = 0.10
_OPENSIM_TORQUE_NM = 15.0
# Pose and torque exercised on the pinned elbow by
# tests/unit/engines/mujoco/test_muscle_mechanics_mujoco.py (#13717).
_MYOSUITE_TORQUE_NM = 5.0
_MYOSUITE_FLEXION_RAD = 1.0
_MYOSUITE_FIXTURE = "pinned-myoelbow-1dof6muscles"
_MYOSUITE_ELBOW = Path("elbow") / "myoelbow_1dof6muscles.xml"
_SHA256_HEX_LEN = 64
# One fixture per engine: the model the engine's producer actually builds.  A row
# from any other fixture -- a published model, a stand-in, a hand-edited name -- is
# not evidence for that engine, so the validator refuses it (R11, no silent
# fallback).  The ``opensim`` row's model hash and engine version are recorded only
# on regeneration by an OpenSim 4.6 host; until then its identity is the declared
# construction below.
_ENGINE_FIXTURES = {"opensim": _OPENSIM_FIXTURE, "myosuite": _MYOSUITE_FIXTURE}
_NOISE_TRACE = "joint_torque_noise_variance_N2m2"
_STIFFNESS_TRACE = "joint_stiffness_trace_Nm_per_rad"
_ACCOUNTING_STATUSES = frozenset({"COMPUTED", "NOT_QUALIFIED"})


@dataclass(frozen=True)
class _AccountingFrame:
    """One frame an engine sweeps and the status its declared fixture yields.

    Preconditions (``ValueError``): ``torque_nm`` is positive and finite, and
    ``status`` is one of :data:`_ACCOUNTING_STATUSES`.
    """

    torque_nm: float
    status: str

    def __post_init__(self) -> None:
        _positive_finite_torque(
            self.torque_nm,
            f"declared frame torque must be positive and finite, got {self.torque_nm!r}",
        )
        if self.status not in _ACCOUNTING_STATUSES:
            raise ValueError(
                "declared frame status must be COMPUTED or NOT_QUALIFIED, "
                f"got {self.status!r}"
            )


# Both mechanisms the U-curve needs (M1 noise rises, M3 stiffness falls).
_VARIANCE_MECHANISMS = frozenset(
    {"H-NOISE-SIGNAL-DEPENDENT", "H-MUSCLE-SHORT-RANGE-STIFFNESS"}
)


@dataclass(frozen=True)
class _EngineSpec:
    engine: str
    torque_nm: float
    fixture: str
    accounting: tuple[_AccountingFrame, ...]


def _finite_number(value: object, message: str) -> float:
    """Coerce ``value`` to a finite float, or raise ``ValueError`` (never leak).

    Postcondition: hostile inputs (bools, non-numbers, ints beyond float range)
    fail closed with ``message`` instead of escaping as ``TypeError`` or
    ``OverflowError``.
    """
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(message)
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(message) from None
    if not math.isfinite(number):
        raise ValueError(message)
    return number


def _finite_list(value: object, name: str) -> list[float]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} must be a non-empty list of numbers")
    return [_finite_number(item, f"{name} must hold finite numbers") for item in value]


def _positive_finite_torque(value: object, message: str) -> float:
    """Coerce ``value`` to a positive finite torque in N m, or ``ValueError``."""
    torque = _finite_number(value, message)
    if torque <= 0.0:
        raise ValueError(message)
    return torque


# Frames the pinned elbow was exercised at by #13717 -- 2 and 5 N m close the
# torque, 200 N m leaves a reserve carrying the load -- with the status the
# declared fixture yields at each.  The producer asserts its own sweep agrees, so
# a model that no longer yields a declared status stops regeneration instead of
# letting the evidence be relabelled.
_MYOSUITE_ACCOUNTING = (
    _AccountingFrame(2.0, "COMPUTED"),
    _AccountingFrame(_MYOSUITE_TORQUE_NM, "COMPUTED"),
    _AccountingFrame(200.0, "NOT_QUALIFIED"),
)
# The constructed Millard elbow has only been generated on an OpenSim 4.6 host,
# so its accounting stays at the reported frame until that host regenerates it.
_OPENSIM_ACCOUNTING = (_AccountingFrame(_OPENSIM_TORQUE_NM, "COMPUTED"),)
# The frames each engine's producer sweeps.  The committed accounting must cover
# exactly these and carry their declared status: a dropped frame, an invented
# one, or a relabelled one is not evidence for that engine.
_ENGINE_ACCOUNTING = {
    "opensim": _OPENSIM_ACCOUNTING,
    "myosuite": _MYOSUITE_ACCOUNTING,
}


def _sweep_config(frame: MuscleFrame) -> SweepConfig:
    return SweepConfig(
        noise=muscle_noise_spec(frame, kappa=_KAPPA),
        dt=_DT,
        stiffness_model=StiffnessModel.ENGINE_CURVE,
        n_levels=_N_LEVELS,
        linearity_limit=_LINEARITY_LIMIT,
    )


def _sweep_at(frame: MuscleFrame, torque_nm: float) -> CocontractionSweep:
    return cocontraction_sweep(
        frame,
        np.array([torque_nm], dtype=np.float64),
        total_activation(frame.n_muscles),
        _sweep_config(frame),
    )


def _run_sweep(frame: MuscleFrame, torque_nm: float) -> CocontractionSweep:
    sweep = _sweep_at(frame, torque_nm)
    if sweep.status is not SweepStatus.COMPUTED:
        reasons = "; ".join(sweep.reasons) or "unknown"
        raise ValueError(f"sweep not qualified for report: {reasons}")
    return sweep


def _entry_from_sweep(
    engine: str,
    fixture: str,
    torque_nm: float,
    sweep: CocontractionSweep,
) -> dict[str, Any]:
    noise = sweep.noise_trace.values.ravel()
    stiffness = sweep.stiffness_trace.values.ravel()
    if noise.shape != stiffness.shape or len(noise) < 3:
        raise ValueError("sweep must have at least three co-contraction levels")
    mono_noise = bool(np.all(np.diff(noise) > 0.0))
    mono_stiff = bool(np.all(np.diff(stiffness) > 0.0))
    return {
        "engine": engine,
        "fixture": fixture,
        "net_torque_N_m": torque_nm,
        "sweep_status": sweep.status.value,
        "index_name": sweep.index_name,
        "levels": sweep.levels.tolist(),
        "torque_residual_max": float(np.max(sweep.torque_residual)),
        _NOISE_TRACE: noise.tolist(),
        _STIFFNESS_TRACE: stiffness.tolist(),
        "noise_monotone_increasing": mono_noise,
        "stiffness_monotone_increasing": mono_stiff,
        "fiber_nullity": sweep.fiber_nullity,
        "non_claims": NON_CLAIMS,
    }


def _frame_accounting(
    frame: MuscleFrame, torques_nm: Sequence[float]
) -> list[dict[str, Any]]:
    """Qualification of every swept frame, ``NOT_QUALIFIED`` frames included.

    Preconditions: ``torques_nm`` non-empty, positive and finite (``ValueError``).
    Postcondition: one row per declared torque, in declaration order, carrying
    the sweep's own status and reasons -- a frame whose reserves carry the load
    is flagged, never dropped.
    """
    if not torques_nm:
        raise ValueError("frame accounting needs at least one net torque")
    rows: list[dict[str, Any]] = []
    for torque_nm in torques_nm:
        torque = _positive_finite_torque(
            torque_nm, f"net torque must be positive and finite, got {torque_nm!r}"
        )
        sweep = _sweep_at(frame, torque)
        rows.append(
            {
                "net_torque_N_m": torque,
                "status": sweep.status.value,
                "reasons": list(sweep.reasons),
            }
        )
    return rows


def _require_reported_frame_computed(
    engine: str, torque_nm: float, rows: Sequence[dict[str, Any]]
) -> None:
    """The entry's traces must come from a frame the sweep qualified."""
    computed = {row["net_torque_N_m"] for row in rows if row["status"] == "COMPUTED"}
    if float(torque_nm) not in computed:
        raise ValueError(f"{engine}: reported frame {torque_nm} N m is not COMPUTED")


def _require_declared_frame_statuses(
    engine: str, rows: Sequence[dict[str, Any]]
) -> None:
    """Every swept row must yield the status the engine's declaration records.

    Precondition (``ValueError`` otherwise): each row names a declared frame and
    carries its declared status, so a model that no longer qualifies a frame
    stops regeneration instead of letting the evidence be relabelled.
    """
    declared = _ENGINE_ACCOUNTING.get(engine)
    if declared is None:
        raise ValueError(f"{engine}: no swept frames are declared for this engine")
    expected = {frame.torque_nm: frame.status for frame in declared}
    for row in rows:
        torque = row["net_torque_N_m"]
        status = expected.get(torque)
        if status is None:
            raise ValueError(f"{engine}: {torque} N m is not a declared frame")
        if row["status"] != status:
            raise ValueError(
                f"{engine}: the {torque} N m frame is declared {status}, "
                f"got {row['status']}"
            )


def _opensim_elbow_frame() -> MuscleFrame:
    from src.engines.physics_engines.opensim.python.muscle_mechanics import (
        opensim_muscle_frame,
    )
    from src.shared.python.engine_core.opensim_runtime import import_opensim

    osim = import_opensim()
    osim.Logger.setLevelString("error")
    model = osim.Model()
    model.setName("elbow-nsx94")
    ground = model.getGround()
    body = osim.Body(
        "forearm", 1.0, osim.Vec3(0, -0.15, 0), osim.Inertia(0.02, 0.02, 0.005)
    )
    model.addBody(body)
    joint = osim.PinJoint(
        "elbow", ground, osim.Vec3(0), osim.Vec3(0), body, osim.Vec3(0), osim.Vec3(0)
    )
    joint.upd_coordinates(0).setName("flex")
    model.addJoint(joint)
    for name, f_max, x in (("flexor", 1000.0, 0.03), ("extensor", 1200.0, -0.03)):
        mus = osim.Millard2012EquilibriumMuscle(name, f_max, 0.12, 0.18, 0.0)
        mus.addNewPathPoint(name + "_o", ground, osim.Vec3(x, 0.25, 0.0))
        mus.addNewPathPoint(name + "_i", body, osim.Vec3(x, -0.04, 0.0))
        model.addForce(mus)
    state = model.initSystem()
    model.getCoordinateSet().get(0).setValue(state, 0.0)
    model.realizePosition(state)
    return opensim_muscle_frame(model, state)


def myosuite_elbow_model_path(myo_sim_root: Path) -> Path:
    """Return the pinned MyoSuite elbow MJCF under ``myo_sim_root``.

    Raises:
        FileNotFoundError: when the pinned ``myo_sim`` checkout is absent.  There
            is deliberately no stand-in model (R11, no silent fallback).
    """
    path = Path(myo_sim_root) / _MYOSUITE_ELBOW
    if not path.is_file():
        raise FileNotFoundError(
            f"pinned myo_sim elbow not found at {path}; "
            "run scripts/setup_myosuite_models.sh"
        )
    return path


def _myosuite_elbow_frame() -> tuple[MuscleFrame, dict[str, str]]:
    from src.engines.physics_engines.myosuite.python.golfer_scene import (
        MYO_SIM_RELATIVE,
        REPO_ROOT_DEFAULT,
    )
    from src.engines.physics_engines.myosuite.python.muscle_mechanics import (
        mujoco_muscle_frame,
    )

    mujoco = __import__("mujoco")
    path = myosuite_elbow_model_path(REPO_ROOT_DEFAULT / MYO_SIM_RELATIVE)
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    data.qpos[0] = _MYOSUITE_FLEXION_RAD
    mujoco.mj_forward(model, data)
    provenance = {
        "fixture": _MYOSUITE_FIXTURE,
        "model_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "engine_version": str(mujoco.__version__),
    }
    return mujoco_muscle_frame(model, data), provenance


def build_tradeoff_report(
    *,
    engines: Sequence[str] = ("opensim", "myosuite"),
) -> dict[str, Any]:
    """Run sweeps and return the report dict (may import heavy engines).

    Postcondition: every entry carries ``frame_accounting`` for each frame its
    engine swept, and the entry's traces come from a ``COMPUTED`` frame.
    """
    unknown = set(engines) - _REQUIRED_ENGINES
    if unknown:
        raise ValueError(f"unknown engines: {sorted(unknown)}")
    specs = (
        _EngineSpec(
            "opensim",
            _OPENSIM_TORQUE_NM,
            _OPENSIM_FIXTURE,
            _OPENSIM_ACCOUNTING,
        ),
        _EngineSpec(
            "myosuite",
            _MYOSUITE_TORQUE_NM,
            _MYOSUITE_FIXTURE,
            _MYOSUITE_ACCOUNTING,
        ),
    )
    entries: list[dict[str, Any]] = []
    for spec in specs:
        if spec.engine not in engines:
            continue
        provenance: dict[str, str] = {"fixture": spec.fixture}
        if spec.engine == "opensim":
            frame = _opensim_elbow_frame()
        else:
            frame, provenance = _myosuite_elbow_frame()
        accounting = _frame_accounting(
            frame, [declared.torque_nm for declared in spec.accounting]
        )
        _require_declared_frame_statuses(spec.engine, accounting)
        _require_reported_frame_computed(spec.engine, spec.torque_nm, accounting)
        sweep = _run_sweep(frame, spec.torque_nm)
        entry = _entry_from_sweep(
            spec.engine, provenance["fixture"], spec.torque_nm, sweep
        )
        entries.append({**entry, **provenance, "frame_accounting": accounting})
    entries.sort(key=lambda row: row["engine"])
    return {
        "schema": _SCHEMA,
        "issue": 12723,
        "validation_status": "UNVALIDATED",
        "non_claims": NON_CLAIMS,
        "entries": entries,
    }


def write_tradeoff_report(path: Path | None = None) -> Path:
    """Write the full two-engine report to ``path`` (default evidence location)."""
    target = path or DEFAULT_EVIDENCE_PATH
    doc = build_tradeoff_report()
    validate_tradeoff_report(doc)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return target


def load_tradeoff_report(path: Path | None = None) -> dict[str, Any]:
    """Load and parse the committed evidence JSON."""
    target = path or DEFAULT_EVIDENCE_PATH
    if not target.is_file():
        raise FileNotFoundError(target)
    return json.loads(target.read_text(encoding="utf-8"))


def _validate_engine_identity(
    engine: str, entry: dict[str, Any], seen: set[str]
) -> None:
    """Bind one row to its engine's declared fixture, once per engine.

    Preconditions: ``engine`` is a non-empty string (checked by the caller).
    Postcondition (``ValueError`` otherwise): ``engine`` is an engine the report
    requires, it has not been reported already, and ``entry['fixture']`` is the
    fixture that engine's producer builds -- so a published model, a stand-in or
    a hand-edited name never satisfies an engine requirement.
    """
    declared = _ENGINE_FIXTURES.get(engine)
    if declared is None:
        raise ValueError(f"unknown engine in report: {engine!r}")
    if engine in seen:
        raise ValueError(f"{engine}: engine reported more than once")
    fixture = entry.get("fixture")
    if fixture != declared:
        raise ValueError(
            f"{engine}: fixture must be the declared {declared!r}, got {fixture!r}"
        )


def _validate_myosuite_provenance(entry: dict[str, Any]) -> None:
    """The ``myosuite`` row must name the pinned model and its versions."""
    sha = entry.get("model_sha256")
    if (
        not isinstance(sha, str)
        or len(sha) != _SHA256_HEX_LEN
        or any(ch not in "0123456789abcdef" for ch in sha)
    ):
        raise ValueError("myosuite: model_sha256 must be 64 lowercase hex chars")
    version = entry.get("engine_version")
    if not isinstance(version, str) or not version:
        raise ValueError("myosuite: engine_version must be a non-empty string")


def _validate_accounting_row(engine: str, row: object) -> float:
    """Check one frame of the per-engine qualification accounting."""
    if not isinstance(row, dict):
        raise ValueError(f"{engine}: each frame_accounting row must be a mapping")
    torque = _positive_finite_torque(
        row.get("net_torque_N_m"),
        f"{engine}: frame_accounting net_torque_N_m must be a positive finite number",
    )
    status = row.get("status")
    if not isinstance(status, str) or status not in _ACCOUNTING_STATUSES:
        raise ValueError(
            f"{engine}: frame_accounting status must be COMPUTED or NOT_QUALIFIED"
        )
    reasons = row.get("reasons")
    if not isinstance(reasons, list) or not all(
        isinstance(reason, str) and reason.strip() for reason in reasons
    ):
        raise ValueError(
            f"{engine}: frame_accounting reasons must be non-empty strings"
        )
    if status == "NOT_QUALIFIED" and not reasons:
        raise ValueError(f"{engine}: a NOT_QUALIFIED frame must record its reasons")
    if status == "COMPUTED" and reasons:
        raise ValueError(f"{engine}: a COMPUTED frame must not record reasons")
    return torque


def _validate_frame_accounting(entry: dict[str, Any]) -> None:
    """Each engine flags every frame it swept, qualified or not.

    Postcondition: the rows name exactly the frames the engine's producer
    sweeps, each at a distinct positive net torque, a ``NOT_QUALIFIED`` row
    carries its reasons, and the entry's own traces come from a ``COMPUTED``
    frame.
    """
    engine = str(entry.get("engine"))
    rows = entry.get("frame_accounting")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{engine}: frame_accounting must be a non-empty list")
    torques = [_validate_accounting_row(engine, row) for row in rows]
    if len(set(torques)) != len(torques):
        raise ValueError(f"{engine}: frame_accounting repeats a net torque")
    declared = _ENGINE_ACCOUNTING.get(engine)
    if declared is None:
        raise ValueError(f"{engine}: no swept frames are declared for this engine")
    expected = {frame.torque_nm: frame.status for frame in declared}
    computed = {
        torque
        for torque, row in zip(torques, rows, strict=True)
        if row["status"] == "COMPUTED"
    }
    reported = _positive_finite_torque(
        entry.get("net_torque_N_m"),
        f"{engine}: the reported net_torque_N_m must be a positive finite number",
    )
    if reported not in computed:
        raise ValueError(
            f"{engine}: the reported net_torque_N_m must appear as a COMPUTED frame"
        )
    if set(torques) != set(expected):
        raise ValueError(
            f"{engine}: frame_accounting must cover exactly the swept frames "
            f"{sorted(expected)}, got {sorted(torques)}"
        )
    for torque, row in zip(torques, rows, strict=True):
        if row["status"] != expected[torque]:
            raise ValueError(
                f"{engine}: the {torque} N m frame is declared {expected[torque]}, "
                f"got {row['status']}"
            )


def _strictly_rising(engine: str, entry: dict[str, Any], name: str) -> list[float]:
    """Return ``entry[name]`` as floats, or ``ValueError`` unless it strictly rises."""
    values = _finite_list(entry.get(name), f"{engine}: {name}")
    if any(later <= earlier for earlier, later in pairwise(values)):
        raise ValueError(f"{engine}: {name} must be strictly increasing")
    return values


def _validate_traces(engine: str, entry: dict[str, Any]) -> None:
    """Re-derive one row's trade-off from its numbers, not from its flags.

    Postcondition (``ValueError`` otherwise): ``levels`` and both traces are
    finite, strictly increasing and equally long (at least three levels), the
    noise variance is non-negative, and the recorded monotonicity flags agree.
    """
    levels = _strictly_rising(engine, entry, "levels")
    noise = _strictly_rising(engine, entry, _NOISE_TRACE)
    stiffness = _strictly_rising(engine, entry, _STIFFNESS_TRACE)
    if len(levels) < 3:
        raise ValueError(f"{engine}: need at least three co-contraction levels")
    if len(noise) != len(levels) or len(stiffness) != len(levels):
        raise ValueError(f"{engine}: trace length must match levels")
    if noise[0] < 0.0:
        raise ValueError(f"{engine}: {_NOISE_TRACE} must be non-negative")
    for flag in ("noise_monotone_increasing", "stiffness_monotone_increasing"):
        if entry.get(flag) is not True:
            raise ValueError(f"{engine}: {flag} must agree with its monotone trace")


def validate_tradeoff_report(doc: object) -> None:
    """Fail closed on schema, engine coverage, and trade-off invariants."""
    if not isinstance(doc, dict):
        raise TypeError("report must be a mapping")
    if doc.get("schema") != _SCHEMA:
        raise ValueError(f"unsupported schema: {doc.get('schema')!r}")
    if doc.get("validation_status") != "UNVALIDATED":
        raise ValueError("validation_status must be UNVALIDATED")
    entries = doc.get("entries")
    if not isinstance(entries, list) or len(entries) == 0:
        raise ValueError("entries must be a non-empty list")
    seen: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("each entry must be a mapping")
        if entry.get("sweep_status") == "NOT_QUALIFIED":
            raise ValueError("NOT_QUALIFIED frames must not appear in the report")
        engine = entry.get("engine")
        if not isinstance(engine, str) or not engine:
            raise ValueError("entry.engine must be a non-empty string")
        _validate_engine_identity(engine, entry, seen)
        seen.add(engine)
        _validate_traces(engine, entry)
        if engine == "myosuite":
            _validate_myosuite_provenance(entry)
        resid = _finite_number(
            entry.get("torque_residual_max"),
            f"{engine}: torque_residual_max must be a finite number",
        )
        if resid >= 1e-12:
            raise ValueError(f"{engine}: torque_residual_max must be below 1e-12")
        if resid < 0.0:
            raise ValueError(f"{engine}: torque_residual_max must be non-negative")
        _validate_frame_accounting(entry)
    missing = _REQUIRED_ENGINES - seen
    if missing:
        raise ValueError(f"missing engines in report: {sorted(missing)}")


def closed_loop_variance_block(
    curve: CocontractionVarianceCurve, *, fixture: str
) -> dict[str, Any]:
    """Serialise ``curve``'s first-outcome variance and its trade-off shape.

    Preconditions (``ValueError``): ``fixture`` is a non-empty string naming the
    loop the curve was propagated through; ``curve`` is not ``UNAVAILABLE``.
    Postcondition: the block is JSON-serialisable, ``UNVALIDATED``, and records
    the shape the numbers have -- a non-U curve is serialised truthfully and
    left for :func:`validate_closed_loop_variance` to reject.
    """
    if not isinstance(fixture, str) or not fixture.strip():
        raise ValueError("fixture must be a non-empty string")
    variance = curve.outcome_variance
    shape = curve.shape
    record = curve.variance
    if variance is None or shape is None:
        raise ValueError(f"variance curve is UNAVAILABLE: {record.reason}")
    return {
        "fixture": fixture,
        "levels": curve.sweep.levels.tolist(),
        "outcome_variance": variance.tolist(),
        "units": record.units,
        "allocation_dependence": record.allocation_dependence.value,
        "hypotheses": sorted(record.hypotheses),
        "shape": shape.value,
        "argmin_level": curve.argmin_level,
        "validation_status": "UNVALIDATED",
        "non_claims": NON_CLAIMS,
    }


def validate_closed_loop_variance(block: object) -> None:
    """Fail closed unless ``block`` is a qualified variance U-curve.

    Preconditions: ``block`` is a mapping (``TypeError``).
    Postcondition (``ValueError`` otherwise): the recorded shape equals
    :func:`classify_variance_shape` of the block's own numbers and is
    ``U_CURVE``; the record is ``FAMILY_DEPENDENT`` and declares both
    mechanisms; ``argmin_level`` is the level of minimum variance; the block
    stays ``UNVALIDATED``.
    """
    if not isinstance(block, dict):
        raise TypeError("closed-loop variance block must be a mapping")
    fixture = block.get("fixture")
    if not isinstance(fixture, str) or not fixture.strip():
        raise ValueError("closed-loop variance fixture must be a non-empty string")
    if block.get("validation_status") != "UNVALIDATED":
        raise ValueError("closed-loop variance validation_status must be UNVALIDATED")
    levels = _finite_list(block.get("levels"), "levels")
    variance = _finite_list(block.get("outcome_variance"), "outcome_variance")
    shape = classify_variance_shape(levels, variance)
    if block.get("shape") != shape.value:
        raise ValueError(
            f"recorded shape {block.get('shape')!r} disagrees with the numbers "
            f"({shape.value})"
        )
    if shape is not VarianceShape.U_CURVE:
        raise ValueError(f"variance trade-off must be a U_CURVE, got {shape.value}")
    if block.get("allocation_dependence") != "FAMILY_DEPENDENT":
        raise ValueError("a variance trade-off must be FAMILY_DEPENDENT")
    hypotheses = block.get("hypotheses")
    if (
        not isinstance(hypotheses, list)
        or not all(isinstance(h, str) for h in hypotheses)
        or not set(hypotheses) >= _VARIANCE_MECHANISMS
    ):
        raise ValueError(
            "a variance trade-off must declare both mechanisms "
            f"{sorted(_VARIANCE_MECHANISMS)}"
        )
    argmin = _finite_number(
        block.get("argmin_level"), "argmin_level must be a finite number"
    )
    if argmin != levels[int(np.argmin(variance))]:
        raise ValueError("argmin_level must be the level of minimum variance")


def _main(argv: Iterable[str] | None = None) -> int:
    _ = argv
    write_tradeoff_report()
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
