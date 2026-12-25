"""NSX-94 (#12723): committed cross-engine co-contraction trade-off report.

The evidence file is produced offline when MuJoCo and OpenSim are available;
default CI validates the schema and harness invariants without those engines.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from src.shared.python.loop_nullspace.nsx94_tradeoff_report import (
    DEFAULT_EVIDENCE_PATH,
    build_tradeoff_report,
    load_tradeoff_report,
    validate_tradeoff_report,
)

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]


def test_nsx94_cocontraction_tradeoff_reported_for_muscle_engines() -> None:
    """Acceptance: MyoSuite and OpenSim trade-off curves in the evidence bundle."""
    assert DEFAULT_EVIDENCE_PATH.is_file(), (
        f"missing evidence artifact: {DEFAULT_EVIDENCE_PATH.relative_to(ROOT)}"
    )
    doc = load_tradeoff_report()
    validate_tradeoff_report(doc)
    engines = {entry["engine"] for entry in doc["entries"]}
    assert engines == {"opensim", "myosuite"}
    assert doc["validation_status"] == "UNVALIDATED"
    for entry in doc["entries"]:
        assert entry["sweep_status"] == "COMPUTED"
        assert len(entry["levels"]) >= 3
        noise = np.asarray(entry["joint_torque_noise_variance_N2m2"], dtype=np.float64)
        stiffness = np.asarray(
            entry["joint_stiffness_trace_Nm_per_rad"], dtype=np.float64
        )
        assert noise.shape == stiffness.shape == (len(entry["levels"]),)
        assert np.all(np.isfinite(noise)) and np.all(np.isfinite(stiffness))
        assert entry["noise_monotone_increasing"]
        assert entry["stiffness_monotone_increasing"]
        assert float(entry["torque_residual_max"]) < 1e-12


def test_harness_rejects_missing_engine() -> None:
    doc = load_tradeoff_report()
    bad = copy.deepcopy(doc)
    bad["entries"] = [e for e in bad["entries"] if e["engine"] != "myosuite"]
    with pytest.raises(ValueError, match="myosuite"):
        validate_tradeoff_report(bad)


def test_harness_rejects_not_qualified_entries() -> None:
    doc = load_tradeoff_report()
    bad = copy.deepcopy(doc)
    bad["entries"].append(
        {
            "engine": "fixture",
            "sweep_status": "NOT_QUALIFIED",
            "levels": [0.0, 1.0, 2.0],
            "joint_torque_noise_variance_N2m2": [1.0, 2.0, 3.0],
            "joint_stiffness_trace_Nm_per_rad": [1.0, 2.0, 3.0],
        }
    )
    with pytest.raises(ValueError, match="NOT_QUALIFIED"):
        validate_tradeoff_report(bad)


def test_harness_rejects_non_monotone_trace() -> None:
    doc = load_tradeoff_report()
    bad = copy.deepcopy(doc)
    bad["entries"][0]["noise_monotone_increasing"] = False
    with pytest.raises(ValueError, match="monotone"):
        validate_tradeoff_report(bad)


@pytest.mark.requires_opensim
def test_regenerated_opensim_entry_matches_schema() -> None:
    from tests.helpers.opensim_support import require_opensim

    require_opensim()
    doc = build_tradeoff_report(engines=("opensim",))
    assert len(doc["entries"]) == 1
    validate_tradeoff_report(
        {
            **doc,
            "entries": doc["entries"]
            + [
                e
                for e in load_tradeoff_report()["entries"]
                if e["engine"] == "myosuite"
            ],
        }
    )


@pytest.mark.requires_mujoco
def test_regenerated_myosuite_entry_matches_schema() -> None:
    pytest.importorskip("mujoco")
    doc = build_tradeoff_report(engines=("myosuite",))
    assert len(doc["entries"]) == 1
    validate_tradeoff_report(
        {
            **doc,
            "entries": doc["entries"]
            + [
                e for e in load_tradeoff_report()["entries"] if e["engine"] == "opensim"
            ],
        }
    )


_PINNED_FIXTURE = "pinned-myoelbow-1dof6muscles"


def _myosuite_entry(doc: dict) -> dict:
    return next(e for e in doc["entries"] if e["engine"] == "myosuite")


_OPENSIM_FIXTURE = "constructed-millard-elbow"


def _opensim_entry(doc: dict) -> dict:
    return next(e for e in doc["entries"] if e["engine"] == "opensim")


def test_opensim_entry_is_the_declared_constructed_millard_elbow() -> None:
    """R11: the committed ``opensim`` row names the model the producer builds."""
    entry = _opensim_entry(load_tradeoff_report())
    assert entry["fixture"] == _OPENSIM_FIXTURE


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("fixture", "rajagopal-2015"),
        ("fixture", None),
    ],
)
def test_harness_rejects_an_opensim_row_from_another_fixture(
    field: str, value: object
) -> None:
    """A stand-in model never satisfies the ``opensim`` row either."""
    bad = copy.deepcopy(load_tradeoff_report())
    _opensim_entry(bad)[field] = value
    with pytest.raises(ValueError, match=_OPENSIM_FIXTURE):
        validate_tradeoff_report(bad)


def test_harness_rejects_an_unknown_engine_row() -> None:
    """An engine the validator has no declared fixture for cannot be reported."""
    bad = copy.deepcopy(load_tradeoff_report())
    stand_in = copy.deepcopy(_opensim_entry(bad))
    stand_in["engine"] = "mujoco_muscle_stand_in"
    bad["entries"].append(stand_in)
    with pytest.raises(ValueError, match="unknown engine"):
        validate_tradeoff_report(bad)


def test_harness_rejects_a_duplicated_engine_row() -> None:
    """One row per engine: a second ``opensim`` row is refused, not merged."""
    bad = copy.deepcopy(load_tradeoff_report())
    bad["entries"].append(copy.deepcopy(_opensim_entry(bad)))
    with pytest.raises(ValueError, match="more than once"):
        validate_tradeoff_report(bad)


def test_myosuite_entry_comes_from_the_pinned_myosuite_model() -> None:
    """R11: the committed ``myosuite`` row is the pinned MyoSuite elbow."""
    entry = _myosuite_entry(load_tradeoff_report())
    assert entry["fixture"] == _PINNED_FIXTURE
    sha = entry["model_sha256"]
    assert isinstance(sha, str) and len(sha) == 64
    int(sha, 16)
    assert isinstance(entry["engine_version"], str) and entry["engine_version"]


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("fixture", "mjcf-antagonist-elbow", "declared"),
        ("model_sha256", "not-a-hash", "model_sha256"),
        ("engine_version", "", "engine_version"),
    ],
)
def test_harness_rejects_a_myosuite_stand_in(
    field: str, value: str, match: str
) -> None:
    """A hand-written MJCF stand-in never satisfies the ``myosuite`` row."""
    bad = copy.deepcopy(load_tradeoff_report())
    _myosuite_entry(bad)[field] = value
    with pytest.raises(ValueError, match=match):
        validate_tradeoff_report(bad)


def test_producer_fails_closed_without_the_pinned_model(tmp_path: Path) -> None:
    """No silent fallback: a missing ``myo_sim`` checkout raises."""
    pytest.importorskip("mujoco")
    from src.shared.python.loop_nullspace import nsx94_tradeoff_report as report

    with pytest.raises(FileNotFoundError, match="myo_sim"):
        report.myosuite_elbow_model_path(tmp_path)


# Net torques exercised on the pinned elbow by #13717: 2 and 5 N m are
# COMPUTED, 200 N m leaves the muscles with a reserve carrying the load.
_MYOSUITE_FRAMES_NM = (2.0, 5.0, 200.0)
_NOT_QUALIFIED_TORQUE_NM = 200.0


def _accounting(doc: dict, engine: str) -> list[dict]:
    return next(e for e in doc["entries"] if e["engine"] == engine)["frame_accounting"]


def test_frame_accounting_flags_not_qualified_frames() -> None:
    """Acceptance: every engine carries qualified/NOT_QUALIFIED frame accounting."""
    doc = load_tradeoff_report()
    for entry in doc["entries"]:
        rows = entry["frame_accounting"]
        assert rows
        statuses = {row["status"] for row in rows}
        assert statuses <= {"COMPUTED", "NOT_QUALIFIED"}
        computed = [
            row["net_torque_N_m"] for row in rows if row["status"] == "COMPUTED"
        ]
        assert entry["net_torque_N_m"] in computed
    myosuite = _accounting(doc, "myosuite")
    assert [row["net_torque_N_m"] for row in myosuite] == list(_MYOSUITE_FRAMES_NM)
    flagged = myosuite[-1]
    assert flagged["net_torque_N_m"] == _NOT_QUALIFIED_TORQUE_NM
    assert flagged["status"] == "NOT_QUALIFIED"
    assert flagged["reasons"]


@pytest.mark.requires_mujoco
def test_regenerated_myosuite_accounting_covers_the_13717_frames() -> None:
    """The producer sweeps the three #13717 frames, not only the reported one."""
    pytest.importorskip("mujoco")
    entry = build_tradeoff_report(engines=("myosuite",))["entries"][0]
    rows = entry["frame_accounting"]
    assert [row["net_torque_N_m"] for row in rows] == list(_MYOSUITE_FRAMES_NM)
    assert [row["status"] for row in rows] == [
        "COMPUTED",
        "COMPUTED",
        "NOT_QUALIFIED",
    ]
    assert rows[-1]["reasons"]
    assert entry["net_torque_N_m"] == 5.0
    committed = load_tradeoff_report()["entries"]
    validate_tradeoff_report(
        {
            **load_tradeoff_report(),
            "entries": [entry] + [e for e in committed if e["engine"] != "myosuite"],
        }
    )


def test_harness_rejects_entry_without_frame_accounting() -> None:
    bad = copy.deepcopy(load_tradeoff_report())
    _myosuite_entry(bad).pop("frame_accounting", None)
    with pytest.raises(ValueError, match="frame_accounting"):
        validate_tradeoff_report(bad)


def test_harness_rejects_accounting_that_omits_the_reported_frame() -> None:
    bad = copy.deepcopy(load_tradeoff_report())
    _myosuite_entry(bad)["frame_accounting"] = [
        {"net_torque_N_m": 7.0, "status": "COMPUTED", "reasons": []}
    ]
    with pytest.raises(ValueError, match="reported net_torque_N_m"):
        validate_tradeoff_report(bad)


def test_harness_rejects_not_qualified_frame_without_reasons() -> None:
    bad = copy.deepcopy(load_tradeoff_report())
    _myosuite_entry(bad)["frame_accounting"][-1]["reasons"] = []
    with pytest.raises(ValueError, match="reasons"):
        validate_tradeoff_report(bad)


def test_harness_rejects_accounting_that_drops_a_swept_frame() -> None:
    """Deliverable 4: the NOT_QUALIFIED frame cannot be dropped from the evidence."""
    bad = copy.deepcopy(load_tradeoff_report())
    entry = _myosuite_entry(bad)
    entry["frame_accounting"] = [
        row
        for row in entry["frame_accounting"]
        if row["net_torque_N_m"] != _NOT_QUALIFIED_TORQUE_NM
    ]
    with pytest.raises(ValueError, match="frame_accounting"):
        validate_tradeoff_report(bad)


def test_harness_rejects_accounting_for_a_frame_never_swept() -> None:
    """A row for a frame the engine did not sweep is not evidence either."""
    bad = copy.deepcopy(load_tradeoff_report())
    _myosuite_entry(bad)["frame_accounting"].append(
        {"net_torque_N_m": 9.0, "status": "COMPUTED", "reasons": []}
    )
    with pytest.raises(ValueError, match="frame_accounting"):
        validate_tradeoff_report(bad)


def test_harness_rejects_relabelling_a_reserve_carried_frame_as_computed() -> None:
    """Deliverable 4: the flagged frame cannot be laundered into ``COMPUTED``."""
    bad = copy.deepcopy(load_tradeoff_report())
    row = _myosuite_entry(bad)["frame_accounting"][-1]
    assert row["net_torque_N_m"] == _NOT_QUALIFIED_TORQUE_NM
    row["status"] = "COMPUTED"
    row["reasons"] = []
    with pytest.raises(ValueError, match="declared NOT_QUALIFIED"):
        validate_tradeoff_report(bad)


def test_harness_rejects_relabelling_a_computed_frame_as_not_qualified() -> None:
    """The same contract refuses a fabricated flag on a frame that did close."""
    bad = copy.deepcopy(load_tradeoff_report())
    row = _myosuite_entry(bad)["frame_accounting"][0]
    assert row["net_torque_N_m"] == 2.0
    row["status"] = "NOT_QUALIFIED"
    row["reasons"] = ["fabricated"]
    with pytest.raises(ValueError, match="declared COMPUTED"):
        validate_tradeoff_report(bad)


def test_declared_frame_statuses_describe_the_committed_artifact() -> None:
    """The reviewed declaration and the committed evidence cannot drift apart."""
    from src.shared.python.loop_nullspace import nsx94_tradeoff_report as report

    doc = load_tradeoff_report()
    for engine, declared in report._ENGINE_ACCOUNTING.items():
        rows = _accounting(doc, engine)
        assert [(row["net_torque_N_m"], row["status"]) for row in rows] == [
            (frame.torque_nm, frame.status) for frame in declared
        ]


def test_producer_rejects_a_sweep_that_disagrees_with_the_declaration() -> None:
    """A model that no longer yields the declared status stops the producer."""
    from src.shared.python.loop_nullspace import nsx94_tradeoff_report as report

    rows = [
        {
            "net_torque_N_m": _NOT_QUALIFIED_TORQUE_NM,
            "status": "COMPUTED",
            "reasons": [],
        }
    ]
    with pytest.raises(ValueError, match="declared NOT_QUALIFIED"):
        report._require_declared_frame_statuses("myosuite", rows)


# An int this large has no float image: ``float(10**400)`` raises OverflowError.
_UNREPRESENTABLE_TORQUE = 10**400


def test_harness_rejects_an_accounting_row_torque_beyond_float_range() -> None:
    """A hostile row torque fails closed with ``ValueError``, not OverflowError."""
    bad = copy.deepcopy(load_tradeoff_report())
    _myosuite_entry(bad)["frame_accounting"][0]["net_torque_N_m"] = (
        _UNREPRESENTABLE_TORQUE
    )
    with pytest.raises(ValueError, match="net_torque_N_m"):
        validate_tradeoff_report(bad)


def test_harness_rejects_a_reported_torque_beyond_float_range() -> None:
    """The entry's own net torque fails closed even when it cannot be a float."""
    bad = copy.deepcopy(load_tradeoff_report())
    _myosuite_entry(bad)["net_torque_N_m"] = _UNREPRESENTABLE_TORQUE
    with pytest.raises(ValueError, match="net_torque_N_m"):
        validate_tradeoff_report(bad)


def test_harness_rejects_a_non_string_accounting_status() -> None:
    """An unhashable status fails closed instead of raising TypeError."""
    bad = copy.deepcopy(load_tradeoff_report())
    _myosuite_entry(bad)["frame_accounting"][0]["status"] = ["x"]
    with pytest.raises(ValueError, match="status"):
        validate_tradeoff_report(bad)


def test_producer_rejects_a_non_real_frame_torque() -> None:
    """The producer's documented ``ValueError`` covers non-numbers too."""
    from src.shared.python.loop_nullspace import nsx94_tradeoff_report as report
    from tests.unit.loop_nullspace._muscle_fixtures import pair_frame

    with pytest.raises(ValueError, match="net torque"):
        report._frame_accounting(pair_frame(), cast(list[float], ["x"]))


def test_producer_rejects_a_frame_torque_beyond_float_range() -> None:
    """The producer rejects a torque int too large to be a float torque."""
    from src.shared.python.loop_nullspace import nsx94_tradeoff_report as report
    from tests.unit.loop_nullspace._muscle_fixtures import pair_frame

    with pytest.raises(ValueError, match="net torque"):
        report._frame_accounting(pair_frame(), [_UNREPRESENTABLE_TORQUE])


_NOISE = "joint_torque_noise_variance_N2m2"
_STIFFNESS = "joint_stiffness_trace_Nm_per_rad"


@pytest.mark.parametrize("engine", ["opensim", "myosuite"])
@pytest.mark.parametrize("trace", ["levels", _NOISE, _STIFFNESS])
def test_harness_rederives_monotonicity_from_the_numbers(
    engine: str, trace: str
) -> None:
    """A falling trace is refused even while its ``*_monotone`` flag says True."""
    bad = copy.deepcopy(load_tradeoff_report())
    entry = next(e for e in bad["entries"] if e["engine"] == engine)
    entry[trace].reverse()
    with pytest.raises(ValueError, match=f"{engine}: {trace} must be strictly"):
        validate_tradeoff_report(bad)


@pytest.mark.parametrize("trace", ["levels", _NOISE, _STIFFNESS])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), "x", True, None])
def test_harness_rejects_a_non_finite_trace_value(trace: str, value: object) -> None:
    bad = copy.deepcopy(load_tradeoff_report())
    _myosuite_entry(bad)[trace][-1] = value
    with pytest.raises(ValueError, match=f"myosuite: {trace} must hold finite"):
        validate_tradeoff_report(bad)


def test_harness_rejects_a_negative_noise_variance() -> None:
    bad = copy.deepcopy(load_tradeoff_report())
    _myosuite_entry(bad)[_NOISE][0] = -1.0
    with pytest.raises(ValueError, match=f"myosuite: {_NOISE} must be non-negative"):
        validate_tradeoff_report(bad)


def test_harness_rejects_a_negative_torque_residual() -> None:
    """The residual is a maximum of magnitudes, so a negative one is not evidence."""
    bad = copy.deepcopy(load_tradeoff_report())
    _myosuite_entry(bad)["torque_residual_max"] = -1.0
    with pytest.raises(ValueError, match="torque_residual_max must be non-negative"):
        validate_tradeoff_report(bad)
