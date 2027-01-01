"""Paired ID polynomial trial and fail-closed adoption (#18051)."""

from pathlib import Path

import numpy as np
import pytest

from scripts import benchmark_id_warm_start as trial

pytestmark = pytest.mark.unit
BUNDLE = Path(__file__).resolve().parents[3] / Path(
    "docs/development/full_body_models/evidence/trunk_visuals/driver_v2_bundle.npz"
)


def _shot(**fields):
    return {
        **dict.fromkeys(trial.audit.LIMITS, 0.0),
        "failed": [],
        "reached_impact": True,
        "diverged": False,
        "rom_ok": True,
        "torque_clipped": False,
        "completed_steps": 8,
        "expected_steps": 8,
        **fields,
    }


def test_gate_is_strict_and_absent_grf_stays_unverified():
    shot = _shot(grf_bw="unverified")
    assert trial._passes(shot, False)
    assert not trial._passes(shot, True)
    for changes in (
        {"rom_ok": False},
        {"torque_clipped": True},
        {"failed": ["rom"]},
        {"completed_steps": 7},
        {"diverged": True},
        {"speed_fraction": 0.031},
        {"path_m": np.nan},
        {"negative_margin_m": "unverified"},
    ):
        assert not trial._passes(shot | changes, False)


def test_adoption_needs_independent_paired_complete_evidence():
    pair = {"warm": {"hit": 2, "calls": 2}, "cold": {"hit": 4, "calls": 4}}

    def case(key):
        return {"target_sha256": key, "runs": [dict(pair, seed=i) for i in range(3)]}

    cases = {"tour": case("a"), "client": case("b")}
    assert trial._adopt(cases, 5)
    assert not trial._adopt({"tour": cases["tour"]}, 5)
    assert not trial._adopt(dict(cases, client=case("a")), 5)
    row = cases["client"]["runs"][-1]
    for calls, hit, ok in [(3, 3, False), (4, None, False), (5, None, True)]:
        row["cold"] = {"calls": calls, "hit": hit}
        assert trial._adopt(cases, 5) is ok
    row["warm"] = {"hit": None, "calls": 5}
    assert not trial._adopt(cases, 5)
    row.update(pair, seed=0)
    assert not trial._adopt(cases, 5)
    cases["client"]["runs"].pop()
    assert not trial._adopt(cases, 5)


def test_counts_every_probe_and_stops_at_first_success():
    attempts = []

    def evaluate(theta):
        attempts.append(theta.copy())
        return _shot(path_m=0.2 + theta[0] ** 2)

    x = np.ones(7)
    result = trial._search(x, np.array([0]), (-2 * x, 2 * x), 3, evaluate, False)
    assert len(attempts) == result["calls"] == 3
    assert result["hit"] is None
    assert all(np.all(t[1:] == 1) for t in attempts)
    win = trial._search(x, np.array([0]), (-2 * x, 2 * x), 3, lambda t: _shot(), False)
    assert win["hit"] == win["calls"] == 1


def test_native_short_trial_is_diagnostic():
    case = trial.Case(BUNDLE, 8)
    with pytest.raises(ValueError, match="budget"):
        trial.run_trial(case, 0)
    report = trial._worker(case, 0, 3)
    assert report["raw_id"]["grf_bw"] == "unverified"
    assert report["tracking"]["completed_steps"] == 8
    assert report["pd_rms_nm"] > 0 and report["balance_rms_nm"] > 0
    assert 0 <= report["basis_fit_rms_nm"] <= report["bounded_fit_rms_nm"]
    for key in ("cold", "warm"):
        arm = report[key]
        assert arm["hit"] is None and 1 <= arm["calls"] <= 3
        assert arm["best"]["expected_steps"] == 8
        assert arm["best"]["grf_bw"] == "unverified"


def test_rejects_duplicate_swing_even_with_different_impact(monkeypatch):
    def no_launch(*args):
        pytest.fail("Duplicate evidence must fail before spawning any workers")

    monkeypatch.setattr(trial.multiprocessing, "get_context", no_launch)
    with pytest.raises(ValueError, match="distinct"):
        trial.run_trial(trial.Case(BUNDLE, 8), 3, trial.Case(BUNDLE, 9))


def test_measurement_must_include_both_endpoints(tmp_path):
    path = tmp_path / "force.npy"
    np.save(path, np.zeros((8, 3)))
    with pytest.raises(ValueError, match="grid"):
        trial._measurement(path, (9, 3))
    np.save(path, np.zeros((9, 3)))
    assert trial._measurement(path, (9, 3)).shape == (9, 3)
