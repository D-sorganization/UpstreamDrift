"""SHOW-C3 / SHOW-C5 (#14559, #14561): the matched swing must fit its envelope.

The search clips every torque to the physiological envelope before it rolls out,
and it measures the trust region around the *unclipped* matched swing.  A fit
whose own efforts leave the envelope therefore starts the search on a different
swing than the one it claims to stay near.  Measured on the committed driver fit
(``driver_v2_bundle.npz`` on its embedded spec, 2026-12-23): eleven of the twelve
controlled joints exceed their capacity, the thoracic rotation by 12.8 times, and
the clipped start lands 3.67 rad from the fit against a 0.5 rad radius, with the
face at 102.7 deg instead of 18.2 deg.  The baseline-physical band reads the
unclipped rollout and cannot see that, so both entry points refuse it by name.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from src.shared.python.contracts import ContractViolationError
from src.shared.python.impact_optimization import full_body_ladder_run
from src.shared.python.impact_optimization.full_body_ladder import (
    BaselineBand,
    run_full_body_ladder,
)
from src.shared.python.impact_optimization.physiological_envelope import (
    PhysiologicalEnvelope,
)
from src.shared.python.impact_optimization.speed_continuation import LadderSpec
from src.shared.python.impact_optimization.trajectory_optimiser import OptimiserConfig
from src.shared.python.impact_optimization.trust_region_acceptance import (
    optimize_impact_targets_on_matched_swing,
)
from tests.unit.impact_optimization.test_full_body_ladder import _window
from tests.unit.impact_optimization.test_matched_swing_acceptance_14559 import (
    BASE,
    TIMES,
    _spec,
    matched_rollout,
)

pytestmark = pytest.mark.unit

NAMES = ("J0", "J1", "J2")


def _env(
    cap: tuple[float, float, float], assumed: tuple[str, ...] = ()
) -> PhysiologicalEnvelope:
    """Torque envelope over three joints; negative capacity is half the positive."""
    return PhysiologicalEnvelope(
        names=NAMES,
        tau_max_negative_nm=0.5 * np.array(cap),
        tau_max_positive_nm=np.array(cap),
        rom_deg=np.array([(-90.0, 90.0)] * 3),
        vel_max_deg_s=np.full(3, 1.0e4),
        assumed_torque_slots=assumed,
        assumed_velocity_slots=(),
    )


def test_peak_utilisation_is_the_per_joint_maximum_over_the_series() -> None:
    """Each joint reports its worst sample, in the direction of that sample."""
    env = _env((10.0, 20.0, 40.0))
    tau = np.array([[5.0, -5.0, 0.0], [-10.0, 10.0, 20.0], [1.0, 0.0, -30.0]])
    # J0: -10 against the 5 N m negative capacity; J2: -30 against 20 N m.
    np.testing.assert_allclose(env.peak_utilisation(tau), [2.0, 0.5, 1.5])


@pytest.mark.parametrize("bad", [np.zeros(3), np.zeros((2, 4)), np.zeros((0, 3))])
def test_peak_utilisation_needs_a_non_empty_series_of_the_right_width(bad) -> None:
    """A single row, a wrong width or an empty series is refused."""
    with pytest.raises(ContractViolationError):
        _env((10.0, 20.0, 40.0)).peak_utilisation(bad)


def test_a_series_inside_the_envelope_passes_up_to_the_limit_itself() -> None:
    """Exactly at capacity is inside: the solver's own postcondition allows it."""
    env = _env((10.0, 20.0, 40.0))
    env.require_inside(np.array([[10.0, -10.0, 40.0], [-5.0, 20.0, -20.0]]), "fit")


def test_a_series_outside_names_every_joint_its_ratio_and_its_source() -> None:
    """The refusal says which joints, by how much, and which caps are assumed."""
    env = _env((10.0, 20.0, 40.0), assumed=("J2",))
    tau = np.array([[25.0, 5.0, 0.0], [0.0, 5.0, -30.0]])
    with pytest.raises(ContractViolationError) as err:
        env.require_inside(tau, "matched swing")
    text = str(err.value)
    assert "matched swing" in text
    assert "J0 2.50x" in text
    assert "J2 1.50x (assumed capacity)" in text
    assert "J1" not in text
    assert text.index("J0") < text.index("J2"), "worst joint first"


def test_the_ladder_refuses_a_fit_whose_efforts_leave_the_envelope() -> None:
    """A physical-looking baseline is still refused when its efforts do not fit."""
    with pytest.raises(ContractViolationError, match=r"J0 2\.00x"):
        run_full_body_ladder(
            _window(),  # J0 carries 1 N m throughout; speed is inside the band
            ("J0", "J1"),
            _env((0.5, 50.0, 50.0)),
            band=BaselineBand(),
            trust_radius=5.0,
            config=OptimiserConfig(n_knots=2, max_iterations=1),
            ladder=LadderSpec(100.0, 105.0, 5.0),
        )


def test_the_acceptance_run_refuses_it_before_any_search() -> None:
    """The matched-model verdict is never scored from a clipped start."""
    calls: list[int] = []

    def counted(tau: np.ndarray):
        calls.append(1)
        return matched_rollout(tau)

    peak = float(np.max(BASE[:, 0]))
    cap = np.array([peak / 4.0, 5000.0, 5000.0])
    env = PhysiologicalEnvelope(
        names=NAMES,
        tau_max_negative_nm=cap.copy(),
        tau_max_positive_nm=cap.copy(),
        rom_deg=np.tile([-np.inf, np.inf], (3, 1)),
        vel_max_deg_s=np.full(3, 2000.0),
        assumed_torque_slots=(),
        assumed_velocity_slots=(),
    )
    with pytest.raises(ContractViolationError, match=r"J0 4\.00x"):
        optimize_impact_targets_on_matched_swing(
            counted, BASE, TIMES, _spec(envelope=env)
        )
    assert not calls, "refused before the first rollout"


class _Bundle:
    """The one bundle attribute ``run_spec`` reads."""

    spec_bytes = b'{"schema_version": "full-body-v2", "name": "own"}'


def test_the_run_defaults_to_the_spec_the_bundle_embeds() -> None:
    """Recorded efforts are replayed on the plant they were recorded on."""
    chosen, receipt = full_body_ladder_run.run_spec(None, _Bundle())
    assert chosen == _Bundle.spec_bytes
    assert receipt["spec_matches_bundle"] is True
    assert receipt["spec_sha256"] == receipt["bundle_spec_sha256"]
    assert receipt["spec_sha256"] == hashlib.sha256(_Bundle.spec_bytes).hexdigest()


def test_another_spec_is_a_diagnostic_the_receipt_never_hides(tmp_path, caplog) -> None:
    """An explicit spec is honoured, logged and recorded as not the bundle's."""
    other = tmp_path / "other.json"
    other.write_bytes(b'{"schema_version": "full-body-v2", "name": "other"}')
    with caplog.at_level("WARNING"):
        chosen, receipt = full_body_ladder_run.run_spec(other, _Bundle())
    assert chosen == other.read_bytes()
    assert receipt["spec_matches_bundle"] is False
    assert receipt["spec_sha256"] != receipt["bundle_spec_sha256"]
    assert "not recorded on" in caplog.text


def test_the_same_bytes_by_path_still_match(tmp_path) -> None:
    """Identity is by content, not by where the spec was read from."""
    same = tmp_path / "same.json"
    same.write_bytes(_Bundle.spec_bytes)
    assert full_body_ladder_run.run_spec(same, _Bundle())[1]["spec_matches_bundle"]


def test_a_bundle_without_a_spec_is_refused() -> None:
    """No embedded spec means no matched model to run on."""

    class _Empty:
        spec_bytes = b""

    with pytest.raises(ContractViolationError, match="embeds no spec"):
        full_body_ladder_run.run_spec(None, _Empty())


def test_the_committed_driver_fit_is_refused_by_name() -> None:
    """The blocker of #14559 acceptance line 1, pinned on the committed fit.

    Over the 100 ms search window before the recorded impact, the fit's efforts
    exceed the capacity of eleven of the twelve controlled joints.  When a fit
    inside the envelope replaces this bundle, this test fails and is rewritten
    to assert that the fit is accepted.
    """
    from src.shared.python.impact_optimization.full_body_rollout import (
        envelope_subset,
    )
    from src.shared.python.impact_optimization.impact_sample import (
        recorded_impact_frame,
    )
    from src.shared.python.impact_optimization.physiological_envelope import (
        DEFAULT_LIMITS_PATH,
        load_limits,
    )
    from src.shared.python.loop_nullspace.capacity import CapacitySubject
    from src.shared.python.motion_matching.same_input.bundle import InputBundle

    path = full_body_ladder_run.BUNDLE
    bundle = InputBundle.load(path)
    order = tuple(bundle.coordinate_order)
    joints = full_body_ladder_run.select_controlled(order)
    env = envelope_subset(
        PhysiologicalEnvelope.from_spec(
            json.loads(bundle.spec_bytes),
            CapacitySubject(mass_kg=78.0, stature_m=1.71),
            load_limits(DEFAULT_LIMITS_PATH),
        ),
        joints,
    )
    start = full_body_ladder_run.WINDOW_START
    stop = recorded_impact_frame(path.parent / "receipt.json")
    cols = [order.index(j) for j in joints]
    efforts = np.asarray(bundle.efforts, dtype=float)[start:stop][:, cols]

    peak = dict(zip(joints, env.peak_utilisation(efforts), strict=True))
    assert sorted(j for j, u in peak.items() if u <= 1.0) == ["NeckInputZ"]
    assert peak["thoracic_axial_rotation"] == pytest.approx(12.77, abs=0.01)
    assert peak["LWInputX"] == pytest.approx(42.32, abs=0.01)
    with pytest.raises(ContractViolationError, match="LWInputX 42.32x"):
        env.require_inside(efforts)
