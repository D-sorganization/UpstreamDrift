"""Unit tests for shared null-space body strategies and observability (#15787).

Each assertion is written to be falsifiable: reported audit quantities are
recomputed in the test through an independent path (pseudo-inverse projector,
explicit row-space leak), and every gate branch is driven with an input that
makes it fire.
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

from src.shared.python.motion_matching.club_only.canonical_v2_nullspace import (
    CandidateGateEvaluator,
    JointObservabilityReport,
    NullspaceStrategyReport,
    SharedJacobianSpec,
    StrategyConfig,
    _obs_from_analysis,
    compute_joint_observability,
    generate_and_qualify_nullspace_strategies,
    independent_null_projector_diag,
    is_trunk_coordinate,
    shared_constraint_residual,
)
from src.shared.python.motion_matching.club_only import canonical_v2_nullspace
from src.shared.python.motion_matching.club_only.nullspace_proposals import (
    NullSpaceAnalysis,
    analyze_grip_jacobian_nullspace,
)
from src.shared.python.motion_matching.full_body_v2 import V2_TRUNK
from src.shared.python.motion_matching.full_body_v2 import (
    is_trunk_coordinate as authority_is_trunk,
)
from src.shared.python.optimization.admission import PREREGISTERED_TOLERANCES

pytestmark = pytest.mark.unit
#: Trunk coordinates carry the ``V2_TRUNK`` names so WP4 and WP6 agree.
JOINTS = (
    "lumbar_flexion",
    "thoracic_flexion",
    "shoulder_elev",
    "elbow_flex",
    "wrist_ulnar",
    "left_ankle",
    "right_ankle",
    "club_shaft",
)
#: Preregistered whole-swing joint RMS budget (admission.py, #15808).
BUDGET = float(PREREGISTERED_TOLERANCES["replay_joint_rms_rad"])

#: Tuning knobs that now travel to the entry point inside StrategyConfig.
_CFG_KEYS = frozenset(
    {"amplitudes", "constraint_tol", "allow_singular", "amplitude_budget_rad"}
)


def _gen(**kw: object) -> NullspaceStrategyReport:
    """Call the entry point, grouping its tuning knobs into a validated config."""
    cfg = {k: kw.pop(k) for k in tuple(_CFG_KEYS) if k in kw}
    return generate_and_qualify_nullspace_strategies(config=StrategyConfig(**cfg), **kw)


class _StubGate:
    """Stub CandidateGateEvaluator enforcing tracking/dynamics/replay rules."""

    def __init__(
        self, *, reject_strategy: str | None = None, max_norm: float | None = None
    ) -> None:
        """Configure optional strategy or norm rejection rules."""
        self.reject_strategy, self.max_norm = reject_strategy, max_norm

    def evaluate(
        self, q_cand: NDArray[np.float64], dq: NDArray[np.float64], strategy: str
    ) -> tuple[bool, tuple[str, ...]]:
        """Evaluate tracking, dynamics, and replay gates."""
        _ = q_cand
        reasons: list[str] = []
        if self.reject_strategy is not None and strategy == self.reject_strategy:
            reasons.append("replay_gate_failed")
        if self.max_norm is not None and float(np.linalg.norm(dq)) > self.max_norm:
            reasons.append("dynamics_torque_limit_exceeded")
        return (False, tuple(reasons)) if reasons else (True, ())


def _spec() -> SharedJacobianSpec:
    """Construct club, grip, and active-foot Jacobians leaving torso/arm freedom."""
    jc = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]])
    jg = np.array([[0.5, 0.0, 0.4, 0.3, 0.2, 0.0, 0.0, -0.5]])
    jf = np.array([[0, 0, 0, 0, 0, 1.0, 0, 0], [0, 0, 0, 0, 0, 0, 1.0, 0]])
    return SharedJacobianSpec(jc, jg, jf, JOINTS)


def _scaled_spec(factor: float) -> SharedJacobianSpec:
    """Return ``_spec()``'s constraint geometry expressed in other Jacobian units.

    Scaling every block by ``factor`` leaves ``ker(J)`` and the singular vectors
    untouched, so only an absolute residual would move with it.
    """
    spec = _spec()
    return SharedJacobianSpec(
        spec.j_club * factor, spec.j_grip * factor, spec.j_foot * factor, JOINTS
    )


def _row_space_direction(spec: SharedJacobianSpec) -> NDArray[np.float64]:
    """Return a unit vector with a guaranteed non-zero row-space component."""
    j = spec.stacked()
    _u, sv, vh = np.linalg.svd(j, full_matrices=False)
    assert float(sv[0]) > 0.0
    return np.asarray(vh[0, :], dtype=np.float64)


def test_trunk_definition_matches_the_shared_v2_authority() -> None:
    """WP6 classifies trunk DOFs from V2_TRUNK, not a private substring list."""
    assert is_trunk_coordinate("lumbar_flexion")
    assert is_trunk_coordinate("thoracic_axial_rotation")
    for coord in V2_TRUNK.coordinates:
        assert is_trunk_coordinate(coord), coord
    for other in ("pelvis_tilt", "chest_rot", "spine_bend", "trunk_flex", "hip_flex"):
        assert not is_trunk_coordinate(other), other
    spec = _spec()
    assert spec.trunk_indices() == (0, 1)


def test_trunk_rule_is_the_shared_authority_not_a_wp6_copy() -> None:
    """WP6 must reuse ``full_body_v2``'s predicate, not re-declare one (#15888-5).

    Two independent copies of the trunk rule is how WP4 and WP6 came to classify
    different DOFs as trunk; identity with the authority module is what stops
    them drifting apart again, and it is what the change fragment claims.
    """
    assert canonical_v2_nullspace.is_trunk_coordinate is authority_is_trunk
    for name, want in (
        ("lumbar_flexion", True),
        ("THORACIC_AXIAL_ROTATION", True),
        ("pelvis_tilt", False),
        ("chest_rot", False),
        ("spine_bend", False),
        ("trunk_flex", False),
    ):
        assert authority_is_trunk(name) is want, name


def test_kernel_offsets_report_a_recomputed_relative_residual() -> None:
    """Every generated offset lies in ker(J) and its residual is reproducible."""
    spec, q0 = _spec(), np.zeros(len(JOINTS))
    j_shared, gate = spec.stacked(), _StubGate()
    assert isinstance(gate, CandidateGateEvaluator)
    amps = (-0.03, -0.01, 0.01, 0.03)
    rep = _gen(spec=spec, q_nominal=q0, gate_evaluator=gate, amplitudes=amps)
    assert isinstance(rep, NullspaceStrategyReport) and rep.candidates
    assert not rep.is_singular
    for c in rep.candidates:
        res = shared_constraint_residual(j_shared, c.delta_q)
        assert c.constraint_residual_norm == pytest.approx(res, abs=1e-12)
        assert res <= rep.constraint_tol
        assert float(np.linalg.norm(j_shared @ c.delta_q)) <= 1.0e-12


def test_constraint_gate_is_live_for_an_out_of_kernel_direction() -> None:
    """A seeded direction outside ker(J) fires the tolerance branch (#15888-1)."""
    spec, q0 = _spec(), np.zeros(len(JOINTS))
    bad = _row_space_direction(spec)
    rep = _gen(
        spec=spec,
        q_nominal=q0,
        gate_evaluator=_StubGate(),
        amplitudes=(-0.02, 0.02),
        strategy_directions={"torso_led": bad},
    )
    torso = [c for c in rep.candidates if c.strategy == "torso_led"]
    assert torso and all(not c.passed for c in torso)
    assert all(
        "shared_constraint_tolerance_exceeded" in c.rejection_reasons for c in torso
    )
    assert all(c.constraint_residual_norm > rep.constraint_tol for c in torso)
    te = rep.envelopes["torso_led"]
    assert te.passing_count == 0 and te.max_delta_q is None
    arm = [c for c in rep.passing_candidates if c.strategy == "arm_wrist_led"]
    assert arm, "the unseeded strategy must still qualify"


def test_constraint_residual_is_relative_not_an_absolute_figure() -> None:
    """The reported residual is unit-free, so it cannot drift with the Jacobian scale (#15888-1).

    A kernel offset drives both ``‖J·dq‖`` and the relative leak
    ``‖J·dq‖ / (‖J‖₂·‖dq‖)`` to floating-point rounding (~1e-17), so kernel
    candidates alone cannot tell the repaired measure from the original
    construction-forced one — they agree to well inside any float tolerance. A
    seeded pure row-space direction separates them: its relative leak is exactly
    ``1.0`` in every unit system, whereas an absolute figure would follow
    ``‖J‖₂·‖dq‖`` and move by the scale factor.
    """
    q0 = np.zeros(len(JOINTS))
    for factor in (1.0, 1.0e6, 1.0e-6):
        spec = _scaled_spec(factor)
        bad = _row_space_direction(spec)
        rep = _gen(
            spec=spec,
            q_nominal=q0,
            gate_evaluator=_StubGate(),
            amplitudes=(-0.02, 0.02),
            strategy_directions={"torso_led": bad},
        )
        torso = [c for c in rep.candidates if c.strategy == "torso_led"]
        assert torso, f"no torso_led candidates at scale {factor}"
        for c in torso:
            assert c.constraint_residual_norm == pytest.approx(1.0, abs=1.0e-9), (
                f"scale {factor:g}: a row-space direction must leak the whole "
                f"constraint, so an absolute ‖J‖₂·‖dq‖ figure is a regression"
            )
        kernel = [c for c in rep.candidates if c.strategy == "arm_wrist_led"]
        assert kernel
        for c in kernel:
            assert c.constraint_residual_norm <= rep.constraint_tol


def test_gate_rejection_excludes_candidates_from_envelope_bounds() -> None:
    """Rejected candidates cannot widen an envelope, at the bound level."""
    gate = _StubGate(reject_strategy="arm_wrist_led", max_norm=BUDGET * 0.6)
    amps = (-0.03, -0.01, 0.01, 0.03)
    q0 = np.zeros(len(JOINTS))
    rep = _gen(spec=_spec(), q_nominal=q0, gate_evaluator=gate, amplitudes=amps)
    ae, te = rep.envelopes["arm_wrist_led"], rep.envelopes["torso_led"]
    assert ae.passing_count == 0 and ae.rejected_count == len(amps)
    assert ae.min_q is None and ae.max_q is None
    assert te.passing_count == 2 and te.rejected_count == 2
    rejected = max(float(np.linalg.norm(c.delta_q)) for c in rep.rejected_candidates)
    assert rejected > gate.max_norm
    assert te.max_delta_q is not None and te.min_delta_q is not None
    span = float(np.max(np.abs(te.max_delta_q))) + float(np.max(np.abs(te.min_delta_q)))
    assert span <= gate.max_norm, "envelope must exclude the rejected amplitudes"
    assert all(not c.passed and c.rejection_reasons for c in rep.rejected_candidates)


def test_torso_vs_arm_wrist_strategies_differentiate_bounded_envelopes() -> None:
    """torso_led and arm_wrist_led give distinct envelopes at zero constraint drift."""
    spec = _spec()
    j_shared = spec.stacked()
    q0 = np.array([0.1, -0.1, 0.2, 0.3, -0.1, 0.0, 0.0, 0.5])
    lo, hi = q0 - 0.12, q0 + 0.12
    rep = _gen(
        spec=spec,
        q_nominal=q0,
        gate_evaluator=_StubGate(),
        amplitudes=(-0.03, 0.03),
        q_bounds=(lo, hi),
    )
    te, ae = rep.envelopes["torso_led"], rep.envelopes["arm_wrist_led"]
    assert te.min_delta_q is not None and te.max_delta_q is not None
    assert ae.min_delta_q is not None and ae.max_delta_q is not None
    t_t = float(np.linalg.norm(te.max_delta_q[:2] - te.min_delta_q[:2]))
    a_t = float(np.linalg.norm(ae.max_delta_q[:2] - ae.min_delta_q[:2]))
    a_a = float(np.linalg.norm(ae.max_delta_q[2:5] - ae.min_delta_q[2:5]))
    t_a = float(np.linalg.norm(te.max_delta_q[2:5] - te.min_delta_q[2:5]))
    assert t_t > a_t and a_a > t_a
    for c in rep.passing_candidates:
        assert np.all(c.q_candidate >= lo - 1e-12)
        assert np.all(c.q_candidate <= hi + 1e-12)
        assert np.allclose(j_shared @ c.q_candidate, j_shared @ q0, atol=1e-8)


def test_observability_matches_an_independent_projector_not_its_own_definition() -> (
    None
):
    """The [0, 1] claim is audited against the pseudo-inverse projector (#15888-2)."""
    spec = _spec()
    jc, jg, jf = spec.j_club, spec.j_grip, spec.j_foot
    stacked = spec.stacked()
    obs: JointObservabilityReport = compute_joint_observability(jc, jg, jf, JOINTS)
    rank = int(np.linalg.matrix_rank(stacked))
    assert obs.rank == rank and obs.null_dim == len(JOINTS) - rank
    independent = 1.0 - np.diag(np.linalg.pinv(stacked) @ stacked)
    assert obs.null_projector_diag == pytest.approx(independent, abs=1e-12)
    assert obs.basis_projection_deviation <= 1.0e-9
    by_name = {e.joint_name: e for e in obs.entries}
    for name in ("left_ankle", "right_ankle", "club_shaft"):
        assert by_name[name].observability_score == pytest.approx(1.0, abs=1e-12)
        assert by_name[name].null_space_norm == pytest.approx(0.0, abs=1e-12)
    assert by_name["thoracic_flexion"].observability_score == pytest.approx(
        0.0, abs=1e-12
    )
    assert by_name["thoracic_flexion"].null_space_norm == pytest.approx(1.0, abs=1e-12)
    for idx, e in enumerate(obs.entries):
        assert e.observability_score == pytest.approx(
            1.0 - float(independent[idx]), abs=1e-9
        )
    assert sum(e.observability_score for e in obs.entries) == pytest.approx(float(rank))


def test_rank_disagreement_between_tolerances_fails_closed() -> None:
    """An absolute singular_tol that disagrees with the independent projector raises.

    ``analyze_grip_jacobian_nullspace`` ranks with an absolute tolerance while
    ``pinv`` ranks relatively, so a near-zero mode makes the two disagree. The
    module must refuse rather than report a rank no other method confirms.
    """
    names = ("lumbar_flexion", "thoracic_flexion", "shoulder_elev", "elbow_flex")
    jc = np.zeros((3, 4))
    jc[0, 0] = jc[1, 1] = 1.0
    jc[2, 2] = 1.0e-9
    jz = np.zeros((1, 4))
    stacked = np.vstack([jc, jz, jz])
    assert int(np.linalg.matrix_rank(stacked)) == 3, "relative rank keeps the mode"
    with pytest.raises(ValueError, match="disagrees with the pseudo-inverse projector"):
        compute_joint_observability(
            jc, jz, jz, names, singular_tol=1.0e-8, allow_singular=True
        )
    strict = compute_joint_observability(
        jc, jz, jz, names, singular_tol=1.0e-10, allow_singular=True
    )
    assert strict.rank == 3 == int(np.linalg.matrix_rank(stacked))
    assert strict.basis_projection_deviation <= 1.0e-9


def test_broken_basis_raises_instead_of_clamping_into_a_valid_score() -> None:
    """A mis-scaled kernel basis fails closed rather than scoring as 1.0."""
    spec = _spec()
    stacked = spec.stacked()
    analysis = analyze_grip_jacobian_nullspace(stacked)
    inflated = NullSpaceAnalysis(
        analysis.rank,
        analysis.singular_values,
        analysis.basis * 2.0,
        analysis.is_singular,
        analysis.singular_tol,
    )
    with pytest.raises(ValueError, match="disagrees with the pseudo-inverse projector"):
        _obs_from_analysis(spec.joint_names, inflated, stacked)


def test_broken_basis_also_breaks_the_independent_projector_claim() -> None:
    """The projector guard fails for a wrong basis, so it cannot pass vacuously."""
    spec = _spec()
    stacked = spec.stacked()
    diag = independent_null_projector_diag(stacked)
    null_dim = len(JOINTS) - int(np.linalg.matrix_rank(stacked))
    assert float(np.sum(diag)) == pytest.approx(float(null_dim), abs=1.0e-9)
    analysis = analyze_grip_jacobian_nullspace(stacked)
    good = float(
        np.max(np.abs(np.einsum("ij,ij->i", analysis.basis, analysis.basis) - diag))
    )
    assert good <= 1.0e-9
    wrong = np.eye(len(JOINTS))[:, :null_dim]
    bad = float(np.max(np.abs(np.einsum("ij,ij->i", wrong, wrong) - diag)))
    assert bad > 1.0e-9, "a non-kernel basis must be detectable"


def test_rank_deficient_shared_jacobian_is_refused() -> None:
    """A duplicate constraint row is surfaced as singular, not silently used."""
    jc = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]])
    jg = jc.copy()
    jf = np.array([[0, 0, 0, 0, 0, 0, 1.0, 0], [0, 0, 0, 0, 0, 0, 0, 1.0]])
    spec = SharedJacobianSpec(jc, jg, jf, JOINTS)
    assert analyze_grip_jacobian_nullspace(spec.stacked()).is_singular
    with pytest.raises(ValueError, match="rank-deficient shared Jacobian"):
        _gen(
            spec=spec,
            q_nominal=np.zeros(len(JOINTS)),
            gate_evaluator=_StubGate(),
            amplitudes=(-0.02, 0.02),
        )
    rep = _gen(
        spec=spec,
        q_nominal=np.zeros(len(JOINTS)),
        gate_evaluator=_StubGate(),
        amplitudes=(-0.02, 0.02),
        allow_singular=True,
    )
    assert rep.is_singular and rep.candidates


def test_amplitudes_beyond_the_replay_budget_are_rejected() -> None:
    """±0.05 and ±0.10 rad exceed the preregistered budget and cannot be passed."""
    spec, q0 = _spec(), np.zeros(len(JOINTS))
    assert pytest.approx(0.03490658503988659, rel=1e-12) == BUDGET
    for amps in ((-0.05, 0.05), (-0.10, 0.10), (0.0, BUDGET + 1e-6)):
        with pytest.raises(ValueError, match="replay budget"):
            _gen(
                spec=spec,
                q_nominal=q0,
                gate_evaluator=_StubGate(),
                amplitudes=amps,
            )
    with pytest.raises(ValueError, match="replay budget"):
        _gen(
            spec=spec,
            q_nominal=q0,
            gate_evaluator=_StubGate(),
            amplitudes=(-0.02, 0.02),
            amplitude_budget_rad=0.5,
        )
    ok = _gen(
        spec=spec,
        q_nominal=q0,
        gate_evaluator=_StubGate(),
        amplitudes=(-BUDGET, BUDGET),
    )
    assert all(abs(c.amplitude) <= BUDGET + 1e-12 for c in ok.candidates)


def test_default_amplitudes_and_tolerance_stay_inside_the_contract() -> None:
    """Defaults no longer exceed the budget and constraint_tol is a fraction."""
    spec, q0 = _spec(), np.zeros(len(JOINTS))
    rep = _gen(spec=spec, q_nominal=q0, gate_evaluator=_StubGate())
    assert all(abs(c.amplitude) <= BUDGET for c in rep.candidates)
    assert 0.0 < rep.constraint_tol <= 1.0
    for tol in (0.0, -1.0, 2.0, float("nan")):
        with pytest.raises(ValueError, match="constraint_tol"):
            _gen(
                spec=spec,
                q_nominal=q0,
                gate_evaluator=_StubGate(),
                constraint_tol=tol,
            )


def test_infer_weights_refuses_a_positional_guess() -> None:
    """Names with no trunk DOF raise instead of labelling half the body as torso."""
    loose_names = (
        "hip_flex",
        "knee_flex",
        "ankle_dorsi",
        "shoulder_elev",
        "elbow_flex",
    )
    loose = SharedJacobianSpec(
        np.array([[1.0, 0.0, 0.0, 0.0, 0.0]]),
        np.array([[0.0, 1.0, 0.0, 0.0, 0.0]]),
        np.array([[0.0, 0.0, 1.0, 0.0, 0.0]]),
        loose_names,
    )
    assert loose.trunk_indices() == ()
    with pytest.raises(ValueError, match="no V2_TRUNK coordinate"):
        _gen(
            spec=loose,
            q_nominal=np.zeros(len(loose_names)),
            gate_evaluator=_StubGate(),
            amplitudes=(-0.02, 0.02),
        )
    with pytest.raises(ValueError, match="unknown strategies"):
        _gen(
            spec=_spec(),
            q_nominal=np.zeros(len(JOINTS)),
            gate_evaluator=_StubGate(),
            amplitudes=(-0.02, 0.02),
            strategy_directions={"not_a_strategy": np.ones(len(JOINTS))},
        )


def test_declared_weights_do_not_run_the_default_inference() -> None:
    """``strategy_weights`` replaces the defaults, so their guard must not fire.

    ``_infer_weights`` refuses a joint set that has no trunk or no arm DOF, which
    is right when the caller asked for the inferred ``torso_led`` /
    ``arm_wrist_led`` pair. When the caller declares its own weights the inferred
    map is discarded, so running it anyway aborts a call that never requested
    either default strategy.
    """
    no_arm = (
        "lumbar_flexion",
        "thoracic_flexion",
        "left_ankle",
        "right_ankle",
        "club_shaft",
    )
    declared = SharedJacobianSpec(
        np.array([[0.0, 0.0, 0.0, 0.0, 1.0]]),
        np.array([[0.5, 0.3, 0.0, 0.0, -0.5]]),
        np.array([[0, 1.0, 0, 0, 0], [0, 0, 1.0, 0, 0]]),
        no_arm,
    )
    rep = _gen(
        spec=declared,
        q_nominal=np.zeros(len(no_arm)),
        gate_evaluator=_StubGate(),
        strategy_weights={"ankle_led": np.array([0.0, 0.0, 0.0, 1.0, 0.0])},
    )
    assert sorted(rep.envelopes) == ["ankle_led"]
    assert 0 < rep.envelopes["ankle_led"].passing_count == len(rep.candidates)
    assert all(c.strategy == "ankle_led" for c in rep.candidates)
    assert all(
        c.constraint_residual_norm <= rep.constraint_tol for c in rep.passing_candidates
    )

    no_trunk = (
        "shoulder_elev",
        "elbow_flex",
        "wrist_ulnar",
        "left_ankle",
        "club_shaft",
    )
    arms_only = SharedJacobianSpec(
        np.array([[0.0, 0.0, 0.0, 0.0, 1.0]]),
        np.array([[1.0, 0.5, 0.0, 0.0, 0.0]]),
        np.array([[0, 1.0, 0, 0, 0], [0, 0, 1.0, 0, 0]]),
        no_trunk,
    )
    assert arms_only.trunk_indices() == ()
    rep2 = _gen(
        spec=arms_only,
        q_nominal=np.zeros(len(no_trunk)),
        gate_evaluator=_StubGate(),
        strategy_weights={"ankle_led": np.array([0.0, 0.0, 0.0, 1.0, 0.0])},
    )
    assert sorted(rep2.envelopes) == ["ankle_led"]
    assert rep2.passing_candidates
