"""Failing-first TDD specs for Tiger 2000 best-match selection (#15837 Pillar 1).

Best match ranks already-scored candidates (A_only, B_only, fused_AB) on one
identical referee set. It must never upgrade a below_gate verdict, compare
scorecards pinned to different evidence, or rank a candidate with no covered
observations.
"""

from __future__ import annotations

import pytest

from src.shared.python.shadow_tracker import heldout_phase_annotations as ho
from src.shared.python.shadow_tracker import markerless_scorecard as ms
from src.shared.python.shadow_tracker import tiger_best_match as bm

pytestmark = pytest.mark.unit


def _heldout(anns: list[ms.FramePoseRecord]) -> ho.HeldoutPhaseAnnotations:
    """Wrap synthetic annotations in a pinned held-out envelope."""
    gates = ms.load_scorecard_gates()
    return ho.HeldoutPhaseAnnotations(
        schema_version=ho.HELDOUT_SCHEMA_VERSION,
        annotation_set_id="tiger-2000-heldout-fixture",
        status="reviewed",  # type: ignore[arg-type]
        annotator="fixture-annotator",
        pinned_reference=dict(gates.pinned_reference),
        required_phases=gates.required_phases,
        frames=tuple(
            ho.HeldoutFrameAnnotation(
                frame_index=a.frame_index,
                phase=a.phase,
                frame_sha256=f"{a.frame_index:064x}",
                keypoints_px=a.keypoints_px,
                shaft_angle_deg=a.shaft_angle_deg,
            )
            for a in anns
        ),
        independence=ho.IndependenceDeclaration(
            annotator_kind="human_reviewed",
            derived_from_null_template=False,
            derived_from_candidate_tracker=False,
        ),
        noise_floor=ho.NoiseFloor(
            status="measured",  # type: ignore[arg-type]
            keypoint_rmse_px=3.0,
            shaft_angle_deg=1.0,
            repeat_pair_count=6,
        ),
        review=ho.AnnotationReview(
            method="independent_human_annotation_on_pinned_decoded_frames",
            second_pass_required=True,
            reviewer="fixture-reviewer",
            completed_at="2026-11-28",
        ),
    )


def _sample(kp_e: float, ang_e: float) -> tuple[list, list]:
    """Annotations offset from the null template plus predictions offset from them."""
    tpl = ms.build_phase_aligned_null_template()
    anns: list = []
    preds: list = []
    idx = 1080
    for phase in ms.load_scorecard_gates().required_phases:
        pose = tpl.phase_poses[phase]
        kp = {k: (v[0] + 10.0, v[1]) for k, v in pose.keypoints_px.items()}
        pkp = {k: (v[0] + kp_e, v[1]) for k, v in kp.items()}
        ang = pose.shaft_angle_deg + 5.0
        for _ in range(2):
            anns.append(ms.PhaseAnnotation(idx, phase, kp, ang))
            preds.append(ms.CandidateFramePrediction(idx, phase, pkp, ang + ang_e))
            idx += 10
    return anns, preds


def _score(cid: str, kp_e: float, ang_e: float, *, heldout=True, checks=None):
    """Evaluate one synthetic candidate against the shared fixture referee set."""
    anns, preds = _sample(kp_e, ang_e)
    return ms.evaluate_markerless_scorecard(
        cid,
        anns,
        preds,
        heldout=_heldout(anns) if heldout else None,
        model_space_checks=checks,
    )


def test_selects_passed_3d_then_2d_then_below_gate() -> None:
    """Passed beats below_gate; 3D-plausible beats 2D at equal error."""
    full = ms.ModelSpaceChecks(True, True, True, True, True)
    best = _score("cand-3d", 1.0, 0.5, checks=full)
    mid = _score("cand-2d", 1.0, 0.5)
    bad = _score("cand-bad", 13.0, 1.0)
    assert best.match_classification == "kinematic_3d_plausible"
    result = bm.select_best_match([bad, mid, best])
    assert result.winner_candidate_id == "cand-3d"
    assert result.winner_status == "passed"
    assert result.winner_classification == "kinematic_3d_plausible"
    assert result.ranked_candidate_ids == ("cand-3d", "cand-2d", "cand-bad")
    assert result.winner_content_sha256 == best.content_sha256
    assert result.timebase == "unverified"
    assert result.physical_time_verified is False
    assert result.qualification == "image_observations_only"
    assert len(result.content_sha256) == 64


def test_below_gate_winner_is_never_upgraded() -> None:
    """Best of below_gate candidates stays below_gate (no invented pass)."""
    worse = _score("cand-worse", 13.0, 1.0, heldout=False)
    better = _score("cand-better", 9.0, 4.2, heldout=False)
    result = bm.select_best_match([worse, better])
    assert result.winner_candidate_id == "cand-better"
    assert result.winner_status == "below_gate"
    assert result.winner_classification == "below_gate"


def test_ranking_uses_gate_normalized_cost_not_keypoints_alone() -> None:
    """Balanced candidate wins over a keypoint-cheap but shaft-poor candidate."""
    shaft_poor = _score("cand-shaft", 2.0, 5.9, heldout=False)
    balanced = _score("cand-balanced", 8.0, 2.0, heldout=False)
    gates = ms.load_scorecard_gates()
    assert bm.normalized_match_cost(balanced, gates) < bm.normalized_match_cost(
        shaft_poor, gates
    )
    result = bm.select_best_match([shaft_poor, balanced])
    assert result.winner_candidate_id == "cand-balanced"


def test_equal_candidates_break_tie_by_candidate_id() -> None:
    """Identical evidence ranks deterministically by candidate id."""
    b = _score("cand-b", 1.0, 0.5)
    a = _score("cand-a", 1.0, 0.5)
    forward = bm.select_best_match([b, a])
    reverse = bm.select_best_match([a, b])
    assert forward.ranked_candidate_ids == ("cand-a", "cand-b")
    assert forward.content_sha256 == reverse.content_sha256


def test_rejects_empty_duplicate_and_unrankable() -> None:
    """Empty input, duplicate ids, and no-coverage candidates fail closed."""
    with pytest.raises(ValueError, match="non-empty"):
        bm.select_best_match([])
    one = _score("cand-one", 1.0, 0.5)
    dup = _score("cand-one", 2.0, 0.5)
    with pytest.raises(ValueError, match="duplicate"):
        bm.select_best_match([one, dup])
    anns, _ = _sample(1.0, 0.5)
    uncovered = ms.evaluate_markerless_scorecard(
        "cand-none", anns, [], heldout=_heldout(anns)
    )
    assert uncovered.metrics["kp_px"] is None
    with pytest.raises(ValueError, match="unrankable"):
        bm.select_best_match([one, uncovered])


def test_rejects_mismatched_referee_or_pin() -> None:
    """Scorecards from different held-out sets or pins cannot be compared."""
    pinned = _score("cand-a", 1.0, 0.5)
    unpinned = _score("cand-b", 1.0, 0.5, heldout=False)
    with pytest.raises(ValueError, match="heldout"):
        bm.select_best_match([pinned, unpinned])
