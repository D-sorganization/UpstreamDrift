"""Failing-first specs for multi-engine Tiger 2000 best-match refinement (#15837).

Refinement ranks already-scored candidates across physics engines (MuJoCo,
Drake, Pinocchio, ...) but only engine-qualified candidates may win. It must
never upgrade a below_gate verdict, let an unqualified engine outrank a
qualified one, or compare scorecards pinned to different evidence.
"""

from __future__ import annotations

import pytest

from src.shared.python.shadow_tracker import engine_matrix as em
from src.shared.python.shadow_tracker import markerless_scorecard as ms
from src.shared.python.shadow_tracker import tiger_best_match as bm
from tests.unit.shadow_tracker.test_tiger_best_match_15837 import _score

pytestmark = pytest.mark.unit

_PINNED_MODEL_SHA256 = ms.load_scorecard_gates().pinned_reference["model_xml_sha256"]


def _receipt(
    engine: str, *, model_sha256: str = _PINNED_MODEL_SHA256
) -> em.EngineReceipt:
    return em.EngineReceipt(
        engine_name=engine,
        engine_version="fixture-1.0",
        model_name="mujoco-tiger-woods-2000",
        model_sha256=model_sha256,
        state_convention="canonical_v2_quaternion",
        contact_model_type="fixture-contact",
        is_physically_accepted=True,
    )


def _qualified(engine: str, **kwargs) -> em.EngineQualificationResult:
    return em.EngineQualificationResult(
        engine_name=engine,
        status="advertised_and_qualified",
        is_qualified=True,
        receipt=_receipt(engine),
        **kwargs,
    )


def _unqualified(engine: str) -> em.EngineQualificationResult:
    return em.EngineQualificationResult(
        engine_name=engine,
        status="qualification_failed",
        is_qualified=False,
        failure_reasons=("fixture_engine_not_qualified",),
        receipt=_receipt(engine),
    )


def _cand(
    cid: str, kp: float, ang: float, engine: str, *, qualified=True, heldout=True
):
    return bm.EngineMatchCandidate(
        scorecard=_score(cid, kp, ang, heldout=heldout),
        qualification=_qualified(engine) if qualified else _unqualified(engine),
    )


def test_qualified_mujoco_beats_better_unqualified_engine() -> None:
    """An unqualified engine cannot win even with a cheaper scorecard."""
    mujoco = _cand("cand-mujoco", 2.0, 0.5, "mujoco")
    pinocchio = _cand("cand-pinocchio", 1.0, 0.5, "pinocchio", qualified=False)
    result = bm.refine_best_match_across_engines([pinocchio, mujoco])
    assert result.winner_candidate_id == "cand-mujoco"
    assert result.winner_engine_name == "mujoco"
    assert result.ranked_candidate_ids == ("cand-mujoco",)
    assert result.excluded_candidate_ids == ("cand-pinocchio",)
    assert result.qualified_engines == ("mujoco",)
    assert result.winner_status == mujoco.scorecard.status
    assert result.timebase == "unverified"
    assert result.physical_time_verified is False
    assert result.qualification == "image_observations_only"
    assert len(result.content_sha256) == 64


def test_two_qualified_engines_rank_by_existing_scorecard_cost() -> None:
    """Among qualified engines the frozen cost ranking decides, not engine name."""
    mujoco = _cand("cand-mujoco", 2.0, 0.5, "mujoco")
    drake = _cand("cand-drake", 1.0, 0.5, "drake")
    result = bm.refine_best_match_across_engines([mujoco, drake])
    assert result.winner_candidate_id == "cand-drake"
    assert result.winner_engine_name == "drake"
    assert result.ranked_candidate_ids == ("cand-drake", "cand-mujoco")
    assert result.qualified_engines == ("drake", "mujoco")
    assert result.excluded_candidate_ids == ()


def test_below_gate_qualified_winner_is_never_upgraded() -> None:
    """Refinement copies the winner verdict verbatim; below_gate stays below_gate."""
    mujoco = _cand("cand-mujoco", 9.0, 4.2, "mujoco", heldout=False)
    pinocchio = _cand(
        "cand-pinocchio", 13.0, 1.0, "pinocchio", heldout=False, qualified=False
    )
    result = bm.refine_best_match_across_engines([pinocchio, mujoco])
    assert result.winner_candidate_id == "cand-mujoco"
    assert result.winner_status == "below_gate"
    assert result.winner_classification == "below_gate"
    assert result.is_passed is False


def test_refinement_is_deterministic_under_input_permutation() -> None:
    """Shuffling candidates changes neither ranking nor content hash."""
    cands = [
        _cand("cand-mujoco", 2.0, 0.5, "mujoco"),
        _cand("cand-drake", 1.0, 0.5, "drake"),
        _cand("cand-pinocchio", 0.5, 0.5, "pinocchio", qualified=False),
    ]
    forward = bm.refine_best_match_across_engines(cands)
    reverse = bm.refine_best_match_across_engines(list(reversed(cands)))
    assert forward.ranked_candidate_ids == reverse.ranked_candidate_ids
    assert forward.excluded_candidate_ids == reverse.excluded_candidate_ids
    assert forward.content_sha256 == reverse.content_sha256


def test_rejects_no_qualified_engine() -> None:
    """A field with no qualified engine has no refined winner."""
    only = _cand("cand-pinocchio", 1.0, 0.5, "pinocchio", qualified=False)
    with pytest.raises(ValueError, match="no qualified"):
        bm.refine_best_match_across_engines([only])


def test_rejects_unknown_engine() -> None:
    """Engines outside the known matrix cannot be certified qualified here."""
    rogue = bm.EngineMatchCandidate(
        scorecard=_score("cand-rogue", 1.0, 0.5),
        qualification=_qualified("not-an-engine"),
    )
    with pytest.raises(ValueError, match="unknown engine"):
        bm.refine_best_match_across_engines([rogue])


def test_rejects_inconsistent_qualification_status() -> None:
    """is_qualified must agree with the qualification status."""
    bad = bm.EngineMatchCandidate(
        scorecard=_score("cand-mujoco", 1.0, 0.5),
        qualification=em.EngineQualificationResult(
            engine_name="mujoco",
            status="advertised_and_qualified",
            is_qualified=False,
            receipt=_receipt("mujoco"),
        ),
    )
    with pytest.raises(ValueError, match="inconsistent"):
        bm.refine_best_match_across_engines([bad])


def test_rejects_receipt_engine_mismatch() -> None:
    """A receipt issued to another engine cannot qualify this candidate."""
    bad = bm.EngineMatchCandidate(
        scorecard=_score("cand-mujoco", 1.0, 0.5),
        qualification=em.EngineQualificationResult(
            engine_name="mujoco",
            status="advertised_and_qualified",
            is_qualified=True,
            receipt=_receipt("drake"),
        ),
    )
    with pytest.raises(ValueError, match="receipt engine"):
        bm.refine_best_match_across_engines([bad])


def test_rejects_receipt_model_hash_mismatch() -> None:
    """The receipt must bind the pinned Tiger 2000 model XML."""
    bad = bm.EngineMatchCandidate(
        scorecard=_score("cand-mujoco", 1.0, 0.5),
        qualification=em.EngineQualificationResult(
            engine_name="mujoco",
            status="advertised_and_qualified",
            is_qualified=True,
            receipt=_receipt("mujoco", model_sha256="0" * 64),
        ),
    )
    with pytest.raises(ValueError, match="model"):
        bm.refine_best_match_across_engines([bad])


def test_rejects_empty_and_duplicate_candidates() -> None:
    """Empty input and duplicate candidate ids fail closed."""
    with pytest.raises(ValueError, match="non-empty"):
        bm.refine_best_match_across_engines([])
    one = _cand("cand-one", 1.0, 0.5, "mujoco")
    dup = _cand("cand-one", 2.0, 0.5, "drake")
    with pytest.raises(ValueError, match="duplicate"):
        bm.refine_best_match_across_engines([one, dup])
