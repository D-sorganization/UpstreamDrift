"""Exercise the native solver boundary with synthetic proposal results."""

import numpy as np
import pytest

from src.shared.python.neural_motion.proposals import (
    ProposalPolishResult,
    refine_proposal_hybrid,
)

pytestmark = pytest.mark.unit


def _refine(*, required: bool = True, **fields: object) -> ProposalPolishResult:
    def polish(target: object, warm: np.ndarray) -> dict[str, object]:
        return {"coefficients": warm / 2, "projection_cost": 0.0, **fields}

    return refine_proposal_hybrid(
        target=object(),
        proposal_controls=np.array([2.0, -4.0]),
        polish_fn=polish,
        require_independent_replay=required,
    )


@pytest.mark.parametrize("flag", ["false", "true", 1, 0, [False], None])
@pytest.mark.parametrize("required", [True, False])
def test_replay_evidence_must_be_boolean(flag: object, required: bool) -> None:
    with pytest.raises(ValueError, match="independent_replay"):
        _refine(required=required, independent_replay=flag)


def test_missing_or_negative_evidence_only_allowed_for_optional_replay() -> None:
    for evidence in ({}, {"independent_replay": False}):
        with pytest.raises(ValueError, match="independent_replay"):
            _refine(**evidence)
        assert _refine(required=False, **evidence).independent_replay is False


def test_polished_controls_and_cost_survive_validation() -> None:
    result = _refine(independent_replay=True, projection_cost=np.float32(0.25))
    np.testing.assert_array_equal(result.controls, [1.0, -2.0])
    assert result.projection_cost == 0.25
    assert result.independent_replay is True
    assert _refine(independent_replay=True).projection_cost == 0.0


@pytest.mark.parametrize(
    "cost", [True, np.bool_(False), "0.0", None, 10**500, np.nan, np.inf, -0.1]
)
def test_invalid_projection_cost_is_a_contract_error(cost: object) -> None:
    with pytest.raises(ValueError, match="projection_cost"):
        _refine(independent_replay=True, projection_cost=cost)


@pytest.mark.parametrize("controls", [[1.0], [1.0, np.inf], [np.nan, 2.0]])
def test_polished_controls_must_still_match_the_proposal(controls: list[float]) -> None:
    with pytest.raises(ValueError, match="coefficients"):
        _refine(independent_replay=True, coefficients=controls)
