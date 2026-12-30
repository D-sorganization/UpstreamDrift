"""The plausible ranges on the open-data rung (#17187).

Every number here is synthetic, see ``test_rung2.py``, whose fixtures are reused.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.prediction_validation.errors import ContractError
from src.shared.python.prediction_validation.open_data.kinematic_features import (
    FEATURE_NAMES,
)
from src.shared.python.prediction_validation.open_data.rung2 import run_rung2
from src.shared.python.prediction_validation.open_data.rung2_records import (
    Rung2Inputs,
)
from src.shared.python.prediction_validation.preregistration import (
    load_preregistration,
)
from tests.unit.prediction_validation.open_data import test_rung2 as base

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("recorded_software_rung")]

FEATURE = FEATURE_NAMES[0]
#: The generated values lie well inside this, and a value entered as 1000 does not.
WRONG = 1000.0


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> Rung2Inputs:
    """Return a signed run whose values all lie inside the ranges."""
    root = tmp_path_factory.mktemp("rung2")
    return base.inputs(root, base.synthetic(slope=1.0), base.registration(root))


def _refusal(run: Rung2Inputs) -> str:
    with pytest.raises(ContractError) as refused:
        run_rung2(run)
    message = str(refused.value)
    assert "outside the registered plausible range -200 to 200" in message
    assert "the run gives no number" in message
    # A shot of the paired study can be excluded; here no person entered anything.
    assert "mark the shot excluded" not in message
    return message


def test_a_calibration_outcome_outside_its_range_gives_no_number(
    run: Rung2Inputs,
) -> None:
    records = list(run.load_calibration())
    records[3] = replace(records[3], value=WRONG)
    changed = replace(run, load_calibration=lambda: records, **base.UNREAD)
    swing, _, quantity = records[3].measurement_id.rpartition("#")
    assert f"swing {swing}: {quantity} 1000 " in _refusal(changed)


def test_a_held_out_outcome_outside_its_range_gives_no_number(run: Rung2Inputs) -> None:
    records = base.held_out_records(run)
    records[3] = replace(records[3], value=WRONG)
    changed = replace(run, load_held_out=lambda _: records)
    swing, _, quantity = records[3].measurement_id.rpartition("#")
    assert f"swing {swing}: {quantity} 1000 " in _refusal(changed)


def _wrong_feature(table: Any) -> tuple[dict[str, dict[str, float]], str]:
    features = {swing: dict(row) for swing, row in table.items()}
    swing = sorted(features)[2]
    features[swing][FEATURE] = WRONG
    return features, swing


def test_a_calibration_feature_outside_its_range_gives_no_number(
    run: Rung2Inputs,
) -> None:
    features, swing = _wrong_feature(run.calibration_features)
    changed = replace(run, calibration_features=features, **base.UNREAD)
    assert f"swing {swing}: {FEATURE} 1000 m/s" in _refusal(changed)


def test_a_held_out_feature_outside_its_range_stops_before_the_outcomes(
    run: Rung2Inputs,
) -> None:
    features, swing = _wrong_feature(run.load_held_out_features())
    changed = replace(
        run,
        load_held_out_features=lambda: features,
        load_held_out=base.never,
    )
    assert f"swing {swing}: {FEATURE} 1000 m/s" in _refusal(changed)


def test_the_ranges_of_the_draft_are_applied(tmp_path: Path) -> None:
    """The generated speeds go beyond 60 m/s, which the committed draft refuses."""
    body = base.document()
    registered = load_preregistration().to_dict()["plausible_ranges"]
    body["plausible_ranges"] = {name: registered[name] for name in base.QUANTITIES}
    rules = base.registration(tmp_path, body=body)
    changed = base.inputs(tmp_path, base.synthetic(slope=1.0), rules, **base.UNREAD)
    with pytest.raises(ContractError, match="plausible range 15 to 60 m/s"):
        run_rung2(changed)
