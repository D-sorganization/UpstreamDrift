"""Headless receipt for the palm fold against the thumb wrap bound (#15270).

The receipt measures the palm fold already on ``main`` and records what it
sees. It fails closed: a short thumb, a non-finite value or a missing bound is
never scored, and no receipt it writes is a qualification, because the eight
view visual scoring needs the owner panel.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.model_appearance.hand_backends.palm_wrap_receipt import (
    STATUS_FAILS_BOUNDS,
    STATUS_VISUAL_PENDING,
    PalmWrapBounds,
    PalmWrapObservation,
    judge_palm_wrap,
    observe_palm_wrap,
)
from src.shared.python.model_appearance.hand_backends.qa import (
    load_hand_visual_quality,
)
from src.shared.python.model_appearance.hand_backends.skinned_settings import (
    default_settings,
)
from tests.unit.model_appearance.hand_backends.test_skinned_human import _pair

pytestmark = pytest.mark.unit

_Q = load_hand_visual_quality()
_REPO = Path(__file__).resolve().parents[4]


def _bounds() -> PalmWrapBounds:
    return PalmWrapBounds.from_quality(_Q)


def _seen(shares, shift=0.001, depth=0.0, fold=45.0) -> PalmWrapObservation:
    return PalmWrapObservation(
        wrap_shares=tuple(shares),
        skin_shift_m=shift,
        penetration_m=depth,
        fold_max_deg=fold,
    )


def test_the_bounds_are_the_owner_settings_unloosened() -> None:
    bounds = _bounds()
    assert bounds.min_thumb_wrap_share == pytest.approx(0.5)
    assert bounds.min_thumb_wrap_share == float(_Q["min_thumb_wrap_share"])
    assert bounds.max_corrective_shift_m == float(_Q["max_corrective_shift_m"])
    assert bounds.max_penetration_m == float(_Q["pair_penetration_tolerance_m"])
    assert bounds.min_wrap_stations == 8


def test_the_receipt_of_the_default_fold_records_it_short_of_the_bound() -> None:
    """The fold on main is measured as it is: median wrap share below 0.5."""
    pair = _pair()
    fold = default_settings().pair_palm_fold.max_deg
    seen = observe_palm_wrap(pair["lead"], pair["trail"], fold_max_deg=fold, quality=_Q)
    receipt = judge_palm_wrap(seen, _bounds())
    assert receipt.status == STATUS_FAILS_BOUNDS
    assert not receipt.qualified
    assert receipt.station_count >= 8
    assert receipt.median_wrap_share < receipt.min_thumb_wrap_share == 0.5
    assert receipt.median_wrap_share == pytest.approx(
        float(np.median(seen.wrap_shares))
    )
    assert any("median wrap share" in f for f in receipt.failures)
    assert receipt.fold_max_deg == fold > 0.0
    record = json.loads(json.dumps(receipt.to_dict()))
    assert record["issue"] == 15270
    assert record["qualified"] is False
    assert record["visual_review"] == "not_performed"
    assert record["wrap_shares"] == pytest.approx(list(seen.wrap_shares))


def test_numbers_inside_every_bound_still_do_not_qualify() -> None:
    receipt = judge_palm_wrap(_seen([0.9] * 10), _bounds())
    assert receipt.failures == ()
    assert receipt.status == STATUS_VISUAL_PENDING
    assert not receipt.qualified
    assert receipt.to_dict()["qualified"] is False


def test_a_thumb_cut_into_too_few_stations_fails_closed() -> None:
    receipt = judge_palm_wrap(_seen([1.0] * 3), _bounds())
    assert receipt.status == STATUS_FAILS_BOUNDS
    assert any("stations" in f for f in receipt.failures)


def test_skin_off_its_bones_and_overlapping_hands_are_failures() -> None:
    bounds = _bounds()
    receipt = judge_palm_wrap(
        _seen(
            [0.9] * 10,
            shift=bounds.max_corrective_shift_m + 1e-4,
            depth=bounds.max_penetration_m + 1e-4,
        ),
        bounds,
    )
    assert receipt.status == STATUS_FAILS_BOUNDS
    assert len(receipt.failures) == 2
    assert any("skin" in f for f in receipt.failures)
    assert any("overlap" in f for f in receipt.failures)


def test_the_median_exactly_at_the_bound_meets_it() -> None:
    receipt = judge_palm_wrap(_seen([0.4, 0.5, 0.5, 0.5, 0.6] * 2), _bounds())
    assert receipt.median_wrap_share == pytest.approx(0.5)
    assert receipt.status == STATUS_VISUAL_PENDING


@pytest.mark.parametrize(
    ("shares", "shift", "error"),
    [
        ((), 0.001, ValueError),
        ((0.5, float("nan")), 0.001, ValueError),
        ((0.5, 1.2), 0.001, ValueError),
        ((0.5, -0.1), 0.001, ValueError),
        ((0.5, True), 0.001, TypeError),
        ((0.5,), float("inf"), ValueError),
        ((0.5,), -0.001, ValueError),
        ((0.5,), "1", TypeError),
    ],
)
def test_the_observation_refuses_what_cannot_be_scored(shares, shift, error) -> None:
    with pytest.raises(error):
        _seen(shares, shift=shift)


def test_the_bounds_refuse_missing_or_bad_settings() -> None:
    raw = dict(_Q)
    del raw["min_thumb_wrap_share"]
    with pytest.raises(ValueError, match="min_thumb_wrap_share"):
        PalmWrapBounds.from_quality(raw)
    for share in (0.0, 1.5, float("nan")):
        with pytest.raises(ValueError):
            PalmWrapBounds.from_quality({**_Q, "min_thumb_wrap_share": share})
    block = {**_Q["palm_wrap_receipt_15270"], "min_wrap_stations": 0}
    with pytest.raises(ValueError, match="min_wrap_stations"):
        PalmWrapBounds.from_quality({**_Q, "palm_wrap_receipt_15270": block})


def test_the_receipt_fails_closed_under_python_optimize() -> None:
    """Every check is an explicit raise, so ``python -O`` keeps it."""
    code = (
        "from src.shared.python.model_appearance.hand_backends.palm_wrap_receipt "
        "import PalmWrapObservation\n"
        "try:\n"
        "    PalmWrapObservation(wrap_shares=(float('nan'),), skin_shift_m=0.0,"
        " penetration_m=0.0, fold_max_deg=45.0)\n"
        "except ValueError:\n"
        "    raise SystemExit(0)\n"
        "raise SystemExit(1)\n"
    )
    done = subprocess.run(  # noqa: S603 - fixed interpreter and literal code
        [sys.executable, "-O", "-c", code],
        cwd=_REPO,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert done.returncode == 0, done.stderr
