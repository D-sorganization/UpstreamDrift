"""Kinematic-regression baseline of a paired study (epic #17175, MPL-12).

The regression is fitted on calibration shots before sealing, and the seal holds it.
Outcomes and features are centred per golfer and shaft, so it describes how a shot
follows its own kinematics on one club, not how golfers or clubs differ. Its answer
for a scored pair is the difference between the two visits of the block:

``mean(model(held-out shots)) - mean(model(reference shots of the same block))``

The constant of the model and anything the shots of the block share cancel, as they
do in the measured change. Only kinematics of the held-out block are used, never one
of its outcomes.

A regression says nothing about swings far from those it was fitted on. A visit whose
features lie further from the golfer's calibration mean than the registered distance
therefore has no regression baseline (:func:`far_features`). The distance is measured
in the golfer's own spread over all calibration shafts, so that a golfer whose swing
follows the shaft is allowed to follow it further. Mean and spread leave out wild
calibration shots, so that one of them cannot widen the limit
(:func:`feature_spreads`).

A registered feature that does not vary leaves the regression without it. If that were
accepted, a constant column would turn the baseline into "no change" and "beat the
regression" into nothing, so the quantity is blocked (:func:`unusable_features`).
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Final

import numpy as np
from numpy.typing import NDArray

from src.shared.python.prediction_validation.baselines import (
    KinematicRegression,
    kinematic_regression_change,
)
from src.shared.python.prediction_validation.errors import (
    ContractError,
    SplitLeakError,
)
from src.shared.python.prediction_validation.measurement import OutcomeMeasurement
from src.shared.python.prediction_validation.preregistration import (
    KinematicRegressionRule,
)
from src.shared.python.prediction_validation.vocabulary import SplitRole

__all__ = [
    "REFIT_TOLERANCE",
    "constant_features",
    "far_features",
    "feature_spreads",
    "fit_study_regressions",
    "regressions_agree",
    "unusable_features",
    "within_block_change",
]

Kinematics = Mapping[str, Mapping[str, float]]

#: Median absolute deviation to standard deviation of a normal distribution.
_MAD_TO_SD: Final = 1.482602218505602
#: Distance from the median of its shaft, in such standard deviations, beyond which a
#: calibration shot does not count in the spread. Of normal shots it leaves out fewer
#: than one in a million.
_WILD: Final = 5.0
#: Deviation from the mean, relative to the largest value, that is only rounding.
_CONSTANT: Final = 1e-12

#: How far a fit repeated with other software may be from the sealed one: in shot
#: standard deviations for an effect, and in feature spreads for a centre. Rounding
#: is many orders below it and a unit of the scoring is many orders above.
REFIT_TOLERANCE: Final = 1e-6


def _rows(
    shots: Sequence[OutcomeMeasurement], kinematics: Kinematics, names: Sequence[str]
) -> NDArray[np.float64]:
    return np.array(
        [[kinematics[shot.shot_id][name] for name in names] for shot in shots],
        dtype=np.float64,
    )


def _centred(rows: NDArray[np.float64]) -> NDArray[np.float64]:
    """Subtract the column means; what is only their rounding becomes zero.

    Otherwise a constant column such as 10.2 keeps a spread of rounding errors, and the
    fit would take it for a feature that varies.
    """
    centred = rows - rows.mean(axis=0)
    rounding = _CONSTANT * np.abs(rows).max(axis=0)
    return np.where(np.abs(centred) <= rounding, 0.0, centred)


def fit_study_regressions(
    calibration: Sequence[OutcomeMeasurement],
    kinematics: Kinematics,
    rule: KinematicRegressionRule,
) -> dict[str, KinematicRegression]:
    """Fit one regression per quantity on centred calibration shots.

    Args:
        calibration: Valid calibration records of all golfers.
        kinematics: Features of the calibration shots.
        rule: Registered features and ridge penalty.

    Raises:
        SplitLeakError: If a record is held out.
        ContractError: If the fit is refused, for features that say the same thing
            without a penalty, for example.
    """
    if any(m.split_role is not SplitRole.CALIBRATION for m in calibration):
        raise SplitLeakError("a held-out record reached the baseline fit")
    cells: dict[str, dict[tuple[str, str], list[OutcomeMeasurement]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for item in calibration:
        cells[item.quantity][item.subject_id, item.condition_id].append(item)
    models = {}
    for quantity in sorted(cells):
        features, outcomes = [], []
        for shots in cells[quantity].values():
            rows = _rows(shots, kinematics, rule.features)
            values = np.array([shot.value for shot in shots], dtype=np.float64)
            features.append(_centred(rows))
            outcomes.append(values - values.mean())
        try:
            models[quantity] = KinematicRegression.fit(
                np.concatenate(features),
                np.concatenate(outcomes),
                rule.ridge_lambda,
                rule.features,
            )
        except ContractError as exc:
            raise ContractError(
                f"{quantity}: no regression on {', '.join(rule.features)}: {exc}"
            ) from exc
    return models


def unusable_features(
    regressions: Mapping[str, KinematicRegression],
) -> dict[str, str]:
    """Return which quantities have no regression baseline, naming the feature.

    Args:
        regressions: Regressions by quantity.
    """
    return {
        quantity: (
            f"{quantity}: the registered kinematic feature "
            f"{', '.join(model.dropped_features)} does not vary from shot to shot in "
            "the calibration data, so there is no regression baseline"
        )
        for quantity, model in regressions.items()
        if model.dropped_features
    }


def constant_features(
    held_out: Sequence[OutcomeMeasurement],
    kinematics: Kinematics,
    names: Sequence[str],
) -> tuple[str, ...]:
    """Return the features that have one value in all held-out shots of a golfer.

    No swing repeats that exactly; one cell was copied down the column. The regression
    would then predict no change for every pair, and beating it would mean nothing.

    Args:
        held_out: Held-out records of all golfers.
        kinematics: Features of these shots.
        names: Registered features.
    """
    shots: dict[str, set[str]] = defaultdict(set)
    for item in held_out:
        shots[item.subject_id].add(item.shot_id)
    return tuple(
        name
        for name in names
        if any(
            len(own) > 1 and len({kinematics[shot][name] for shot in own}) == 1
            for own in shots.values()
        )
    )


def feature_spreads(
    calibration: Sequence[OutcomeMeasurement],
    kinematics: Kinematics,
    names: Sequence[str],
) -> dict[str, tuple[NDArray[np.float64], NDArray[np.float64]]]:
    """Return mean and spread of every feature over each golfer's calibration shots.

    The spread is the standard deviation over all shafts, without wild shots: those
    further from the median of their shaft than :data:`_WILD` standard deviations,
    which the median absolute deviation from these medians gives. For normal shots it
    is the plain standard deviation, but no single shot can widen it by much. The median
    absolute deviation itself is not used as the spread, because it varies more from
    study to study, and because over all shafts at once it would ignore how far the
    golfer's swing follows the shaft. A feature recorded coarsely, with one value in
    more than half of the shots, has a median absolute deviation of zero, so no wild
    limit can be set from it: every shot counts, and the recorded bins keep their
    spread. Only a feature constant within every shaft keeps no spread, and then
    any other value is far.

    Args:
        calibration: Valid calibration records of all golfers.
        kinematics: Features of the calibration shots.
        names: Registered features, which give the order of the values.
    """
    shots: dict[str, dict[str, OutcomeMeasurement]] = defaultdict(dict)
    for item in calibration:
        shots[item.subject_id][item.shot_id] = item
    spreads = {}
    for golfer, own in shots.items():
        values = _rows(tuple(own.values()), kinematics, names)
        shafts = np.array([shot.condition_id for shot in own.values()])
        centres = np.empty_like(values)
        for shaft in np.unique(shafts):
            chosen = shafts == shaft
            centres[chosen] = np.median(values[chosen], axis=0)
        distance = np.abs(values - centres)
        median_distance = np.median(distance, axis=0)
        limit = np.where(
            median_distance > 0.0,
            _WILD * _MAD_TO_SD * median_distance,
            np.where(distance.max(axis=0) > 0.0, np.inf, 0.0),
        )
        kept = distance <= limit
        spreads[golfer] = (
            values.mean(axis=0, where=kept),
            values.std(axis=0, where=kept),
        )
    return spreads


def far_features(
    model: KinematicRegression,
    visit: Sequence[OutcomeMeasurement],
    kinematics: Kinematics,
    spread: tuple[NDArray[np.float64], NDArray[np.float64]],
    max_distance: float,
) -> tuple[str, ...]:
    """Return the features of one visit that the regression was not fitted for.

    The distance is that of the visit's mean from the golfer's calibration mean, in
    standard deviations of the golfer's calibration shots. A feature that the
    regression dropped does not count here; :func:`unusable_features` blocks it.

    Args:
        model: Sealed regression of the quantity.
        visit: The scored shots of the visit.
        kinematics: Features of these shots.
        spread: Mean and spread of the golfer, see :func:`feature_spreads`.
        max_distance: Registered limit.
    """
    names = model.feature_names
    centre, deviation = spread
    offset = np.abs(_rows(visit, kinematics, names).mean(axis=0) - centre)
    far = offset > max_distance * deviation
    return tuple(
        name
        for name, beyond in zip(names, far.tolist(), strict=True)
        if beyond and name not in model.dropped_features
    )


def within_block_change(
    model: KinematicRegression,
    reference: Sequence[OutcomeMeasurement],
    held_out: Sequence[OutcomeMeasurement],
    kinematics: Kinematics,
) -> float:
    """Return the change the regression predicts for one scored pair.

    Args:
        model: Sealed regression of the quantity.
        reference: The pair's shots with the reference shaft.
        held_out: The pair's shots with the held-out shaft.
        kinematics: Features of both.
    """
    names = model.feature_names
    before = model.predict(_rows(reference, kinematics, names)).mean()
    rows = _rows(held_out, kinematics, names)
    return kinematic_regression_change(model, rows, float(before))


def _close(sealed: float, again: float, scale: float) -> bool:
    return math.isclose(sealed, again, rel_tol=0.0, abs_tol=REFIT_TOLERANCE * scale)


def _model_agrees(
    sealed: KinematicRegression, again: KinematicRegression, noise: float
) -> bool:
    fixed = ("feature_names", "dropped_features", "ridge_lambda", "n_calibration_rows")
    if any(getattr(sealed, name) != getattr(again, name) for name in fixed):
        return False
    spreads = again.feature_scale
    return _close(sealed.intercept, again.intercept, noise) and all(
        _close(old, new, scale)
        for name, scales in (
            ("feature_mean", spreads),
            ("feature_scale", spreads),
            ("coefficients", (noise,) * len(spreads)),
        )
        for old, new, scale in zip(
            getattr(sealed, name), getattr(again, name), scales, strict=True
        )
    )


def regressions_agree(
    sealed: Mapping[str, KinematicRegression],
    again: Mapping[str, KinematicRegression],
    noise: Mapping[str, float],
) -> bool:
    """Whether a repeated fit gives the sealed regressions.

    Args:
        sealed: Regressions of the seal by quantity.
        again: The same fit, made now.
        noise: Shot standard deviation by quantity, the scale of an effect.
    """
    if set(sealed) != set(again):
        return False
    absent = set(again) - set(noise)
    if absent:
        raise ContractError(f"no shot noise is known for {sorted(absent)}")
    return all(_model_agrees(sealed[q], again[q], noise[q]) for q in again)
