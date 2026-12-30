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
regression" into nothing, so the quantity is blocked (:func:`unusable_features`). The
same holds if one golfer of several has a constant column. Both are known from
calibration data alone, so they are reported before the seal. A feature with one single
value in both visits of every scored pair has the same effect and is found when the
pairs are formed (:func:`unchanged_features`).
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
    "far_features",
    "feature_spreads",
    "fit_study_regressions",
    "regressions_agree",
    "unchanged_features",
    "unusable_features",
    "within_block_change",
]

Kinematics = Mapping[str, Mapping[str, float]]
#: Mean and standard deviation of every feature over one golfer's calibration shots.
Spread = tuple[NDArray[np.float64], NDArray[np.float64]]

#: Median absolute deviation to standard deviation of a normal distribution.
_MAD_TO_SD: Final = 1.482602218505602
#: Distance from the median of its shaft, in such standard deviations, beyond which a
#: calibration shot does not count in the spread. Of normal shots it leaves out fewer
#: than one in a million, and of normal shots recorded in steps of two standard
#: deviations or less about as few.
_WILD: Final = 5.0
#: If most shots lie exactly on the median of their shaft, their median distance is
#: zero although the feature varies: it was recorded in steps of more than about one
#: standard deviation. Then this quantile of the distances gives the scale. If it is zero
#: as well, fewer than one shot in ten lies off its median, and only the difference
#: between the shafts is left.
_COARSE_QUANTILE: Final = 0.9
#: With such steps that quantile is one step. A cell copied into most rows leaves the
#: others where they were, at any distance, so the quantile is then many times the
#: smallest distances. Halfway between one step and two, relative to a step. With a few
#: dozen shots of a golfer the quantile reaches two steps by chance now and then, which
#: blocks an honest study at the seal; a wider limit would miss copied cells. The rates
#: are in tests/unit/prediction_validation/test_coarse_feature_rates.py.
_ONE_STEP: Final = 1.5
#: Distance from the median that a normal value exceeds with one minus that quantile, in
#: standard deviations.
_COARSE_TO_SD: Final = 1.6448536269514722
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
    regressions: Mapping[str, KinematicRegression], spreads: Mapping[str, Spread]
) -> dict[str, str]:
    """Return which quantities have no regression baseline, naming the feature.

    Either the regression dropped a feature, because it varies for no golfer, or it has
    no spread for one golfer, so that every visit of that golfer would be too far. Both
    follow from calibration data.

    Args:
        regressions: Regressions by quantity.
        spreads: Result of :func:`feature_spreads` for the same features.
    """
    reasons = {}
    for quantity, model in regressions.items():
        found = [
            f"the registered kinematic feature {name} does not vary from shot to shot "
            "in the calibration data"
            for name in model.dropped_features
        ]
        for golfer, (_, deviation) in spreads.items():
            found += [
                f"the registered kinematic feature {name} has one value in most "
                f"calibration shots of golfer {golfer}, more than its recording step "
                "explains, so it has no spread"
                for name, size in zip(
                    model.feature_names, deviation.tolist(), strict=True
                )
                if not size and name not in model.dropped_features
            ]
        if found:
            reasons[quantity] = (
                f"{quantity}: {'; '.join(found)}, so there is no regression baseline"
            )
    return reasons


def unchanged_features(
    pairs: Sequence[tuple[Sequence[OutcomeMeasurement], Sequence[OutcomeMeasurement]]],
    kinematics: Kinematics,
    names: Sequence[str],
) -> dict[str, tuple[str, ...]]:
    """Return, by golfer, the features with one value in both visits of every pair.

    One cell was copied down the column, or one value was entered for the whole of each
    block. The regression would then predict no change for every pair, and beating it
    would mean nothing. Only the scored shots count, because no other shot reaches the
    baseline. Equal means of shots that vary are not enough: with few pairs of a golfer
    and a coarse step they happen by chance.

    Args:
        pairs: Scored shots of the reference and of the held-out visit of every pair of
            one quantity.
        kinematics: Features of these shots.
        names: Registered features.
    """
    still: dict[str, NDArray[np.bool_]] = {}
    for reference, held_out in pairs:
        both = _rows((*reference, *held_out), kinematics, names)
        same = np.ptp(both, axis=0) <= _CONSTANT * np.abs(both).max(axis=0)
        golfer = reference[0].subject_id
        still[golfer] = still.get(golfer, np.ones_like(same)) & same
    return {
        golfer: tuple(n for n, same in zip(names, flags.tolist(), strict=True) if same)
        for golfer, flags in still.items()
        if flags.any()
    }


def _coarse_scale(distance: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the scale of features recorded in coarse steps, or zero.

    Not a number if fewer than one shot in ten lies off the median of its shaft.
    """
    far = np.quantile(distance, _COARSE_QUANTILE, axis=0)
    moved = np.where(distance > 0.0, distance, np.nan)
    moved[:, ~(distance > 0.0).any(axis=0)] = 0.0
    step = np.nanquantile(moved, 1.0 - _COARSE_QUANTILE, axis=0)
    scale = np.where(far <= _ONE_STEP * step, far / _COARSE_TO_SD, 0.0)
    return np.where(far > 0.0, scale, np.nan)


def feature_spreads(
    calibration: Sequence[OutcomeMeasurement],
    kinematics: Kinematics,
    names: Sequence[str],
) -> dict[str, Spread]:
    """Return mean and spread of every feature over each golfer's calibration shots.

    The spread is the standard deviation over all shafts, without wild shots: those
    further from the median of their shaft than :data:`_WILD` standard deviations,
    which the median absolute deviation from these medians gives. For normal shots it
    is the plain standard deviation, but no single shot can widen it by much. The median
    absolute deviation itself is not used as the spread, because it varies more from
    study to study, and because over all shafts at once it would ignore how far the
    golfer's swing follows the shaft.

    A feature recorded in coarse steps can lie on the median in more than half of the
    shots. The median deviation is then zero, and the 90th percentile of the distances
    gives the scale instead. That is less robust: wild shots cannot widen the spread
    while they are fewer than one in ten, against one in two otherwise.

    If fewer than one shot in ten lies off the median of its shaft, nothing tells
    variation from wild shots. Only the shots on the median count then, so the spread is
    that between the shafts, and exactly zero if they share one value. It is also
    exactly zero if more shots lie off the median, but not one step away: no step
    explains the repeated value then, and one cell was probably copied into most rows.
    :func:`unusable_features` blocks a spread of zero before the seal.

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
        distance[distance <= _CONSTANT * np.abs(values).max(axis=0)] = 0.0
        scale = _MAD_TO_SD * np.median(distance, axis=0)
        scale = np.where(scale > 0.0, scale, _coarse_scale(distance))
        between = np.isnan(scale)
        kept = distance <= _WILD * np.where(between, 0.0, scale)
        deviation = values.std(axis=0, where=kept)
        varies = deviation > _CONSTANT * np.abs(values).max(axis=0)
        spreads[golfer] = (
            values.mean(axis=0, where=kept),
            np.where((scale > 0.0) | (between & varies), deviation, 0.0),
        )
    return spreads


def far_features(
    model: KinematicRegression,
    visit: Sequence[OutcomeMeasurement],
    kinematics: Kinematics,
    spread: Spread,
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
