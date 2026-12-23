"""Headless receipt: the palm fold measured against the thumb wrap bound (#15270).

The palm fold joint is already in the skinned hand. This module measures the
grip it gives and records the measurement in a receipt; it does not change the
fold. The bounds are the owner's settings in
``scripts/config/hand_visual_quality.json``: ``min_thumb_wrap_share`` (median
station of the lead thumb's outer half in contact with the trail palm),
``max_corrective_shift_m`` (skin off its bones) and
``pair_penetration_tolerance_m`` (hands inside each other), plus the station
count of ``palm_wrap_receipt_15270``. None is hard-coded here.

Fail closed: an observation that cannot be scored (empty, non-finite, a share
outside ``[0, 1]``) raises; a thumb cut into too few stations is recorded as a
failure, not skipped. No receipt is ever a qualification: the eight-view
visual scoring needs the owner panel, so ``qualified`` is always ``False`` and
the best status is :data:`STATUS_VISUAL_PENDING`. Every check is an explicit
``raise``, so it holds under ``python -O``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.shared.python.model_appearance.hand_backends.qa import (
    hand_pair_penetration_m,
    skinning_residual_m,
    thumb_wrap_shares,
)
from src.shared.python.model_appearance.hand_backends.types import HandVisualResult

ISSUE = 15270
RECEIPT_BLOCK = "palm_wrap_receipt_15270"
STATUS_FAILS_BOUNDS = "fails_numeric_bounds"
STATUS_VISUAL_PENDING = "numeric_bounds_met_visual_review_pending"
VISUAL_REVIEW = "not_performed"


def _real(name: str, value: object) -> float:
    """``value`` as a finite float; ``bool`` and non-numbers are a ``TypeError``."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {out}")
    return out


def _non_negative(name: str, value: object) -> float:
    out = _real(name, value)
    if out < 0.0:
        raise ValueError(f"{name} must not be negative, got {out}")
    return out


def _positive(name: str, value: object) -> float:
    out = _real(name, value)
    if out <= 0.0:
        raise ValueError(f"{name} must be positive, got {out}")
    return out


def _setting(raw: Mapping[str, Any], key: str) -> object:
    if key not in raw:
        raise ValueError(f"hand visual quality settings are missing {key}")
    return raw[key]


@dataclass(frozen=True)
class PalmWrapBounds:
    """The owner's bounds the receipt measures against; build with
    :meth:`from_quality`."""

    min_thumb_wrap_share: float
    max_corrective_shift_m: float
    max_penetration_m: float
    min_wrap_stations: int

    @classmethod
    def from_quality(cls, raw: Mapping[str, Any]) -> PalmWrapBounds:
        """Read and validate the bounds. Missing keys and bad values raise.

        Postcondition: the share is in ``(0, 1]``, the lengths are positive
        and at least one station is required.
        """
        share = _positive("min_thumb_wrap_share", _setting(raw, "min_thumb_wrap_share"))
        if share > 1.0:
            raise ValueError(f"min_thumb_wrap_share must be at most 1, got {share}")
        block = _setting(raw, RECEIPT_BLOCK)
        if not isinstance(block, Mapping):
            raise TypeError(f"{RECEIPT_BLOCK} must be a mapping")
        stations = _setting(block, "min_wrap_stations")
        if isinstance(stations, bool) or not isinstance(stations, int):
            raise TypeError("min_wrap_stations must be an integer")
        if stations < 1:
            raise ValueError(f"min_wrap_stations must be at least 1, got {stations}")
        return cls(
            min_thumb_wrap_share=share,
            max_corrective_shift_m=_positive(
                "max_corrective_shift_m", _setting(raw, "max_corrective_shift_m")
            ),
            max_penetration_m=_positive(
                "pair_penetration_tolerance_m",
                _setting(raw, "pair_penetration_tolerance_m"),
            ),
            min_wrap_stations=stations,
        )


@dataclass(frozen=True)
class PalmWrapObservation:
    """What was measured on one grip pair; values are checked on creation."""

    wrap_shares: tuple[float, ...]
    skin_shift_m: float
    penetration_m: float
    fold_max_deg: float

    def __post_init__(self) -> None:
        """Fail closed: NaN would make every bound comparison silently false."""
        if not isinstance(self.wrap_shares, tuple) or not self.wrap_shares:
            raise ValueError("wrap_shares must be a non-empty tuple")
        for i, share in enumerate(self.wrap_shares):
            if _non_negative(f"wrap_shares[{i}]", share) > 1.0:
                raise ValueError(f"wrap_shares[{i}] must be at most 1, got {share}")
        _non_negative("skin_shift_m", self.skin_shift_m)
        _non_negative("penetration_m", self.penetration_m)
        _non_negative("fold_max_deg", self.fold_max_deg)


@dataclass(frozen=True)
class PalmWrapReceipt:
    """The measurement against the bounds. Never a qualification."""

    wrap_shares: tuple[float, ...]
    median_wrap_share: float
    min_thumb_wrap_share: float
    station_count: int
    stations_below_bound: int
    skin_shift_m: float
    max_corrective_shift_m: float
    penetration_m: float
    max_penetration_m: float
    fold_max_deg: float
    failures: tuple[str, ...]

    @property
    def status(self) -> str:
        """``fails_numeric_bounds`` when any bound is missed, else visual pending."""
        return STATUS_FAILS_BOUNDS if self.failures else STATUS_VISUAL_PENDING

    @property
    def qualified(self) -> bool:
        """Always ``False``: the eight-view visual scoring is not part of it."""
        return False

    def to_dict(self) -> dict[str, object]:
        """JSON-ready record of the receipt."""
        return {
            "issue": ISSUE,
            "status": self.status,
            "qualified": self.qualified,
            "visual_review": VISUAL_REVIEW,
            "wrap_shares": list(self.wrap_shares),
            "median_wrap_share": self.median_wrap_share,
            "min_thumb_wrap_share": self.min_thumb_wrap_share,
            "station_count": self.station_count,
            "stations_below_bound": self.stations_below_bound,
            "skin_shift_m": self.skin_shift_m,
            "max_corrective_shift_m": self.max_corrective_shift_m,
            "penetration_m": self.penetration_m,
            "max_penetration_m": self.max_penetration_m,
            "fold_max_deg": self.fold_max_deg,
            "failures": list(self.failures),
        }


def observe_palm_wrap(
    lead: HandVisualResult,
    trail: HandVisualResult,
    *,
    fold_max_deg: float,
    quality: Mapping[str, Any],
) -> PalmWrapObservation:
    """Measure a grip pair with the shared QA measures; nothing is changed.

    ``lead`` and ``trail`` share one frame (``build_grip_hands``);
    ``fold_max_deg`` is the palm fold setting they were built with.
    """
    shares = thumb_wrap_shares(
        lead,
        trail,
        station_m=_positive(
            "thumb_channel_station_m", _setting(quality, "thumb_channel_station_m")
        ),
        contact_m=_positive(
            "thumb_wrap_contact_m", _setting(quality, "thumb_wrap_contact_m")
        ),
    )
    return PalmWrapObservation(
        wrap_shares=tuple(float(s) for s in shares),
        skin_shift_m=skinning_residual_m(trail),
        penetration_m=hand_pair_penetration_m(lead, trail),
        fold_max_deg=_real("fold_max_deg", fold_max_deg),
    )


def judge_palm_wrap(
    observation: PalmWrapObservation, bounds: PalmWrapBounds
) -> PalmWrapReceipt:
    """Compare the observation with every bound and record each one missed.

    Postcondition: ``failures`` names every bound not met; the receipt is
    never ``qualified``.
    """
    if not isinstance(observation, PalmWrapObservation):
        raise TypeError("observation must be a PalmWrapObservation")
    if not isinstance(bounds, PalmWrapBounds):
        raise TypeError("bounds must be a PalmWrapBounds")
    shares = observation.wrap_shares
    median = float(np.median(shares))
    failures = []
    if len(shares) < bounds.min_wrap_stations:
        failures.append(
            f"thumb cut into {len(shares)} stations < {bounds.min_wrap_stations}"
        )
    if median < bounds.min_thumb_wrap_share:
        failures.append(
            f"median wrap share {median:.3f} < {bounds.min_thumb_wrap_share:.3f}"
        )
    if observation.skin_shift_m > bounds.max_corrective_shift_m:
        failures.append(
            f"skin {observation.skin_shift_m * 1e3:.2f} mm off its bones > "
            f"{bounds.max_corrective_shift_m * 1e3:.2f} mm"
        )
    if observation.penetration_m > bounds.max_penetration_m:
        failures.append(
            f"hands overlap {observation.penetration_m * 1e3:.2f} mm > "
            f"{bounds.max_penetration_m * 1e3:.2f} mm"
        )
    return PalmWrapReceipt(
        wrap_shares=shares,
        median_wrap_share=median,
        min_thumb_wrap_share=bounds.min_thumb_wrap_share,
        station_count=len(shares),
        stations_below_bound=sum(s < bounds.min_thumb_wrap_share for s in shares),
        skin_shift_m=observation.skin_shift_m,
        max_corrective_shift_m=bounds.max_corrective_shift_m,
        penetration_m=observation.penetration_m,
        max_penetration_m=bounds.max_penetration_m,
        fold_max_deg=observation.fold_max_deg,
        failures=tuple(failures),
    )
