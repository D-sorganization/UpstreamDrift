"""Holm step-down adjustment for the CF/CP WP-3 screen family (#16013).

One pure function, shared by ``cf_cp_inference.holm_reject_family``, which
computes the adjustment, and ``HolmFamilyVerdict``, which refuses any published
``adjusted_p`` that is not exactly this transform of its own ``raw_p``. Keeping
the arithmetic in one place means a verdict is checked against the same
step-down that produced it, not a second copy that could drift.
"""

from __future__ import annotations

import math
from collections.abc import Mapping


def holm_step_down(raw_p: Mapping[str, float]) -> dict[str, float]:
    """Return Holm-adjusted p-values for ``raw_p``.

    Preconditions: ``raw_p`` is non-empty and every value is a finite
    probability in ``[0, 1]``. Postcondition: each adjusted value is
    ``min(1, max over ranks <= r of (m - rank) * p)``, ordered by ``(p, name)``,
    so the result is monotone in the raw ordering, never below its raw value,
    and capped at 1.
    """
    if not raw_p:
        raise ValueError("raw_p must not be empty")
    pairs: list[tuple[float, str]] = []
    for name, value in raw_p.items():
        p = float(value)
        if not (math.isfinite(p) and 0.0 <= p <= 1.0):
            raise ValueError(f"raw_p[{name!r}] must be in [0, 1], got {value!r}")
        pairs.append((p, name))
    pairs.sort()
    m = len(pairs)
    adjusted: dict[str, float] = {}
    running = 0.0
    for rank, (p, name) in enumerate(pairs):
        running = max(running, (m - rank) * p)
        adjusted[name] = min(1.0, running)
    return adjusted


def require_holm_adjustment(
    raw_p: Mapping[str, float], adjusted_p: Mapping[str, float]
) -> None:
    """Refuse ``adjusted_p`` unless it is exactly ``holm_step_down(raw_p)``.

    A verdict that re-derives ``rejected`` from ``adjusted_p`` alone can claim
    four family-wise rejections where the step-down over the same screens
    supports one, and publish an adjusted 0 no raw p-value reaches (PR #16030
    review). Binding the two closes that: the raw numbers travel with the
    verdict and the adjustment is recomputed from them here.
    """
    if set(raw_p) != set(adjusted_p):
        raise ValueError(
            "Holm verdict raw_p must name exactly the screens in adjusted_p, "
            "so the correction can be recomputed from the record"
        )
    expected = holm_step_down(raw_p)
    if dict(adjusted_p) != expected:
        raise ValueError(
            "Holm verdict adjusted_p is not the Holm step-down of its raw_p: "
            f"expected {expected}, got {dict(adjusted_p)}"
        )
