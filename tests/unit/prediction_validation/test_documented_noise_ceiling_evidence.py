"""What a registered noise ceiling costs and what it stops, recomputed (#17175).

The owner chooses the ceiling of each quantity as a multiple of its true noise, as far
as that is known. The draft pre-registration, the runbook and manual chapter 72 quote
the numbers here; each is written once. As in
``test_documented_magnitude_and_noise_evidence.py`` they come from
:data:`REFERENCE_STUDIES` simulated studies, and the tests recompute them with fewer
from other seeds, or compare them with theory where that is exact.

A model is off by a constant offset on both shafts, in standard deviations of a
measured change. Its true change is large, so that it beats both baselines and its own
double: the accuracy and coverage gates alone decide, and these are the ones that a
large noise estimate loosens.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Final

import numpy as np
import pytest
from scipy.stats import chi2, f

from tests.unit.prediction_validation.gate_simulation_fixtures import (
    QUANTITIES,
    SEED,
    SHOTS,
    STUDIES,
    FloatArray,
    check_rate,
    gates_on_noise,
)
from tests.unit.prediction_validation.paired_study_fixtures import SPARE

pytestmark = [pytest.mark.unit, pytest.mark.slow]

#: Ceiling over the true standard deviation of a null change.
MULTIPLES: Final = (1.25, 1.5, 2.0)
OFFSETS: Final = (1.5, 2.0)
_CHUNK: Final = 20_000

#: By ``(degrees of freedom, multiple)``: percent of honest studies in which one
#: quantity is blocked by the ceiling, and in which any of seven independent ones is.
HONEST_BLOCKED: Final[Mapping[tuple[int, float], tuple[float, float]]] = {
    (12, 1.25): (9.47, 50.18),
    (12, 1.5): (0.77, 5.29),
    (12, 2.0): (0.0, 0.0),
    (24, 1.25): (3.90, 24.30),
    (24, 1.5): (0.04, 0.30),
    (24, 2.0): (0.0, 0.0),
}
#: By the same key: percent of studies in which a model that is off by 1.5 and by 2
#: noise SDs passes when the estimated noise is exactly at the ceiling. A smaller
#: estimate passes it less often, so nothing that inflates the noise can do better.
AT_THE_CEILING: Final[Mapping[tuple[int, float], tuple[float, float]]] = {
    (12, 1.25): (88.5, 32.2),
    (12, 1.5): (99.6, 84.7),
    (12, 2.0): (100.0, 100.0),
    (24, 1.25): (81.7, 22.2),
    (24, 1.5): (98.9, 74.9),
    (24, 2.0): (100.0, 100.0),
}
#: Pass rate of the same models with an honest noise estimate, by degrees of freedom.
HONEST_PASS: Final[Mapping[int, tuple[float, float]]] = {
    12: (38.8, 9.3),
    24: (32.2, 4.1),
}
#: Two spare shots per visit left out in every repeat block so that its two visits
#: move apart, by repeat blocks: mean noise estimate over truth, then passes of these
#: models without a ceiling. No repeat block is lost.
CHOSEN_SHOTS: Final[Mapping[int, tuple[float, tuple[float, float]]]] = {
    12: (2.04, (100.0, 99.8)),
    24: (2.04, (100.0, 99.9)),
}
#: The same choice under a ceiling, by ``(repeat blocks, multiple)``: percent of
#: studies that are blocked, and passes of these models.
CHOSEN_UNDER_CEILING: Final[
    Mapping[tuple[int, float], tuple[float, tuple[float, float]]]
] = {
    (12, 1.25): (100.0, (0.0, 0.0)),
    (12, 1.5): (100.0, (0.0, 0.0)),
    (12, 2.0): (57.0, (42.9, 42.8)),
    (24, 1.25): (100.0, (0.0, 0.0)),
    (24, 1.5): (100.0, (0.0, 0.0)),
    (24, 2.0): (62.2, (37.8, 37.8)),
}


def _rng(*key: int) -> np.random.Generator:
    return np.random.default_rng([SEED, 11, *key])


def at_the_ceiling(
    rng: np.random.Generator, degrees: int, multiple: float, offset: float, studies: int
) -> float:
    """Return the pass rate when every study estimates exactly the ceiling."""
    sizes = [_CHUNK] * (studies // _CHUNK)
    passed = sum(
        int(gates_on_noise(rng, np.full(n, multiple), degrees, offset).sum())
        for n in sizes
    )
    return passed / studies


def chosen_noise(
    rng: np.random.Generator, repeat_blocks: int, studies: int
) -> Iterator[FloatArray]:
    """Yield estimated over true noise when the worst spare shots are left out.

    In every repeat block one visit loses its lowest and the other its highest shots,
    whichever way round moves them further apart.
    """
    for _ in range(studies // _CHUNK):
        shots = rng.normal(size=(_CHUNK, repeat_blocks, 2, SHOTS + SPARE))
        shots.sort(axis=-1)
        high = shots[..., SPARE:].mean(axis=-1)
        low = shots[..., :SHOTS].mean(axis=-1)
        changes = np.maximum(high[:, :, 1] - low[:, :, 0], high[:, :, 0] - low[:, :, 1])
        yield np.sqrt((changes**2).mean(axis=1) * SHOTS / 2.0)


def chosen_rates(
    rng: np.random.Generator,
    repeat_blocks: int,
    offset: float,
    multiple: float | None,
    studies: int,
) -> tuple[float, float, float]:
    """Return mean noise ratio, share blocked and share passed after that choice."""
    total = blocked = passed = 0.0
    for sd in chosen_noise(rng, repeat_blocks, studies):
        admitted = np.ones(len(sd), bool) if multiple is None else sd <= multiple
        total += float(sd.sum())
        blocked += float((~admitted).sum())
        passed += float(
            (gates_on_noise(rng, sd, repeat_blocks, offset) & admitted).sum()
        )
    return total / studies, blocked / studies, passed / studies


@pytest.mark.parametrize(("degrees", "multiple"), sorted(HONEST_BLOCKED))
def test_how_often_the_ceiling_blocks_an_honest_quantity(
    degrees: int, multiple: float
) -> None:
    one = float(chi2.sf(degrees * multiple**2, degrees))
    any_of_seven = 1.0 - (1.0 - one) ** len(QUANTITIES)
    documented = HONEST_BLOCKED[degrees, multiple]
    assert (100 * one, 100 * any_of_seven) == pytest.approx(documented, abs=0.0051)
    squares = _rng(1, degrees).normal(size=(STUDIES, degrees)) ** 2
    found = float((np.sqrt(squares.mean(axis=1)) > multiple).mean())
    check_rate(found, 100 * one, (degrees, multiple))


@pytest.mark.parametrize(
    ("degrees", "factor", "documented"),
    [
        (12, 1.25, 22.5),
        (12, 1.5, 8.7),
        (12, 2.0, 1.2),
        (24, 1.25, 14.1),
        (24, 1.5, 2.6),
        (24, 2.0, 0.1),
    ],
)
def test_how_often_a_pilot_ceiling_blocks_an_honest_quantity(
    degrees: int, factor: float, documented: float
) -> None:
    # Study over pilot mean square is F(degrees, degrees) for the same true noise.
    exact = float(f.sf(factor**2, degrees, degrees))
    assert 100 * exact == pytest.approx(documented, abs=0.051)


@pytest.mark.parametrize("offset", OFFSETS)
@pytest.mark.parametrize(("degrees", "multiple"), sorted(AT_THE_CEILING))
def test_the_largest_pass_rate_of_a_wrong_model_under_the_ceiling(
    degrees: int, multiple: float, offset: float
) -> None:
    rng = _rng(2, degrees)
    found = at_the_ceiling(rng, degrees, multiple, offset, STUDIES)
    documented = AT_THE_CEILING[degrees, multiple][OFFSETS.index(offset)]
    check_rate(found, documented, (degrees, multiple, offset))
    less = at_the_ceiling(rng, degrees, 0.9 * multiple, offset, STUDIES)
    assert less < found


@pytest.mark.parametrize("offset", OFFSETS)
@pytest.mark.parametrize("degrees", sorted(HONEST_PASS))
def test_the_pass_rate_of_a_wrong_model_with_honest_noise(
    degrees: int, offset: float
) -> None:
    rng = _rng(3, degrees)
    squares = rng.normal(size=(STUDIES, degrees)) ** 2
    sd = np.sqrt(squares.mean(axis=1))
    found = float(gates_on_noise(rng, sd, degrees, offset).mean())
    check_rate(found, HONEST_PASS[degrees][OFFSETS.index(offset)], (degrees, offset))


@pytest.mark.parametrize("offset", OFFSETS)
@pytest.mark.parametrize("repeat_blocks", sorted(CHOSEN_SHOTS))
def test_what_two_chosen_spare_shots_per_visit_do(
    repeat_blocks: int, offset: float
) -> None:
    rng = _rng(4, repeat_blocks)
    ratio, _, passed = chosen_rates(rng, repeat_blocks, offset, None, STUDIES)
    documented, rates = CHOSEN_SHOTS[repeat_blocks]
    assert ratio == pytest.approx(documented, abs=0.006)
    check_rate(passed, rates[OFFSETS.index(offset)], (repeat_blocks, offset))


@pytest.mark.parametrize("offset", OFFSETS)
@pytest.mark.parametrize(("repeat_blocks", "multiple"), sorted(CHOSEN_UNDER_CEILING))
def test_what_the_ceiling_does_to_that_choice(
    repeat_blocks: int, multiple: float, offset: float
) -> None:
    rng = _rng(5, repeat_blocks)
    key = (repeat_blocks, multiple)
    _, blocked, passed = chosen_rates(rng, repeat_blocks, offset, multiple, STUDIES)
    share, rates = CHOSEN_UNDER_CEILING[key]
    check_rate(blocked, share, key)
    check_rate(passed, rates[OFFSETS.index(offset)], (*key, offset))
