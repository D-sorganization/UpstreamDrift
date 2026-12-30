"""Conservation, analytic cantilever and refinement tests."""

import math
from dataclasses import replace

import pytest
from hypothesis import given, strategies as st

from src.shared.python.club_fitting.assembly import assemble
from src.shared.python.club_fitting.club_build import synthetic_build
from src.shared.python.club_fitting.shaft_links import discretize, rank_gate

pytestmark = pytest.mark.unit


@given(st.integers(1, 40))
def test_conservation(n: int) -> None:
    build = synthetic_build("driver")
    stations = tuple(
        p.model_copy(update={"density_kg_m": v})
        for p, v in zip(build.shaft.stations, (0.04, 0.1, 0.06), strict=True)
    )
    shaft = build.shaft.model_copy(update={"stations": stations})
    club = assemble(
        build.model_copy(
            update={"shaft": shaft, "butt_trim_m": 0.017, "tip_trim_m": 0.033}
        )
    )
    links = discretize(club, n)
    assert len(links) == n
    grip, head = build.grip, build.head
    length = club.stations[-1].s_m
    assert sum(link.mass_kg for link in links) == pytest.approx(
        club.mass_kg - grip.mass_kg - head.mass_kg, rel=1e-12
    )
    assert sum(link.mass_kg * link.centroid_m for link in links) == pytest.approx(
        club.mass_kg * club.balance_m
        - grip.mass_kg * grip.centroid_m
        - head.mass_kg * length,
        rel=1e-12,
    )
    assert sum(
        link.inertia_kg_m2 + link.mass_kg * link.centroid_m**2 for link in links
    ) == pytest.approx(
        club.butt_x_moi_kg_m2
        - grip.mass_kg * grip.centroid_m**2
        - head.mass_kg * length**2
        - head.inertia_kg_m2[0][0],
        rel=1e-12,
    )


@pytest.mark.parametrize("n", [1, 4, 12])
def test_cantilever(n: int) -> None:
    club = assemble(synthetic_build("iron7"))
    uniform = tuple(
        p.model_copy(update={"ei_nm2": 40.0, "gj_nm2": 20.0}) for p in club.stations
    )
    links = discretize(replace(club, stations=uniform), n)
    length = uniform[-1].s_m
    assert sum(1 / link.twist_nm_rad for link in links) == pytest.approx(length / 20)
    assert sum(1 / link.bend_nm_rad for link in links) == pytest.approx(length / 40)
    assert sum(link.tip_compliance_m_n for link in links) == pytest.approx(
        length**3 / 120
    )


def test_rank_gate() -> None:
    assert rank_gate((1, 2), (3, 2)) == "unresolved"
    assert rank_gate((1, 2), (2, 3)) == "second"
    assert rank_gate((3, 2), (3, 2)) == "first"
    assert rank_gate((3, 3), (3, 2)) == "tie"
    assert rank_gate((3, 2), (3, 2), uncertainty=0.5) == "tie"
    with pytest.raises(ValueError):
        rank_gate((math.nan, 2), (1, 2))
    with pytest.raises(ValueError):
        discretize(assemble(synthetic_build("driver")), 0)


def test_automatic_refinement() -> None:
    from src.shared.python.club_fitting.shaft_links import compare_clubs

    driver = assemble(synthetic_build("driver"))
    iron = assemble(synthetic_build("iron7"))
    assert (
        compare_clubs(driver, iron, lambda links: links[-1].end_m * (8 - len(links)))
        == "unresolved"
    )
