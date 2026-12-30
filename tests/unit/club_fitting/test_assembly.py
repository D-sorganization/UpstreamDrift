"""Independent bench calculations for a uniform one-metre synthetic blank."""

import json
from pathlib import Path

import pytest
from hypothesis import given, strategies as st

from src.shared.python.club_fitting.club_build import ClubBuild, synthetic_build
from src.shared.python.club_fitting.assembly import assemble


pytestmark = pytest.mark.unit


def bench() -> ClubBuild:
    build = synthetic_build("driver").model_dump()
    data = json.loads(Path(__file__).with_name("assembly_bench.json").read_text())
    build["shaft"]["stations"] = tuple(data["stations"])
    build["grip"].update(mass_kg=0.05, centroid_m=0.1)
    build["head"].update(
        mass_kg=0.2, inertia_kg_m2=((0.001, 0, 0), (0, 0.001, 0), (0, 0, 0.001))
    )
    return ClubBuild.model_validate(build)


def test_uniform_bench() -> None:
    build = bench()
    result = assemble(build)
    assert result.mass_kg == pytest.approx(0.35)
    assert result.balance_m == pytest.approx(0.255 / 0.35)
    assert result.butt_x_moi_kg_m2 == pytest.approx(0.1 / 3 + 0.0005 + 0.201)
    assert result.swingweight_d0_points == pytest.approx(
        ((255 / 0.0254 - 350 * 14) / 28.349523125 - 213.5) / 1.75
    )
    assert result == assemble(build)
    assert result.delivery_model == "replay"


@given(st.floats(0, 0.25), st.floats(0, 0.25))
def test_trim(butt: float, tip: float) -> None:
    build = bench().model_copy(update={"butt_trim_m": butt, "tip_trim_m": tip})
    club = assemble(build)
    length = 1 - butt - tip
    assert club.stations[0].s_m == 0
    assert club.stations[-1].s_m == pytest.approx(length)
    assert club.stations[0].ei_nm2 == pytest.approx(60 - 40 * butt)
    assert club.stations[-1].gj_nm2 == pytest.approx(10 + 10 * tip)
    assert club.mass_kg == pytest.approx(0.25 + 0.1 * length)
    assert club.mass_kg * club.balance_m == pytest.approx(
        0.005 + 0.05 * length**2 + 0.2 * length
    )
    assert club.butt_x_moi_kg_m2 == pytest.approx(
        0.0015 + 0.1 * length**3 / 3 + 0.2 * length**2
    )


def test_taper() -> None:
    build = bench()
    first, last = build.shaft.stations
    shaft = build.shaft.model_copy(
        update={"stations": (first, last.model_copy(update={"density_kg_m": 0.2}))}
    )
    club = assemble(build.model_copy(update={"shaft": shaft}))
    assert club.mass_kg == pytest.approx(0.4)
    assert club.mass_kg * club.balance_m == pytest.approx(0.205 + 0.05 + 0.1 / 3)
    assert club.butt_x_moi_kg_m2 == pytest.approx(0.2015 + 0.1 / 3 + 0.025)


def test_invalid_cut() -> None:
    with pytest.raises(ValueError):
        assemble(bench().model_copy(update={"tip_trim_m": 1.0}))
