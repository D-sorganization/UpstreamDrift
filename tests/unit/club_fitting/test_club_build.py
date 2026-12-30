"""Contracts for the SI club build inputs (#18000)."""

import json
import math
from typing import cast

import pytest
from hypothesis import given, strategies as st
from pydantic import ValidationError

from src.shared.python.club_fitting.club_build import (
    ClubBuild,
    ComponentSpec,
    synthetic_build,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("kind", ["driver", "iron7"])
def test_round_trip_and_fixture(kind: str) -> None:
    build = synthetic_build(kind)
    assert ClubBuild.model_validate_json(build.model_dump_json()) == build
    assert build.delivery_model == "replay"
    for component in (build.shaft, build.head, build.grip):
        assert isinstance(component, ComponentSpec)
        assert component.label == "synthetic"
    shaft = build.shaft
    assert 0 < shaft.torque.clamp_span_m <= shaft.stations[-1].s_m
    assert shaft.torque.test_torque_nm > 0 and shaft.torque.twist_rad > 0
    assert shaft.modal_damping_ratios
    assert build.head.insertion_depth_m > 0
    assert 0 < build.grip.centroid_m < build.grip.length_m


@pytest.mark.parametrize(
    ("path", "bad"),
    [
        ("schema_version", "club-build-v0"),
        ("delivery_model", "unknown"),
        ("label", "branded"),
        ("head.label", "measured"),
        ("shaft.brand", "example"),
        ("shaft.stations.0.s_m", 0.01),
        ("shaft.stations.0.ei_nm2", 0),
        ("shaft.stations.1.gj_nm2", -1),
        ("shaft.stations.1.density_kg_m", False),
        ("shaft.modal_damping_ratios", []),
        ("shaft.modal_damping_ratios", [-0.01]),
        ("shaft.torque.clamp_span_m", 2),
        ("shaft.torque.test_torque_nm", 0),
        ("shaft.torque.twist_rad", -1),
        ("grip.mass_kg", 0),
        ("grip.centroid_m", 0.4),
        ("head.cg_m", [0, 0]),
        ("head.hosel_axis", [0, 2, 0]),
        ("head.insertion_depth_m", -1),
        ("butt_trim_m", -0.1),
        ("tip_trim_m", 1.0),
    ],
)
def test_invalid_build(path: str, bad: object) -> None:
    payload = json.loads(synthetic_build("driver").model_dump_json())
    *keys, last = path.split(".")
    target = payload
    for key in keys:
        target = target[int(key) if key.isdigit() else key]
    target[last] = bad
    with pytest.raises(ValidationError):
        ClubBuild.model_validate_json(json.dumps(payload))


def test_no_brand_or_missing_fixture() -> None:
    with pytest.raises(ValueError):
        synthetic_build("custom brand")
    payload = synthetic_build("driver").model_dump()
    del payload["shaft"]["torque"]
    with pytest.raises(ValidationError):
        ClubBuild.model_validate(payload)


@given(st.floats(min_value=0, max_value=1))
def test_interpolation_and_order(fraction: float) -> None:
    shaft = synthetic_build("driver").shaft
    a, b, c = shaft.stations
    x = b.s_m + fraction * (c.s_m - b.s_m)
    sample = shaft.at(x)
    assert sample.s_m == x
    for field in ("ei_nm2", "gj_nm2", "density_kg_m"):
        expected = (1 - fraction) * getattr(b, field) + fraction * getattr(c, field)
        assert getattr(sample, field) == pytest.approx(expected)
    with pytest.raises(ValidationError):
        type(shaft)(**{**shaft.model_dump(), "stations": (a, sample, b)})


@pytest.mark.parametrize("s", [-0.1, 3.0, math.nan, math.inf, True])
def test_no_extrapolation(s: float) -> None:
    with pytest.raises(ValueError):
        synthetic_build("driver").shaft.at(s)


@given(st.floats(min_value=1e-5, max_value=0.1))
def test_tensor_requires_symmetry_and_positive_principal_moments(i: float) -> None:
    head = synthetic_build("driver").head
    data = head.model_dump()
    data["inertia_kg_m2"] = ((i, 0, 0), (0, i, 0), (0, 0, i))
    assert type(head)(**data).inertia_kg_m2[0][0] == i
    for j, k in ((i, 0), (-2 * i, i), (0, 3 * i)):
        data["inertia_kg_m2"] = ((i, j, 0), (j, i, 0), (0, 0, k))
        with pytest.raises(ValidationError):
            type(head)(**data)
    data["inertia_kg_m2"] = ((i, i / 4, 0), (0, i, 0), (0, 0, i))
    with pytest.raises(ValidationError):
        type(head)(**data)


def test_interpolate_nonuniform_density_at_both_ends() -> None:
    shaft = synthetic_build("iron7").shaft
    a, b, c = shaft.stations
    points = (a, b.model_copy(update={"density_kg_m": 0.08}), c)
    profile = type(shaft)(**{**shaft.model_dump(), "stations": points})
    assert profile.at(0) == a and profile.at(c.s_m) == c
    assert profile.at(b.s_m / 2).density_kg_m == pytest.approx(
        (a.density_kg_m + 0.08) / 2
    )


@pytest.mark.parametrize("s", ["0.1", None, 1j])
def test_invalid_station_query_is_a_contract_error(s: object) -> None:
    with pytest.raises(ValueError, match="Station"):
        synthetic_build("iron7").shaft.at(cast(float, s))


@pytest.mark.parametrize("kind", ["driver", "iron7"])
def test_build_supplies_the_assembly_contract(kind: str) -> None:
    from src.shared.python.club_data.assemble import assemble, verify_assembled_club

    build = synthetic_build(kind)
    result = assemble(build)
    assert verify_assembled_club(build, result) == result
    length = build.shaft.stations[-1].s_m
    assert result.trimmed_length_m == length
    assert result.shaft_mass_kg == pytest.approx(
        length * build.shaft.at(0).density_kg_m
    )
    assert result.moi_head_butt_kg_m2 == pytest.approx(
        build.head.inertia_kg_m2[0][0] + build.head.mass_kg * length**2
    )


def test_uniform_assembly_refuses_an_offset_grip() -> None:
    from src.shared.python.club_data.assemble import ClubAssemblyError, assemble

    data = synthetic_build("driver").model_dump()
    data["grip"]["centroid_m"] *= 0.8
    build = ClubBuild.model_validate(data)
    with pytest.raises(ClubAssemblyError, match="uniform grip"):
        assemble(build)
