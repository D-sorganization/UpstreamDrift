"""Synthetic segment checks, independent of captures and equipment."""

from types import MappingProxyType
from unittest.mock import patch

import numpy as np
import pytest

from src.shared.python.body_segment_parameters.de_leva_1996 import table4_row
from src.shared.python.body_segment_parameters.segment_solids import (
    build_segments,
    check_parts,
    check_talus,
)

pytestmark = pytest.mark.unit


@pytest.fixture
def segments():
    return build_segments(1.8, 80.0, {"l": (0.06, 0.06, 0.18), "r": (0.06, 0.06, 0.18)})


def test_talus_rejects_inflated_tensor(segments):
    talus = segments["r_foot"]["volume"]["parts"]["talus"]
    check_talus(talus)
    talus["inertia_com_kg_m2"] = (np.eye(3) * 0.001).tolist()
    with pytest.raises(ValueError, match="talus"):
        check_talus(talus)


@pytest.mark.parametrize("variant", ["volume", "prior"])
def test_bad_split_preserves_mass_but_loses_axial_inertia(segments, variant):
    parent = segments["l_forearm"][variant]
    check_parts(parent)
    for part in parent["parts"].values():
        part["inertia_com_kg_m2"][2][2] *= 0.25
    with pytest.raises(ValueError, match="recombination"):
        check_parts(parent)


def test_closure_and_landmarks(segments):
    for variant in ["volume", "prior"]:
        assert sum(x[variant]["mass_kg"] for x in segments.values()) == pytest.approx(
            80.0
        )
    assert segments["l_hand"]["row"] == "hand_wjc_dac3"
    assert segments["thorax"]["row"] == "upt_cerv_xyph"
    assert segments["r_forearm"]["retain_both"]


@pytest.mark.parametrize("mass", [0.0, float("nan"), float("inf")])
def test_bad_mass(mass):
    with pytest.raises(ValueError):
        build_segments(1.8, mass, {})


@pytest.mark.parametrize("feet", [None, [], "lr"])
def test_feet_must_be_a_mapping(feet):
    with patch(
        "src.shared.python.body_segment_parameters.segment_solids.table4_row",
        wraps=table4_row,
    ) as load_row:
        with pytest.raises(TypeError, match="feet must be a mapping"):
            build_segments(1.8, 80.0, feet)
        load_row.assert_not_called()


@pytest.mark.parametrize("sides", [(), ("l",), ("r",)])
def test_feet_require_both_sides_before_building_segments(sides):
    feet = dict.fromkeys(sides, (0.06, 0.06, 0.18))
    with patch(
        "src.shared.python.body_segment_parameters.segment_solids.table4_row",
        wraps=table4_row,
    ) as load_row:
        with pytest.raises(ValueError, match="feet must contain both 'l' and 'r'"):
            build_segments(1.8, 80.0, feet)
        load_row.assert_not_called()


def test_read_only_feet_mapping(segments):
    feet = MappingProxyType(dict.fromkeys(("l", "r"), (0.06, 0.06, 0.18)))
    assert build_segments(1.8, 80.0, feet) == segments


def test_analytic_volume_and_principal_moments(segments):
    for segment in segments.values():
        volume = segment["volume"]
        length, w0, d0, w1, d1 = volume["dimensions_m"]
        cubic_metres = np.pi * length * (w0 * d0 + w1 * d1) / 8
        assert 900 <= volume["mass_kg"] / cubic_metres <= 1200
        assert volume["com_m"] == pytest.approx(segment["prior"]["com_m"])
        for variant in ("volume", "prior"):
            parent = segment[variant]
            for body in [parent, *parent.get("parts", {}).values()]:
                a, b, c = np.linalg.eigvalsh(body["inertia_com_kg_m2"])
                assert a > 0 and a + b >= c


def test_impossible_ankle_location():
    with pytest.raises(ValueError, match="foot landmarks"):
        build_segments(1.8, 80.0, {"l": (0.06, 0.01, 0.18), "r": (0.06, 0.06, 0.18)})
