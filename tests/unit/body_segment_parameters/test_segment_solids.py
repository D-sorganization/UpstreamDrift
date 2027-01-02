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


@pytest.mark.parametrize(
    "stature_m,body_kg", [(True, 80.0), (1.8, True), (False, 80.0)]
)
def test_bool_anthropometry_rejected(stature_m, body_kg):
    with pytest.raises(TypeError, match="bool"):
        build_segments(
            stature_m,
            body_kg,
            {"l": (0.06, 0.06, 0.18), "r": (0.06, 0.06, 0.18)},
        )


def _parent_with_com_offset(offset):
    from src.shared.python.model_generation.inertia.primitives import combine_inertias

    parts = {
        "a": {
            "mass_kg": 1.0,
            "com_m": [0.0, 0.0, 0.0],
            "inertia_com_kg_m2": np.eye(3).tolist(),
        },
        "b": {
            "mass_kg": 1.0,
            "com_m": [0.0, 0.0, 10.0],
            "inertia_com_kg_m2": np.eye(3).tolist(),
        },
    }
    keys = ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")
    items = [
        (
            dict(
                zip(
                    keys, np.eye(3)[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]], strict=True
                )
            ),
            p["mass_kg"],
            tuple(p["com_m"]),
        )
        for p in parts.values()
    ]
    total = combine_inertias(items)
    tensor = [
        [total["ixx"], total["ixy"], total["ixz"]],
        [total["ixy"], total["iyy"], total["iyz"]],
        [total["ixz"], total["iyz"], total["izz"]],
    ]
    return {
        "mass_kg": 2.0,
        "com_m": [0.0, 0.0, 5.0 + offset],
        "inertia_com_kg_m2": tensor,
        "parts": parts,
    }


def test_com_tolerance_scales_with_segment_length():
    # Segment spans 10 m, so atol = 1e-10 * 10 = 1e-9 covers 5e-10.
    check_parts(_parent_with_com_offset(5e-10))


def test_com_tolerance_still_rejects_beyond_scaled_length():
    with pytest.raises(ValueError, match="recombination"):
        check_parts(_parent_with_com_offset(2e-9))


def _concentric_parent():
    parts = {
        name: {
            "mass_kg": 1.0,
            "com_m": [0.0, 0.0, 0.3],
            "inertia_com_kg_m2": np.eye(3).tolist(),
        }
        for name in ("a", "b")
    }
    return {
        "mass_kg": 2.0,
        "com_m": [0.0, 0.0, 0.1 + 0.2],
        "inertia_com_kg_m2": (2 * np.eye(3)).tolist(),
        "parts": parts,
    }


def test_com_tolerance_accepts_one_ulp_concentric_difference():
    check_parts(_concentric_parent())


def test_com_tolerance_scales_with_dimensions_m_length():
    # Part spread is 10 m; dimensions_m must override it (atol 1e-10, not 1e-9).
    parent = _parent_with_com_offset(5e-10)
    parent["dimensions_m"] = [1.0, 0.1, 0.1]
    with pytest.raises(ValueError, match="recombination"):
        check_parts(parent)


@pytest.mark.parametrize("bad", [np.True_, np.False_])
def test_numpy_bool_anthropometry_rejected(bad):
    with pytest.raises(TypeError, match="bool"):
        build_segments(
            bad,
            80.0,
            {"l": (0.06, 0.06, 0.18), "r": (0.06, 0.06, 0.18)},
        )


def test_impossible_ankle_location():
    with pytest.raises(ValueError, match="foot landmarks"):
        build_segments(1.8, 80.0, {"l": (0.06, 0.01, 0.18), "r": (0.06, 0.06, 0.18)})
