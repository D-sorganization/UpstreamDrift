"""#17074 (UD-K-01): the trunk parts must carry sourced part inertia.

Dempster (1955) and Zatsiorsky-Seluyanov (1985) publish one whole-trunk row.
:mod:`anthropometrics.estimators._humanoid_expansion` splits that row into
thorax, lumbar and pelvis. The split used to copy the whole-trunk centre of
mass and radii onto part lengths of 0.170, 0.108 and 0.078 stature, which
shrinks the trunk's axial inertia by (L_part / L_trunk)^2: the three parts
summed to 15 % of the published whole-trunk value.

The parts are now built from the de Leva (1996) Table 4 part rows, whose
``com_fraction`` and ``radii`` are fractions of the *row's* length. A fraction
of a length is a length, so the part keeps the row's absolute centre-of-mass
distance and absolute radius of gyration in metres. These tests assert those
absolute quantities, which makes them independent of the model's own part
lengths and of the expansion function under test.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from anthropometrics.estimators import DempsterEstimator, ZatsiorskyEstimator
from body_segment_parameters.de_leva_1996 import table4_row

pytestmark = pytest.mark.unit

#: Reference subject used by the audit reproduction.
_HEIGHT_M = 1.741
_MASS_KG = 73.0

#: de Leva (1996) Table 4 rows for the interior trunk parts, superior first.
_PART_ROWS = {
    "thorax": "upt_cerv_xyph",
    "lumbar": "mpt_xyph_omph",
    "pelvis": "lpt_omph_midh",
}

#: The whole-trunk row the parts are a partition of (SUPR-MIDH, male).
_TRUNK_ROW = "trunk_supr_midh"

_ESTIMATORS = (ZatsiorskyEstimator, DempsterEstimator)


def _segments(estimator: object) -> dict[str, object]:
    """Materialise the reference subject and index its segments by name."""
    subject = estimator.estimate(  # type: ignore[attr-defined]
        subject_id="ud-k-01",
        height_m=_HEIGHT_M,
        mass_kg=_MASS_KG,
        sex="M",
        age_years=None,
    )
    return dict(subject.segments)


@pytest.mark.parametrize("estimator", _ESTIMATORS, ids=lambda e: e.__name__)
def test_trunk_parts_carry_the_published_part_radii(estimator: type) -> None:
    """Every part's radii equal its de Leva part row's absolute radii.

    ``sqrt(I_ii / m)`` is ``k_i * L_part`` in metres, so it can be compared
    with ``row.radii[i] * row.length_m`` without knowing the part length.
    """
    segments = _segments(estimator())
    for part, row_id in _PART_ROWS.items():
        row = table4_row(row_id, "male")
        seg = segments[part]
        inertia = np.asarray(seg.inertia_tensor)  # type: ignore[attr-defined]
        mass = float(seg.mass_kg)  # type: ignore[attr-defined]
        for axis, index in (("sagittal", 0), ("transverse", 1), ("longitudinal", 2)):
            recovered = float(math.sqrt(inertia[index, index] / mass))
            assert recovered == pytest.approx(
                row.radii[index] * row.length_m, rel=1.0e-9
            ), f"{part} {axis} radius is not the published part radius"


@pytest.mark.parametrize("estimator", _ESTIMATORS, ids=lambda e: e.__name__)
def test_trunk_parts_carry_the_published_part_centre_of_mass(estimator: type) -> None:
    """Every part's centre of mass sits at its de Leva part row's distance."""
    segments = _segments(estimator())
    for part, row_id in _PART_ROWS.items():
        row = table4_row(row_id, "male")
        seg = segments[part]
        com = float(np.asarray(seg.com_xyz_m)[2])  # type: ignore[attr-defined]
        assert com == pytest.approx(row.com_fraction * row.length_m, rel=1.0e-9)


@pytest.mark.parametrize("estimator", _ESTIMATORS, ids=lambda e: e.__name__)
def test_trunk_parts_reproduce_the_whole_trunk_gyration_radius(
    estimator: type,
) -> None:
    """The parts' combined axial radius matches de Leva's whole trunk.

    ``sqrt(sum(Izz) / sum(m))`` is mass-free, so the check survives the
    per-table disagreement about how much of the body the trunk is. The
    whole-trunk reference is the male SUPR-MIDH row, the only trunk row that
    publishes the part radii these parts are built from.
    """
    segments = _segments(estimator())
    masses = [float(segments[part].mass_kg) for part in _PART_ROWS]  # type: ignore[attr-defined]
    moments = [
        float(np.asarray(segments[part].inertia_tensor)[2, 2]) for part in _PART_ROWS
    ]
    recovered = math.sqrt(sum(moments) / sum(masses))

    trunk = table4_row(_TRUNK_ROW, "male")
    expected = trunk.radii[2] * trunk.length_m
    assert recovered == pytest.approx(expected, rel=5.0e-2)


def test_zatsiorsky_hand_matches_the_published_wrist_to_knuckle_row() -> None:
    """The hand row's length is wrist-to-fingertip, so its radii must be DAC3.

    Zatsiorsky-Seluyanov tabulate hand length 0.108 stature (188 mm,
    wrist to third fingertip) but carry the wrist-to-third-metacarpal
    fractions (86.2 mm row). Copied verbatim, they put the hand's centre of
    mass 149 mm from the wrist instead of 68 mm and inflate inertia 4.75x.
    """
    row = table4_row("hand_wjc_dac3", "male")
    seg = _segments(ZatsiorskyEstimator())["left_hand"]
    mass = float(seg.mass_kg)  # type: ignore[attr-defined]
    inertia = np.asarray(seg.inertia_tensor)  # type: ignore[attr-defined]

    com = float(np.asarray(seg.com_xyz_m)[2])  # type: ignore[attr-defined]
    assert com == pytest.approx(row.com_fraction * row.length_m, abs=5.0e-3)
    for index in (0, 1, 2):
        assert float(math.sqrt(inertia[index, index] / mass)) == pytest.approx(
            row.radii[index] * row.length_m, rel=5.0e-2
        )
