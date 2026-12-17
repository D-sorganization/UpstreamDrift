"""Stature-tied hand size, mass, CoM and inertia (HRG-HX3, #13760).

The slice keeps one pre-coercion contract for every raw input, so ``-O`` cannot
disable a guard, and it tags the breadth source as unverified rather than
inventing a table or page number.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.grip_spec.hand_anthropometry import (
    BilateralHandAnthropometry,
    HandAnthropometry,
    HandAnthropometryContractError,
    build_bilateral_hand_anthropometry,
    compute_hand_anthropometry,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_hx3_male_and_female_nominal_si_dimensions() -> None:
    male = compute_hand_anthropometry(
        stature_m=np.float64(1.80),
        total_mass_kg=np.float64(80.0),
        sex="male",
    )
    assert isinstance(male, HandAnthropometry)
    assert male.length_m == pytest.approx((189.9 / 1741.0) * 1.80, rel=0.0, abs=1e-15)
    assert male.breadth_m == pytest.approx(0.0512 * 1.80, rel=0.0, abs=1e-15)
    assert male.mass_kg == pytest.approx(0.0061 * 80.0, rel=0.0, abs=1e-15)
    assert male.com_proximal_m == pytest.approx(
        0.3691 * male.length_m, rel=0.0, abs=1e-15
    )
    assert 0.0 < male.breadth_m < male.length_m

    female = compute_hand_anthropometry(
        stature_m=np.float64(1.65),
        total_mass_kg=np.float64(62.0),
        sex="female",
    )
    assert female.length_m == pytest.approx((172.0 / 1735.0) * 1.65, rel=0.0, abs=1e-15)
    assert female.breadth_m == pytest.approx(0.0468 * 1.65, rel=0.0, abs=1e-15)
    assert female.mass_kg == pytest.approx(0.0056 * 62.0, rel=0.0, abs=1e-15)
    assert female.com_proximal_m == pytest.approx(
        0.3502 * female.length_m, rel=0.0, abs=1e-15
    )
    assert 0.0 < female.breadth_m < female.length_m


def test_hx3_stature_proportionality_and_aspect_ratio_invariance() -> None:
    h1 = compute_hand_anthropometry(np.float64(1.60), np.float64(70.0), sex="male")
    h2 = compute_hand_anthropometry(np.float64(2.00), np.float64(70.0), sex="male")
    scale = 2.00 / 1.60
    assert h2.length_m / h1.length_m == pytest.approx(scale, abs=1e-14)
    assert h2.breadth_m / h1.breadth_m == pytest.approx(scale, abs=1e-14)
    assert h1.breadth_to_length_ratio == pytest.approx(
        h2.breadth_to_length_ratio, abs=1e-15
    )
    assert h1.breadth_to_length_ratio == pytest.approx(
        0.0512 / (189.9 / 1741.0), abs=1e-12
    )


def test_hx3_bilateral_handedness_chirality_and_hx7_size_mass_parity() -> None:
    rh = build_bilateral_hand_anthropometry(
        stature_m=np.float64(1.82),
        total_mass_kg=np.float64(84.0),
        sex="male",
        handedness="right",
    )
    lh = build_bilateral_hand_anthropometry(
        stature_m=np.float64(1.82),
        total_mass_kg=np.float64(84.0),
        sex="male",
        handedness="left",
    )
    assert isinstance(rh, BilateralHandAnthropometry)
    assert (rh.lead_body, rh.trail_body) == ("LHand", "RHand")
    assert (lh.lead_body, lh.trail_body) == ("RHand", "LHand")
    assert abs(rh.lead.length_m - rh.trail.length_m) <= 1e-4
    assert abs(rh.lead.breadth_m - rh.trail.breadth_m) <= 1e-4
    assert abs(rh.lead.mass_kg - rh.trail.mass_kg) <= 1e-5
    assert rh.total_hand_mass_kg == pytest.approx(2.0 * rh.lead.mass_kg, abs=1e-15)


@pytest.mark.parametrize(
    ("stature_m", "mass_kg", "sex"),
    [
        (True, 80.0, "male"),
        (1.80, np.bool_(True), "male"),
        (np.nan, 80.0, "male"),
        (1.80, np.inf, "female"),
        (1.30, 80.0, "male"),
        (2.35, 80.0, "female"),
        (1.80, 0.0, "male"),
        (1.80, -75.0, "male"),
        (1.80, 80.0, "unknown"),
    ],
)
def test_hx3_rejects_bool_nan_inf_and_out_of_bounds_inputs(
    stature_m: object, mass_kg: object, sex: str
) -> None:
    with pytest.raises(HandAnthropometryContractError):
        compute_hand_anthropometry(stature_m, mass_kg, sex=sex)  # type: ignore[arg-type]


def test_hx3_inertia_spd_triangle_inequality_and_citation_provenance() -> None:
    spec = compute_hand_anthropometry(
        stature_m=np.float64(1.78),
        total_mass_kg=np.float64(76.0),
        sex="male",
        gyration_radii_fractions=(np.float64(0.28), np.float64(0.23), np.float64(0.18)),
    )
    assert spec.principal_inertia_kg_m2 is not None
    assert spec.principal_inertia_kg_m2.dtype == np.float64
    assert spec.principal_inertia_kg_m2.flags.writeable is False
    eigenvalues = np.sort(spec.principal_inertia_kg_m2)
    assert eigenvalues[0] > 0.0
    assert eigenvalues[0] + eigenvalues[1] >= eigenvalues[2] - 1e-12
    assert "10.1016/0021-9290(95)00178-6" in spec.provenance.length_mass_source
    assert "to_verify" in spec.provenance.breadth_primary_table_status

    with pytest.raises(HandAnthropometryContractError):
        compute_hand_anthropometry(
            stature_m=np.float64(1.78),
            total_mass_kg=np.float64(76.0),
            sex="male",
            gyration_radii_fractions=(
                np.float64(0.10),
                np.float64(0.10),
                np.float64(0.50),
            ),
        )


def test_hx3_dbc_enforced_under_python_optimize_flag() -> None:
    code = (
        "from src.shared.python.grip_spec.hand_anthropometry import "
        "HandAnthropometryContractError, compute_hand_anthropometry\n"
        "try:\n"
        "    compute_hand_anthropometry(True, 80.0, 'male')\n"
        "except HandAnthropometryContractError:\n"
        "    raise SystemExit(0)\n"
        "raise SystemExit(1)\n"
    )
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT))
    proc = subprocess.run(
        [sys.executable, "-O", "-c", code],
        cwd=REPO_ROOT,
        env=env,
        check=False,
        capture_output=True,
    )
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")
