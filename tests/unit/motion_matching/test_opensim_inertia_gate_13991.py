from __future__ import annotations

import ast
import dataclasses
import os
import subprocess
import sys
from collections import deque
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from typing import cast

import numpy as np
import pytest

from src.shared.python.motion_matching import opensim_inertia_gate as oig

pytestmark = pytest.mark.unit

# Records validations that actually executed, so the python -O parity probe can
# tell "accepted" apart from "never checked".
BAND_CHECKS: list[str] = []


def _require(check: bool, detail: str) -> None:
    """Validate from ordinary code rather than a bare ``assert``.

    At -O (optimize >= 1) Python deletes assert statements together with their
    test expressions, so a gate call nested inside one never runs and the accept
    path would report success without having been exercised.
    """
    BAND_CHECKS.append(detail)
    if not check:
        raise AssertionError(detail)


def _fixture_segments() -> tuple[oig.SegmentInertiaSpec, ...]:
    return (
        oig.SegmentInertiaSpec(
            name="pelvis",
            mass_kg=11.2,
            length_m=0.24,
            com_m=np.array([0.0, 0.0, 0.09], dtype=np.float64),
            inertia_com_kgm2=np.diag([0.092, 0.084, 0.110]),
        ),
        oig.SegmentInertiaSpec(
            name="thigh_r",
            mass_kg=9.8,
            length_m=0.42,
            com_m=np.array([0.0, 0.0, -0.18], dtype=np.float64),
            inertia_com_kgm2=np.array(
                [[0.145, 0.004, 0.0], [0.004, 0.140, 0.0], [0.0, 0.0, 0.032]],
                dtype=np.float64,
            ),
        ),
    )


def test_mass_conservation_scale_ratio_and_steiner_consistency() -> None:
    refs = _fixture_segments()
    scales = {"pelvis": (1.04, 1.02, 1.05), "thigh_r": (0.97, 0.97, 1.08)}
    bundle = oig.scale_segments_mass_inertia(
        refs, scales, target_total_mass_kg=23.10, frame_id="z_up_rh", unit_system="SI"
    )
    assert sum(s.mass_kg for s in bundle.segments) == pytest.approx(23.10, abs=1e-12)
    assert len(bundle.receipt_sha256) == 64
    assert all(not s.inertia_com_kgm2.flags.writeable for s in bundle.segments)
    for ref, scaled in zip(refs, bundle.segments, strict=True):
        sx, sy, sz = scales[ref.name]
        assert scaled.length_m / ref.length_m == pytest.approx(sz, rel=1e-12)
        assert scaled.mass_kg / ref.mass_kg == pytest.approx(
            bundle.density_factor * sx * sy * sz, rel=1e-12
        )
        oig.verify_scaled_segment_consistency(
            ref, scaled, density_factor=bundle.density_factor
        )
        unscaled_bad = replace(scaled, inertia_com_kgm2=ref.inertia_com_kgm2.copy())
        with pytest.raises(oig.InertiaScalingConsistencyError):
            oig.verify_scaled_segment_consistency(
                ref, unscaled_bad, density_factor=bundle.density_factor
            )
        no_steiner_bad = replace(
            scaled, inertia_origin_kgm2=scaled.inertia_com_kgm2.copy()
        )
        with pytest.raises(oig.InertiaScalingConsistencyError):
            oig.verify_scaled_segment_consistency(
                ref, no_steiner_bad, density_factor=bundle.density_factor
            )


def _off_axis_segments() -> tuple[oig.SegmentInertiaSpec, ...]:
    """Segments whose COMs are off every axis, so anisotropic scales move them."""
    return (
        oig.SegmentInertiaSpec(
            name="pelvis",
            mass_kg=11.2,
            length_m=0.24,
            com_m=np.array([0.02, -0.01, 0.09], dtype=np.float64),
            inertia_com_kgm2=np.diag([0.092, 0.084, 0.110]),
        ),
        oig.SegmentInertiaSpec(
            name="thigh_r",
            mass_kg=9.8,
            length_m=0.42,
            com_m=np.array([-0.03, 0.04, -0.18], dtype=np.float64),
            inertia_com_kgm2=np.array(
                [[0.145, 0.004, 0.0], [0.004, 0.140, 0.0], [0.0, 0.0, 0.032]],
                dtype=np.float64,
            ),
        ),
    )


def _direct_model_aggregate(
    records: tuple[oig.ScaledSegmentRecord, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Independent parallel-axis definition of the whole-body COM and inertia."""
    total = sum(r.mass_kg for r in records)
    com = sum((r.mass_kg * r.com_m for r in records), np.zeros(3)) / total
    inertia = np.zeros((3, 3))
    for r in records:
        d = r.com_m - com
        inertia = (
            inertia
            + r.inertia_com_kgm2
            + r.mass_kg * (float(d @ d) * np.eye(3) - np.outer(d, d))
        )
    return com, inertia


def test_bundle_reports_model_com_whole_body_inertia_and_anisotropic_drift() -> None:
    # F4: an anisotropic scale moves the model COM, so the bundle must carry the
    # whole-body aggregate and the drift from the reference COM, not only the
    # per-segment values about each segment COM and the model origin.
    refs = _off_axis_segments()
    scales = {"pelvis": (1.04, 0.96, 1.10), "thigh_r": (0.90, 1.08, 0.95)}
    bundle = oig.scale_segments_mass_inertia(refs, scales, target_total_mass_kg=23.10)
    ref_mass = sum(r.mass_kg for r in refs)
    ref_com = sum((r.mass_kg * r.com_m for r in refs), np.zeros(3)) / ref_mass
    com, inertia = _direct_model_aggregate(bundle.segments)
    assert bundle.model_com_m == pytest.approx(com, rel=1e-12, abs=1e-12)
    assert bundle.model_com_drift_m == pytest.approx(
        com - ref_com, rel=1e-12, abs=1e-12
    )
    assert float(np.linalg.norm(bundle.model_com_drift_m)) > 1.0e-3
    assert bundle.model_inertia_com_kgm2 == pytest.approx(inertia, rel=1e-12, abs=1e-12)
    # A real aggregate, not the per-segment sum of COM inertias.
    plain_sum = sum((r.inertia_com_kgm2 for r in bundle.segments), np.zeros((3, 3)))
    assert not np.allclose(bundle.model_inertia_com_kgm2, plain_sum)


def test_bundle_aggregate_zero_drift_at_identity_and_origin_independent() -> None:
    # Negative control: an identity scale must report no COM drift, and the
    # central inertia must not change when every segment origin is shifted.
    refs = _off_axis_segments()
    identity = {r.name: (1.0, 1.0, 1.0) for r in refs}
    bundle = oig.scale_segments_mass_inertia(refs, identity, target_total_mass_kg=21.0)
    assert bundle.model_com_drift_m == pytest.approx(np.zeros(3), abs=1e-15)
    com, inertia = _direct_model_aggregate(bundle.segments)
    assert bundle.model_com_m == pytest.approx(com, rel=1e-12)
    assert bundle.model_inertia_com_kgm2 == pytest.approx(inertia, rel=1e-12)
    shift = np.array([0.4, -0.3, 0.25])
    shifted = tuple(replace(r, com_m=r.com_m + shift) for r in refs)
    moved = oig.scale_segments_mass_inertia(
        shifted, identity, target_total_mass_kg=21.0
    )
    assert moved.model_com_m == pytest.approx(bundle.model_com_m + shift, rel=1e-12)
    assert moved.model_inertia_com_kgm2 == pytest.approx(
        bundle.model_inertia_com_kgm2, rel=1e-9, abs=1e-12
    )


def test_bundle_refuses_a_non_finite_or_misshaped_whole_body_aggregate() -> None:
    refs = _off_axis_segments()
    identity = {r.name: (1.0, 1.0, 1.0) for r in refs}
    bundle = oig.scale_segments_mass_inertia(refs, identity, target_total_mass_kg=21.0)
    for bad_vector in (np.full(3, np.nan), np.zeros(4)):
        with pytest.raises(oig.InertiaNumericHygieneError):
            replace(bundle, model_com_m=bad_vector)
        with pytest.raises(oig.InertiaNumericHygieneError):
            replace(bundle, model_com_drift_m=bad_vector)
    with pytest.raises(oig.InertiaNumericHygieneError):
        replace(bundle, model_inertia_com_kgm2=np.full((3, 3), np.inf))


@pytest.mark.parametrize(
    "axis, scale",
    [
        ("x", (2.0, 1.0, 1.0)),
        ("y", (1.0, 0.5, 2.0)),
        ("z", (1.0, 1.0, 1.5)),
    ],
)
def test_length_scales_along_the_declared_long_axis(
    axis: str, scale: tuple[float, float, float]
) -> None:
    # F5: length_m must follow the declared long axis, not always z.
    ref = oig.SegmentInertiaSpec(
        name="shank_r",
        mass_kg=4.0,
        length_m=0.40,
        com_m=np.array([0.0, 0.0, -0.15], dtype=np.float64),
        inertia_com_kgm2=np.diag([0.05, 0.05, 0.01]),
        long_axis=axis,  # type: ignore[arg-type]
    )
    bundle = oig.scale_segments_mass_inertia(
        (ref,), {"shank_r": scale}, target_total_mass_kg=4.0
    )
    record = bundle.segments[0]
    index = "xyz".index(axis)
    assert record.length_m == pytest.approx(0.40 * scale[index])
    oig.verify_scaled_segment_consistency(
        ref, record, density_factor=bundle.density_factor
    )
    wrong_axis = (index + 1) % 3
    forged = replace(record, length_m=0.40 * scale[wrong_axis])
    with pytest.raises(oig.InertiaScalingConsistencyError):
        oig.verify_scaled_segment_consistency(
            ref, forged, density_factor=bundle.density_factor
        )


def test_default_long_axis_is_z_so_existing_lengths_are_unchanged() -> None:
    # Negative control: omitting long_axis keeps the pre-fix z behaviour.
    ref = oig.SegmentInertiaSpec(
        name="shank_r",
        mass_kg=4.0,
        length_m=0.40,
        com_m=np.array([0.0, 0.0, -0.15], dtype=np.float64),
        inertia_com_kgm2=np.diag([0.05, 0.05, 0.01]),
    )
    assert ref.long_axis == "z"
    bundle = oig.scale_segments_mass_inertia(
        (ref,), {"shank_r": (0.5, 0.5, 2.0)}, target_total_mass_kg=4.0
    )
    assert bundle.segments[0].length_m == pytest.approx(0.80)


@pytest.mark.parametrize("bad_axis", ["w", "", None, 2])
def test_invalid_long_axis_rejected(bad_axis: object) -> None:
    with pytest.raises(oig.InertiaNumericHygieneError):
        oig.SegmentInertiaSpec(
            name="shank_r",
            mass_kg=4.0,
            length_m=0.40,
            com_m=np.array([0.0, 0.0, -0.15], dtype=np.float64),
            inertia_com_kgm2=np.diag([0.05, 0.05, 0.01]),
            long_axis=bad_axis,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "bad_tensor",
    [
        np.array([[0.05, 0.02, 0.0], [0.0, 0.05, 0.0], [0.0, 0.0, 0.05]]),
        np.diag([0.0, 0.04, 0.04]),
        np.array([[0.02, 0.03, 0.0], [0.03, 0.02, 0.0], [0.0, 0.0, 0.02]]),
        # Strict violation: 0.125 + 0.25 < 0.4. The former case diag(0.125, 0.25,
        # 0.375) is an exact flat plate and is realizable (#16982).
        np.diag([0.125, 0.25, 0.4]),
        np.diag([0.01, 0.01, 0.03]),
    ],
)
def test_rejects_asymmetric_non_spd_and_triangle_inequality_violations(
    bad_tensor: np.ndarray,
) -> None:
    with pytest.raises(oig.InertiaPhysicalRealizabilityError):
        oig.validate_inertia_realizability(5.0, 0.30, bad_tensor)


def test_relative_asymmetry_rejected_for_tiny_tensor() -> None:
    # A tensor on the order of 1e-18 carrying a 5e-13 asymmetry is asymmetric by
    # 2e5 times its own scale. An absolute-only tolerance (1e-12 kg*m^2) admits
    # it, so the check means nothing for scaled or sub-unit anthropometry
    # (#16983).
    tiny = np.array([[1.0e-18, 5.0e-13, 0.0], [0.0, 2.0e-18, 0.0], [0.0, 0.0, 2.5e-18]])
    with pytest.raises(oig.InertiaPhysicalRealizabilityError, match="asymmetric"):
        oig.validate_inertia_realizability(1.0, 0.1, tiny)


def test_symmetry_verdicts_at_normal_scale_unchanged() -> None:
    # The relative tolerance must keep the verdicts the absolute check already
    # got right at normal scale: a symmetric tensor is accepted and a genuinely
    # asymmetric one is rejected.
    symmetric = oig.validate_inertia_realizability(
        5.0, 0.3, np.diag([0.05, 0.05, 0.01])
    )
    assert symmetric == pytest.approx((0.01, 0.05, 0.05), rel=1e-12)
    asymmetric = np.array([[0.05, 0.02, 0.0], [0.0, 0.05, 0.0], [0.0, 0.0, 0.05]])
    with pytest.raises(oig.InertiaPhysicalRealizabilityError, match="asymmetric"):
        oig.validate_inertia_realizability(5.0, 0.3, asymmetric)


_O_SYMMETRY_PROBE = """
import sys

import numpy as np

from src.shared.python.motion_matching import opensim_inertia_gate as oig

TENSORS = (
    np.array([[1.0e-18, 5.0e-13, 0.0], [0.0, 2.0e-18, 0.0], [0.0, 0.0, 2.5e-18]]),
    np.diag([0.05, 0.05, 0.01]),
    np.array([[0.05, 0.02, 0.0], [0.0, 0.05, 0.0], [0.0, 0.0, 0.05]]),
)
verdicts = []
for tensor in TENSORS:
    try:
        oig.validate_inertia_realizability(5.0, 0.3, tensor)
        verdicts.append("accepted")
    except oig.InertiaPhysicalRealizabilityError:
        verdicts.append("rejected")
print(sys.flags.optimize, ",".join(verdicts))
"""


def test_symmetry_verdicts_are_identical_under_python_O() -> None:
    # The symmetry reject is a plain raise, never a bare assert, so -O must not
    # change any verdict. The probe computes the verdicts from the gate itself
    # in a fresh interpreter and prints "<optimize> <verdict per tensor>"; both
    # modes must agree with each other and with the pinned expected verdicts, so
    # an -O run that silently accepted everything cannot match by accident.
    root = str(Path(__file__).resolve().parents[3])
    env = dict(os.environ)
    env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
    reports: list[str] = []
    for flags in ([], ["-O"]):
        probe = subprocess.run(
            [sys.executable, *flags, "-c", _O_SYMMETRY_PROBE],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        if probe.returncode != 0:
            raise AssertionError(f"probe {flags} failed: {probe.stderr[-400:]}")
        reports.append(probe.stdout.strip().splitlines()[-1])
    if [report.split()[0] for report in reports] != ["0", "1"]:
        raise AssertionError(f"probe did not run both modes: {reports}")
    verdicts = [report.split()[1] for report in reports]
    if verdicts != ["rejected,accepted,rejected"] * 2:
        raise AssertionError(f"symmetry verdicts diverge under -O: {reports}")


def test_exact_axisymmetric_planar_tensor_accepted() -> None:
    # diag(1, 1, 2) is an axisymmetric planar lamina under SPD constraints, with
    # no exact axis of symmetry or exact rotational behaviour assumed. Exact:
    # 1.0 + 1.0 == 2.0 in double precision and eigvalsh returns a sorted
    # diagonal unchanged (pinned by the float ``==`` asserts below), so the
    # deficit is 0.0 and these asserts are exact, not tolerance-backed. The
    # neighbouring STRICT_TRIANGLE_REL_MIN band is a numerical roundoff bound
    # only, never a proof of physical validity (#16982).
    lam = oig.validate_inertia_realizability(1.0, 0.3, np.diag([1.0, 1.0, 2.0]))
    assert lam == (1.0, 1.0, 2.0)


def test_exact_plate_tensor_accepted() -> None:
    # Same reasoning as the axisymmetric pin: 1.0 + 2.0 == 3.0 exactly in double
    # precision, so this flat plate is an exact (zero-deficit) equality case.
    lam = oig.validate_inertia_realizability(1.0, 0.3, np.diag([1.0, 2.0, 3.0]))
    assert lam == (1.0, 2.0, 3.0)


def test_non_diagonal_rotated_planar_tensor_exact_verdict() -> None:
    # A planar lamina (principal moments 1, 2, 3) rotated 45 deg about its own
    # axis. Exact: 1.0 + 2.0 == 3.0 holds in double precision, and an orthogonal
    # similarity leaves the true principal moments invariant. Empirical: after
    # rounding, eigvalsh on the rotated tensor is only roundoff-exact, so the
    # verdict is compared at rel=1e-12, not by float ``==``; the non-zero
    # off-diagonal pin below is likewise an approx check (#16982).
    cos45 = np.cos(np.pi / 4.0)
    sin45 = np.sin(np.pi / 4.0)
    rot_axis = np.array(
        [[cos45, -sin45, 0.0], [sin45, cos45, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    plate = np.diag([1.0, 2.0, 3.0])
    tensor = rot_axis @ plate @ rot_axis.T
    tensor = 0.5 * (tensor + tensor.T)
    # Non-diagonal and rotated: off-diagonal coupling is present and the tensor
    # is no longer its own principal-basis diagonal form.
    assert tensor[0, 1] == pytest.approx(-0.5)
    assert tensor[1, 0] == pytest.approx(-0.5)
    assert not np.allclose(tensor, plate)
    lam = oig.validate_inertia_realizability(1.0, 0.3, tensor)
    assert lam == pytest.approx((1.0, 2.0, 3.0), rel=1e-12)


def test_triangle_violation_still_rejected() -> None:
    with pytest.raises(oig.InertiaPhysicalRealizabilityError):
        oig.validate_inertia_realizability(1.0, 0.3, np.diag([1.0, 1.0, 3.0]))


def test_near_equality_within_roundoff_margin_accepted() -> None:
    # Three claims, kept apart:
    # - Exact rule: accept iff deficit = (lam[0] + lam[1]) - lam[2] satisfies
    #   deficit >= -STRICT_TRIANGLE_REL_MIN * lam[2].
    # - Tolerance: STRICT_TRIANGLE_REL_MIN = 1e-12 bounds float roundoff only, it
    #   is not a physical-validity bound.
    # - Empirical: float rounding makes this deficit -1.0000889e-12, not exactly
    #   -1e-12; the margin is -2.000000000001e-12, so the deficit magnitude is
    #   about half of it and the accept verdict is robust to which ulp rounding
    #   picks.
    lam2 = 2.0 * (1.0 + 5e-13)
    lam = oig.validate_inertia_realizability(1.0, 0.3, np.diag([1.0, 1.0, lam2]))
    assert lam[2] == pytest.approx(lam2)


def test_zero_smallest_eigenvalue_rejected() -> None:
    with pytest.raises(oig.InertiaPhysicalRealizabilityError):
        oig.validate_inertia_realizability(1.0, 0.3, np.diag([0.0, 1.0, 1.0]))


def test_deficit_beyond_roundoff_margin_rejected() -> None:
    # Empirical: the float deficit here is -1.00000008e-11 against a margin of
    # -2.00000000001e-12, roughly 5x beyond the tolerance band, so the reject
    # verdict is far from the unrepresentable exact edge.
    beyond_margin = 2.0 * (1.0 + 5e-12)
    with pytest.raises(oig.InertiaPhysicalRealizabilityError):
        oig.validate_inertia_realizability(1.0, 0.3, np.diag([1.0, 1.0, beyond_margin]))


@pytest.mark.parametrize("scale", [1.0e-3, 1.0, 2.5e2])
def test_exact_equality_accepted_at_every_scale(scale: float) -> None:
    # Exact: the constructed deficits (scale + scale) - 2.0*scale and
    # (scale + 2.0*scale) - 3.0*scale are exactly 0.0 in double precision at
    # each pinned scale. The returned moments are then compared at rel=1e-12,
    # a tolerance that absorbs eigvalsh roundoff, not a claim about the edge.
    axisym = oig.validate_inertia_realizability(
        1.0, 0.3, np.diag([scale, scale, 2.0 * scale])
    )
    plate = oig.validate_inertia_realizability(
        1.0, 0.3, np.diag([scale, 2.0 * scale, 3.0 * scale])
    )
    assert axisym == pytest.approx((scale, scale, 2.0 * scale), rel=1e-12)
    assert plate == pytest.approx((scale, 2.0 * scale, 3.0 * scale), rel=1e-12)


@pytest.mark.parametrize("scale", [1.0e-3, 1.0, 2.5e2])
def test_tolerance_band_pinned_across_scales(scale: float) -> None:
    # Exact rule: reject iff deficit = (lam[0] + lam[1]) - lam[2] is below
    # -STRICT_TRIANGLE_REL_MIN * lam[2]. Tolerance: that slack is a numerical
    # roundoff bound, not a physical bound. Empirical: the edge is not
    # representable, so it is never asserted. A 1.0x edge candidate lands on one
    # definite side (2.0*scale*(1.0 + tol) is rejected at all three scales,
    # because rounding gives a deficit of about -1.0001x rather than -1.0x the
    # margin), and the 0.9x/1.1x pins here are what is actually observed inside
    # and outside the band at 1e-3, 1.0 and 2.5e2. The accept check runs through
    # ``_require`` so an ``-O`` run cannot delete it along with the call.
    tol = oig.STRICT_TRIANGLE_REL_MIN
    inside = 2.0 * scale * (1.0 + 0.9 * tol)
    accepted = oig.validate_inertia_realizability(
        1.0, 0.3, np.diag([scale, scale, inside])
    )
    _require(
        accepted == pytest.approx((scale, scale, inside), rel=1e-12),
        f"inside-band moments not accepted at scale {scale}: {accepted!r}",
    )
    outside = 2.0 * scale * (1.0 + 1.1 * tol)
    with pytest.raises(oig.InertiaPhysicalRealizabilityError):
        oig.validate_inertia_realizability(1.0, 0.3, np.diag([scale, scale, outside]))


_O_BAND_PROBE = """
import sys
import tests.unit.motion_matching.test_opensim_inertia_gate_13991 as gate_tests

for scale in (1.0e-3, 1.0, 2.5e2):
    gate_tests.test_tolerance_band_pinned_across_scales(scale)
print(sys.flags.optimize, len(gate_tests.BAND_CHECKS))
"""


def test_band_accept_path_verdicts_are_identical_under_python_O() -> None:
    # The band pin is the accept path, so the optimized run must exercise it too,
    # not just the default one. The probe imports this module in a fresh
    # interpreter and prints "<optimize> <validations executed>". Equal non-zero
    # counts separate a real accept receipt from a skipped check; a zero count is
    # exactly what a bare assert wrapping the call produces at -O.
    root = str(Path(__file__).resolve().parents[3])
    env = dict(os.environ)
    env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
    reports: list[list[str]] = []
    for flags in ([], ["-O"]):
        probe = subprocess.run(
            [sys.executable, *flags, "-c", _O_BAND_PROBE],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        if probe.returncode != 0:
            raise AssertionError(f"probe {flags} failed: {probe.stderr[-400:]}")
        report = probe.stdout.strip()
        reports.append(report.splitlines()[-1].split())
    if [entry[0] for entry in reports] != ["0", "1"]:
        raise AssertionError(f"probe did not run both modes: {reports}")
    if reports[0][1] == "0" or reports[0][1] != reports[1][1]:
        raise AssertionError(f"accept path diverges under -O: {reports}")


def test_strict_slender_body_still_accepted() -> None:
    lam = oig.validate_inertia_realizability(1.0, 0.3, np.diag([0.02, 0.02, 0.039]))
    assert lam == pytest.approx((0.02, 0.02, 0.039), rel=1e-12)


@pytest.mark.parametrize(
    "bad_tensor",
    [
        np.diag(np.array([True, True, True])),
        [
            [np.bool_(True), 0.0, 0.0],
            [0.0, np.bool_(True), 0.0],
            [0.0, 0.0, np.bool_(True)],
        ],
        np.diag([np.nan, 1.0, 1.0]),
        np.diag([np.inf, 1.0, 1.0]),
        np.diag([1.0e151, 1.0e151, 2.0e151]),
        np.diag([1.0 + 2.0j, 2.0, 3.0]),
    ],
)
def test_equality_acceptance_does_not_relax_tensor_hygiene(bad_tensor: object) -> None:
    with pytest.raises(oig.InertiaNumericHygieneError):
        oig.validate_inertia_realizability(1.0, 0.3, bad_tensor)


def test_over_max_depth_nesting_rejected_without_recursion_error() -> None:
    deep: object = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    for _ in range(10):
        deep = [deep]
    with pytest.raises(oig.InertiaNumericHygieneError):
        oig.validate_inertia_realizability(1.0, 0.3, deep)


def test_extreme_magnitude_tensors_assert_exact_verdict_not_floating_point_error() -> (
    None
):
    # Entries stay inside the _walk bound, so eigvalsh runs under the module's
    # np.errstate(over="raise"); no raw FloatingPointError may escape. Each
    # fixture asserts its own exact verdict: the previous "accept success or the
    # typed exception" loop could never fail.
    bound = oig.MAX_SI_MAGNITUDE
    # Axisymmetric planar lamina at extreme magnitude: scaling by powers of two
    # is exact in double precision, so (b/4 + b/4) - b/2 is exactly 0.0 and the
    # tensor is accepted with the moments passing through unchanged (pre-fix the
    # exact-equality tensor was wrongly rejected).
    planar = oig.validate_inertia_realizability(
        1.0, 0.3, np.diag([bound / 4.0, bound / 4.0, bound / 2.0])
    )
    assert planar == (bound / 4.0, bound / 4.0, bound / 2.0)
    # Rank-deficient coupling block: eigenvalues {0, bound/3, 2*bound/3}, so the
    # zero smallest moment fails SPD and the typed realizability error is raised.
    off = bound / 3.0
    with pytest.raises(oig.InertiaPhysicalRealizabilityError):
        oig.validate_inertia_realizability(
            1.0,
            0.3,
            np.array(
                [[off, off, 0.0], [off, off, 0.0], [0.0, 0.0, off]],
                dtype=np.float64,
            ),
        )
    # Genuine triangle violation: bound/4 + bound/4 < bound, far beyond the
    # roundoff slack, so the typed realizability error is raised.
    with pytest.raises(oig.InertiaPhysicalRealizabilityError):
        oig.validate_inertia_realizability(
            1.0, 0.3, np.diag([bound / 4.0, bound / 4.0, bound])
        )


def test_boundary_verdicts_do_not_depend_on_contract_helpers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # python -O disables require/ensure; the reject branch is a real raise, so the
    # triangle-equality verdict must be identical either way. The accept half is
    # checked through ``_require`` for the same reason: a bare assert around the
    # call would remove the call itself from an optimized run.
    monkeypatch.setattr(oig, "require", lambda *args, **kwargs: None)
    monkeypatch.setattr(oig, "ensure", lambda *args, **kwargs: None)
    accepted = oig.validate_inertia_realizability(1.0, 0.3, np.diag([1.0, 1.0, 2.0]))
    _require(
        accepted == (1.0, 1.0, 2.0),
        f"contract-free accept verdict changed: {accepted!r}",
    )
    with pytest.raises(oig.InertiaPhysicalRealizabilityError):
        oig.validate_inertia_realizability(1.0, 0.3, np.diag([1.0, 1.0, 3.0]))


def test_planar_equality_and_verifier_tolerance_clamp_hold_together() -> None:
    # Resolution regression for merging #16982 (exact planar equality accepted) with
    # main's #16988 (bounded verifier tolerances): verify_scaled_segment_consistency
    # is the one call site where the two intents meet. Pre-merge main rejected the
    # exact-planar reference inside the verifier; the pre-merge branch head had no
    # tolerance cap, so a forged record verified clean at rtol=atol=1e6. Only the
    # resolved union passes. The reference moments are dyadic, so the planar
    # equality is exact in double precision; the pin below checks that instead of
    # claiming it in prose. Decimal moments would not be exact: 0.10 + 0.20 differs
    # from 0.30 by one ulp, so no decimal triple is used here.
    ref_moments = (0.25, 0.50, 0.75)
    _require(
        ref_moments[0] + ref_moments[1] == ref_moments[2],
        "fixture lost exact binary representability: 0.25 + 0.50 != 0.75",
    )
    refs = (
        oig.SegmentInertiaSpec(
            name="forearm_r",
            mass_kg=10.0,
            length_m=0.40,
            com_m=np.array([0.0, 0.0, -0.16], dtype=np.float64),
            inertia_com_kgm2=np.diag(ref_moments),
        ),
    )
    bundle = oig.scale_segments_mass_inertia(
        refs,
        {"forearm_r": (1.04, 1.02, 1.05)},
        target_total_mass_kg=11.0,
        frame_id="z_up_rh",
        unit_system="SI",
    )
    ref, cand, alpha = refs[0], bundle.segments[0], bundle.density_factor
    oig.verify_scaled_segment_consistency(ref, cand, density_factor=alpha)
    forged = replace(cand, mass_kg=999.0)
    with pytest.raises(oig.InertiaNumericHygieneError):
        oig.verify_scaled_segment_consistency(
            ref, forged, density_factor=alpha, rtol=1.0e6, atol_kgm2=1.0e6
        )
    with pytest.raises(oig.InertiaScalingConsistencyError):
        oig.verify_scaled_segment_consistency(ref, forged, density_factor=alpha)


@pytest.mark.parametrize(
    "mass,length,tensor,exc_cls",
    [
        (True, 0.3, np.diag([0.02, 0.02, 0.02]), oig.InertiaNumericHygieneError),
        (
            np.bool_(True),
            0.3,
            np.diag([0.02, 0.02, 0.02]),
            oig.InertiaNumericHygieneError,
        ),
        (2.0, False, np.diag([0.02, 0.02, 0.02]), oig.InertiaNumericHygieneError),
        (10**400, 0.3, np.diag([0.02, 0.02, 0.02]), oig.InertiaNumericHygieneError),
        (
            float("nan"),
            0.3,
            np.diag([0.02, 0.02, 0.02]),
            oig.InertiaNumericHygieneError,
        ),
        (
            2.0,
            float("inf"),
            np.diag([0.02, 0.02, 0.02]),
            oig.InertiaNumericHygieneError,
        ),
        (
            2.0,
            0.3,
            np.diag([1.0e308, 1.0e308, 1.5e308]),
            oig.InertiaNumericHygieneError,
        ),
        (0.0, 0.3, np.diag([0.02, 0.02, 0.02]), oig.InertiaPhysicalRealizabilityError),
        (-1.5, 0.3, np.diag([0.02, 0.02, 0.02]), oig.InertiaPhysicalRealizabilityError),
        (2.0, 0.0, np.diag([0.02, 0.02, 0.02]), oig.InertiaPhysicalRealizabilityError),
        (2.0, -0.2, np.diag([0.02, 0.02, 0.02]), oig.InertiaPhysicalRealizabilityError),
    ],
)
def test_input_hygiene_bool_nan_inf_overflow_and_nonpositive_bounds(
    mass: object, length: object, tensor: object, exc_cls: type[Exception]
) -> None:
    with np.errstate(over="raise", invalid="raise"):
        with pytest.raises(exc_cls):
            oig.validate_inertia_realizability(mass, length, tensor)  # type: ignore[arg-type]


def test_cyclic_and_deep_nested_inputs_fail_closed_without_recursion_error() -> None:
    cyc_list: list[object] = []
    cyc_list.append(cyc_list)
    cyc_dict: dict[str, object] = {}
    cyc_dict["pelvis"] = cyc_dict
    bool_deque = deque(
        [deque([True, 0.0, 0.0]), deque([0.0, 1.0, 0.0]), deque([0.0, 0.0, 1.0])]
    )
    for bad in (cyc_list, bool_deque):
        with pytest.raises(oig.InertiaNumericHygieneError):
            oig.validate_inertia_realizability(5.0, 0.3, bad)
    with pytest.raises(oig.InertiaNumericHygieneError):
        oig.evaluate_marker_residual_gate(cyc_dict, {"address": [0.005]})


def test_marker_residual_acceptance_gate_per_segment_and_event_thresholds() -> None:
    seg_ok = {"pelvis": [0.008, 0.011], "thigh_r": [0.014, 0.018]}
    evt_ok = {
        "address": [0.009, 0.010],
        "top": [0.019],
        "impact": [0.016],
        "finish": [0.022],
    }
    ok = oig.evaluate_marker_residual_gate(seg_ok, evt_ok, infer_expected_segments=True)
    assert ok.passed is True
    assert ok.failed_gates == ()
    seg_bad = {"pelvis": [0.008, 0.010], "shank_r": [0.029, 0.048]}
    evt_bad = {"address": [0.015], "impact": [0.023]}
    bad = oig.evaluate_marker_residual_gate(
        seg_bad, evt_bad, infer_expected_segments=True
    )
    assert bad.passed is False
    assert {
        "SEGMENT_RMS:shank_r",
        "PEAK_EXCEEDED:shank_r",
        "EVENT_RMS:address",
        "EVENT_RMS:impact",
    } <= set(bad.failed_gates)
    assert bad.passed == (len(bad.failed_gates) == 0)
    with pytest.raises(oig.MarkerResidualGateError):
        oig.evaluate_marker_residual_gate(
            seg_ok,
            evt_ok,
            policy=oig.MarkerGatePolicy(max_overall_rms_m=0.050),
            infer_expected_segments=True,
        )


def _full_event_residuals(rms: float = 0.005) -> dict[str, list[float]]:
    return {name: [rms] for name, _ in oig.DEFAULT_EVENT_LIMITS_M}


@pytest.mark.parametrize(
    "bad",
    [np.array(True), np.array(False), np.array("2.5"), np.array(b"2.5")],
)
def test_zero_dim_non_numeric_arrays_rejected_by_validate(
    bad: np.ndarray,
) -> None:
    tensor = np.diag([0.02, 0.02, 0.02])
    with pytest.raises(oig.InertiaNumericHygieneError):
        oig.validate_inertia_realizability(bad, 0.30, tensor)
    with pytest.raises(oig.InertiaNumericHygieneError):
        oig.validate_inertia_realizability(2.0, bad, tensor)


@pytest.mark.parametrize("bad", [np.array(True), np.array("23.1")])
def test_zero_dim_non_numeric_arrays_rejected_by_scale(bad: np.ndarray) -> None:
    refs = _fixture_segments()
    scales = {"pelvis": (1.0, 1.0, 1.0), "thigh_r": (1.0, 1.0, 1.0)}
    with pytest.raises(oig.InertiaNumericHygieneError):
        oig.scale_segments_mass_inertia(refs, scales, target_total_mass_kg=bad)


def test_zero_dim_non_numeric_arrays_rejected_by_verifier() -> None:
    refs = _fixture_segments()
    scales = {"pelvis": (1.04, 1.02, 1.05), "thigh_r": (0.97, 0.97, 1.08)}
    bundle = oig.scale_segments_mass_inertia(refs, scales, target_total_mass_kg=23.10)
    ref, cand = refs[0], bundle.segments[0]
    for bad in (np.array(True), np.array("1.0")):
        with pytest.raises(oig.InertiaNumericHygieneError):
            oig.verify_scaled_segment_consistency(
                ref,
                cand,
                density_factor=bad,  # type: ignore[arg-type]
            )


def test_event_gate_requires_exact_cover_of_default_events() -> None:
    seg = {"pelvis": [0.008, 0.011]}
    evt = {
        "address": [0.009],
        "top": [0.019],
        "impact": [0.016],
        "finish": [0.05, 0.05],
    }
    bad = oig.evaluate_marker_residual_gate(seg, evt, infer_expected_segments=True)
    assert bad.passed is False
    assert "EVENT_RMS:finish" in bad.failed_gates
    dropped = {k: v for k, v in evt.items() if k != "finish"}
    omitted = oig.evaluate_marker_residual_gate(
        seg, dropped, infer_expected_segments=True
    )
    assert omitted.passed is False
    assert "MISSING_EVENT:finish" in omitted.failed_gates
    empty = oig.evaluate_marker_residual_gate(seg, {}, infer_expected_segments=True)
    assert empty.passed is False
    assert {f"MISSING_EVENT:{name}" for name, _ in oig.DEFAULT_EVENT_LIMITS_M} <= set(
        empty.failed_gates
    )
    with pytest.raises(oig.MarkerResidualGateError):
        oig.evaluate_marker_residual_gate(
            seg,
            {**_full_event_residuals(), "unknown": [0.005]},
            infer_expected_segments=True,
        )


def test_segment_coverage_rule_when_expected_segments_given() -> None:
    evt = _full_event_residuals()
    seg = {"pelvis": [0.008]}
    # An omitted whole segment is only detectable against a declaration, so the
    # undeclared call refuses instead of passing (#16984).
    with pytest.raises(oig.MarkerResidualGateError):
        oig.evaluate_marker_residual_gate(seg, evt)
    assert (
        oig.evaluate_marker_residual_gate(seg, evt, infer_expected_segments=True).passed
        is True
    )
    missing = oig.evaluate_marker_residual_gate(
        seg, evt, expected_segments=("pelvis", "thigh_r")
    )
    assert missing.passed is False
    assert "MISSING_SEGMENT:thigh_r" in missing.failed_gates
    extra = oig.evaluate_marker_residual_gate(
        {"pelvis": [0.008], "thigh_r": [0.010]}, evt, expected_segments=("pelvis",)
    )
    assert extra.passed is False
    assert "UNEXPECTED_SEGMENT:thigh_r" in extra.failed_gates
    with pytest.raises(oig.InertiaNumericHygieneError):
        oig.evaluate_marker_residual_gate(seg, evt, expected_segments="pelvis")


def test_scale_bounds_and_frame_rejected() -> None:
    refs = _fixture_segments()
    with pytest.raises(oig.InertiaPhysicalRealizabilityError):
        oig.scale_segments_mass_inertia(
            refs,
            {"pelvis": (0.4, 1.0, 1.0), "thigh_r": (1.0, 1.0, 1.0)},
            target_total_mass_kg=21.0,
        )
    with pytest.raises(oig.InertiaPhysicalRealizabilityError):
        oig.scale_segments_mass_inertia(
            refs,
            {"pelvis": (1.0, 1.0, 1.0), "thigh_r": (1.0, 1.0, 1.0)},
            target_total_mass_kg=21.0,
            frame_id="y_up_rh",
        )


_UNHASHABLE_DEFAULT_TYPES = (dict, list, set, bytearray, MappingProxyType)


def test_no_unhashable_dataclass_defaults_module_wide() -> None:
    # Python 3.11 dataclasses reject unhashable field defaults at class creation,
    # so a MappingProxyType default makes the module un-importable there.
    offenders: list[str] = []
    for obj in vars(oig).values():
        if not isinstance(obj, type) or not dataclasses.is_dataclass(obj):
            continue
        for name, f in obj.__dataclass_fields__.items():
            if f.default is dataclasses.MISSING:
                continue
            if isinstance(f.default, _UNHASHABLE_DEFAULT_TYPES):
                offenders.append(f"{obj.__name__}.{name}")
    assert offenders == []


def test_marker_gate_policy_mapping_default_is_factory_produced() -> None:
    f = oig.MarkerGatePolicy.__dataclass_fields__["event_max_rms_m"]
    assert f.default is dataclasses.MISSING
    assert f.default_factory is not dataclasses.MISSING
    policy = oig.MarkerGatePolicy()
    assert dict(policy.event_max_rms_m) == dict(oig.DEFAULT_EVENT_LIMITS_M)
    mutable = cast("dict[str, float]", policy.event_max_rms_m)
    with pytest.raises(TypeError):
        mutable["address"] = 0.0
    coerced = oig.MarkerGatePolicy(event_max_rms_m={"address": 0.5})
    assert isinstance(coerced.event_max_rms_m, MappingProxyType)
    assert dict(coerced.event_max_rms_m) == {"address": 0.5}


def test_ast_zero_bare_assert_and_zero_print_in_module() -> None:
    tree = ast.parse(Path(oig.__file__).read_text(encoding="utf-8"))
    assert not any(isinstance(n, ast.Assert) for n in ast.walk(tree))
    assert not any(
        isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "print"
        for n in ast.walk(tree)
    )
