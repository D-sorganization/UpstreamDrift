"""Synthetic composed kinematic paths and measured differences (#17885)."""

from dataclasses import replace

import numpy as np
import pytest

from src.shared.python.swing_comparison.operator_phase import SwingPhases
from src.shared.python.swing_comparison.operator_pipeline import (
    SwingChannels,
    compose_operators,
    parameter_deltas,
)
from src.shared.python.swing_comparison.swing_family import (
    AchievedParams,
    SwingFamilySpec,
)

pytestmark = pytest.mark.unit


def baseline() -> tuple[SwingPhases, SwingChannels]:
    g = SwingPhases(np.linspace(0.0, 1.0, 101, dtype=np.float64), 40, 80)
    w = g.window()
    zero = np.zeros_like(w)
    return g, SwingChannels(
        pelvis_m=np.column_stack((zero, -0.2 * w, zero)),
        grip_m=np.column_stack((w, zero, zero)),
        grip_frames=np.tile(np.eye(3), (101, 1, 1)),
        ulnar_deviation_rad=-0.6 * w,
        forearm_rad=g.phase.copy(),
    )


def test_base_to_distal_order_and_measure_after_projection() -> None:
    g, base = baseline()
    spec = SwingFamilySpec(
        club="driver",
        target_chs_mph=135,
        lateral_shift_scale=1.4,
        arc_length_scale=1.12,
        plane_tilt_deg=6,
        lag_delta_deg=12,
        face_rotation_scale=1.25,
    )
    calls = []

    def arc(path: SwingChannels, scale: float) -> SwingChannels:
        calls.append("arc")
        assert path.pelvis_m[g.top, 1] == pytest.approx(-0.28)
        np.testing.assert_array_equal(path.grip_m, base.grip_m)
        np.testing.assert_array_equal(
            path.ulnar_deviation_rad, base.ulnar_deviation_rad
        )
        np.testing.assert_array_equal(path.forearm_rad, base.forearm_rad)
        return replace(path, grip_m=path.grip_m * scale)

    def project(path: SwingChannels) -> SwingChannels:
        calls.append("project")
        assert path.grip_m[g.top, 2] == pytest.approx(1.12 * np.sin(np.deg2rad(6)))
        assert path.ulnar_deviation_rad[g.top] == pytest.approx(-0.6 - np.deg2rad(12))
        assert path.forearm_rad[81] - path.forearm_rad[80] == pytest.approx(0.0125)
        # An in-place projection must not overwrite the reference path.
        path.pelvis_m[g.top, 1] = -0.25
        path.grip_m[:] = base.grip_m * 0.9
        path.ulnar_deviation_rad[:] = base.ulnar_deviation_rad
        return path

    result = compose_operators(g, base, spec, calibrate_arc=arc, project=project)
    assert calls == ["arc", "project"]
    assert result.requested_params == spec
    assert result.achieved_params.achieved_chs_mph is None
    assert result.achieved_params.face_rotation_scale == pytest.approx(1.25)
    assert result.achieved_params.achieved_release_phase == pytest.approx(0.6)
    assert result.deltas["lateral_shift_scale"] == pytest.approx(-0.15)
    assert result.deltas["arc_length_scale"] == pytest.approx(-0.22)
    assert result.deltas["plane_tilt_deg"] == pytest.approx(-6)
    assert result.deltas["lag_delta_deg"] == pytest.approx(-12)
    assert result.deltas["target_chs_mph"] is None
    assert base.pelvis_m[g.top, 1] == -0.2
    assert result.channels.pelvis_m[g.top, 1] == -0.25


@pytest.mark.parametrize("club,tilt,lag", [("driver", -6, -12), ("7iron", 5, 10)])
def test_signed_measurements_and_anchored_projection(
    club: str, tilt: float, lag: float
) -> None:
    g, base = baseline()
    spec = SwingFamilySpec.model_validate(
        {"club": club, "plane_tilt_deg": tilt, "lag_delta_deg": lag}
    )
    result = compose_operators(g, base, spec, project=lambda p: p)
    assert result.achieved_params.plane_tilt_deg == pytest.approx(tilt)
    assert result.achieved_params.lag_delta_deg == pytest.approx(lag)
    np.testing.assert_array_equal(result.channels.grip_m[[0, 80]], base.grip_m[[0, 80]])


def test_missing_or_unobservable_channels_are_never_guessed() -> None:
    g, base = baseline()
    base.pelvis_m[:] = 0
    base.forearm_rad[:] = 2
    base.grip_m[:] = 0
    result = compose_operators(
        g, base, SwingFamilySpec(club="driver"), project=lambda p: p
    )
    for key in (
        "plane_tilt_deg",
        "lateral_shift_scale",
        "arc_length_scale",
        "face_rotation_scale",
    ):
        assert result.deltas[key] is None
    assert result.deltas["lag_delta_deg"] == 0


def test_delivery_deltas_use_only_solved_evidence() -> None:
    spec = SwingFamilySpec(club="driver", target_chs_mph=125)
    measured = AchievedParams(achieved_chs_mph=124.94)
    assert parameter_deltas(spec, measured)["target_chs_mph"] == pytest.approx(-0.06)
    tempo = SwingFamilySpec(club="driver", tempo_scale=1.3)
    assert parameter_deltas(tempo, measured)["tempo_scale"] is None
    assert parameter_deltas(tempo, measured, achieved_retiming_alpha=1.25)[
        "tempo_scale"
    ] == pytest.approx(-0.05)
    assert all(v is None for v in parameter_deltas(tempo, None).values())


def test_missing_arc_or_failed_projection_is_fatal() -> None:
    g, base = baseline()
    with pytest.raises(ValueError, match="arc"):
        compose_operators(
            g,
            base,
            SwingFamilySpec(club="driver", arc_length_scale=0.88),
            project=lambda p: p,
        )

    def fail(_: SwingChannels) -> SwingChannels:
        raise RuntimeError("closure failed")

    with pytest.raises(RuntimeError, match="closure failed"):
        compose_operators(g, base, SwingFamilySpec(club="driver"), project=fail)


@pytest.mark.parametrize("stage", ["arc", "projection"])
@pytest.mark.parametrize("defect", ["nonfinite", "address", "impact", "frame", "size"])
def test_reject_bad_provider_outputs(stage: str, defect: str) -> None:
    g, base = baseline()

    def broken(p: SwingChannels) -> SwingChannels:
        if defect == "frame":
            p.grip_frames[10] *= -1
        elif defect == "nonfinite":
            p.pelvis_m[5] = np.nan
        elif defect == "size":
            return replace(p, forearm_rad=p.forearm_rad[:-1])
        else:
            p.grip_m[0 if defect == "address" else g.impact, 1] = 0.1
        return p

    with pytest.raises(ValueError):
        compose_operators(
            g,
            base,
            SwingFamilySpec(
                club="7iron", arc_length_scale=1.12 if stage == "arc" else 1
            ),
            calibrate_arc=lambda p, k: broken(p),
            project=broken if stage == "projection" else lambda p: p,
        )
    assert np.isfinite(base.pelvis_m).all()
    assert base.grip_m[g.impact, 1] == 0


def test_optional_contact_evidence_follows_projection() -> None:
    from tests.unit.swing_comparison.test_lateral_shift import evidence

    g, base = baseline()

    def project(p: SwingChannels) -> SwingChannels:
        p.pelvis_m[40, 1] = -0.3
        return p

    result = compose_operators(
        g,
        base,
        SwingFamilySpec(club="driver"),
        project=project,
        contacts=lambda p: evidence(p.pelvis_m),
        min_loaded_n=10,
    )
    assert result.balance is not None
    assert result.balance.com_m[40, 1] == pytest.approx(-0.075)
    assert result.achieved_params.max_moment_residual_nm == pytest.approx(15)
    assert result.achieved_params.min_friction_margin_n == 50
    assert result.achieved_params.lateral_shift_scale == pytest.approx(1.5)
