"""Unit tests for ISP WP-1 shaft-and-hub ISP core contract and FSP separation (#16016)."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, is_dataclass

import numpy as np
import pytest

from src.shared.python.biomechanics.swing_plane_analysis import (
    SwingPlaneAnalyzer,
    compute_unsigned_fsp_separation_deg,
)
from src.shared.python.spatial_algebra.reference_frames import (
    InstantaneousSwingPlaneState,
    compute_isp_sequence,
    compute_shaft_hub_isp,
)

pytestmark = pytest.mark.unit

_O = [0.0, 0.0, 0.0]
_X = [1.0, 0.0, 0.0]
_Y = [0.0, 1.0, 0.0]
_Z = [0.0, 0.0, 1.0]


class TestInstantaneousSwingPlaneState:
    """Contract tests for InstantaneousSwingPlaneState dataclass."""

    def test_is_frozen_dataclass(self) -> None:
        """Verify InstantaneousSwingPlaneState is a frozen dataclass."""
        assert is_dataclass(InstantaneousSwingPlaneState)
        state = compute_shaft_hub_isp(_O, _X, _O, [0.0, 5.0, 0.0])
        with pytest.raises(FrozenInstanceError):
            state.valid = False  # type: ignore[misc]


class TestComputeShaftHubIsp:
    """Tests for single-frame shaft-and-hub ISP calculation."""

    def test_orthonormal_basis_and_relative_velocity_projection(self) -> None:
        """Verify orthonormal {s, t, n} with radial velocity projected out."""
        st = compute_shaft_hub_isp(
            [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 2.0, 0.0], [4.0, 6.0, 0.0]
        )
        assert st.valid and not st.shaft_degenerate
        assert not st.motion_degenerate and not st.collinear_degenerate
        np.testing.assert_allclose(st.shaft_axis_s, _X, atol=1e-12)
        np.testing.assert_allclose(st.sweep_tangent_t, _Y, atol=1e-12)
        np.testing.assert_allclose(st.normal_n, _Z, atol=1e-12)
        assert float(np.dot(st.shaft_axis_s, st.sweep_tangent_t)) == pytest.approx(0.0)
        assert float(np.dot(st.shaft_axis_s, st.normal_n)) == pytest.approx(0.0)
        assert float(np.dot(st.sweep_tangent_t, st.normal_n)) == pytest.approx(0.0)
        assert st.inclination_deg == pytest.approx(0.0, abs=1e-9)

    def test_galilean_velocity_shift_invariance(self) -> None:
        """Verify adding uniform velocity to hub and head preserves ISP."""
        hub_p, head_p = np.array([0.2, -0.1, 0.9]), np.array([0.9, 0.3, 0.2])
        hub_v, head_v = np.array([0.5, -0.2, 0.1]), np.array([2.5, 4.8, -1.9])
        dv = np.array([-3.0, 7.5, 2.2])
        base = compute_shaft_hub_isp(hub_p, head_p, hub_v, head_v)
        sh = compute_shaft_hub_isp(hub_p, head_p, hub_v + dv, head_v + dv)
        np.testing.assert_allclose(sh.shaft_axis_s, base.shaft_axis_s, atol=1e-12)
        np.testing.assert_allclose(sh.sweep_tangent_t, base.sweep_tangent_t, atol=1e-12)
        np.testing.assert_allclose(sh.normal_n, base.normal_n, atol=1e-12)
        assert sh.inclination_deg == pytest.approx(base.inclination_deg, abs=1e-12)
        assert sh.direction_deg == pytest.approx(base.direction_deg, abs=1e-12)

    def test_normal_sign_convention_priority(self) -> None:
        """Verify previous_normal > reference_normal > world +z / dominant axis."""
        v_neg_y = [0.0, -5.0, 0.0]
        np.testing.assert_allclose(
            compute_shaft_hub_isp(_O, _X, _O, v_neg_y).normal_n, _Z, atol=1e-12
        )
        ref = compute_shaft_hub_isp(
            _O, _X, _O, v_neg_y, reference_normal=[0.0, 0.0, -1.0]
        )
        np.testing.assert_allclose(ref.normal_n, [0.0, 0.0, -1.0], atol=1e-12)
        prev = compute_shaft_hub_isp(
            _O, _X, _O, v_neg_y, previous_normal=_Z, reference_normal=[0.0, 0.0, -1.0]
        )
        np.testing.assert_allclose(prev.normal_n, _Z, atol=1e-12)

    def test_vertical_and_inclined_plane_angles(self) -> None:
        """Verify vertical (dominant axis positive) and 45-deg inclined angles."""
        vert = compute_shaft_hub_isp(_O, _X, _O, [0.0, 0.0, 5.0])
        assert vert.valid and vert.inclination_deg == pytest.approx(90.0, abs=1e-9)
        assert vert.direction_deg == pytest.approx(90.0, abs=1e-9)
        np.testing.assert_allclose(vert.normal_n, _Y, atol=1e-12)

        s2 = 1.0 / np.sqrt(2.0)
        incl = compute_shaft_hub_isp(_O, [s2, 0.0, -s2], _O, [0.0, 3.0, 0.0])
        assert incl.valid and incl.inclination_deg == pytest.approx(45.0, abs=1e-9)
        assert incl.direction_deg == pytest.approx(0.0, abs=1e-9)
        np.testing.assert_allclose(incl.normal_n, [s2, 0.0, s2], atol=1e-12)

    @pytest.mark.parametrize("bad", [_O, [np.nan, 0.0, 1.0], [2.0, 0.0, 0.0]])
    def test_bad_previous_normal_falls_back(self, bad: list[float]) -> None:
        """Verify non-finite or non-unit previous_normal falls back cleanly."""
        st = compute_shaft_hub_isp(_O, _X, _O, [0.0, -5.0, 0.0], previous_normal=bad)
        assert st.valid
        np.testing.assert_allclose(st.normal_n, _Z, atol=1e-12)

    @pytest.mark.parametrize(
        ("head_pos", "head_vel", "flags"),
        [
            (_O, [0.0, 5.0, 0.0], (True, False, False)),
            (_X, _O, (False, True, False)),
            (_X, [5.0, 0.0, 0.0], (False, False, True)),
        ],
    )
    def test_degeneracy_flags(
        self,
        head_pos: list[float],
        head_vel: list[float],
        flags: tuple[bool, bool, bool],
    ) -> None:
        """Verify explicit shaft, motion, and collinear degeneracy flags."""
        st = compute_shaft_hub_isp(_O, head_pos, _O, head_vel)
        assert (
            st.shaft_degenerate,
            st.motion_degenerate,
            st.collinear_degenerate,
        ) == flags
        assert not st.valid

    def test_invalid_inputs_raise_value_error(self) -> None:
        """Verify fail-closed ValueError on bad shapes, non-finite inputs, or tol."""
        with pytest.raises(ValueError):
            compute_shaft_hub_isp([0.0, 0.0], _X, _O, _Y)
        with pytest.raises(ValueError):
            compute_shaft_hub_isp([np.nan, 0.0, 0.0], _X, _O, _Y)
        with pytest.raises(ValueError):
            compute_shaft_hub_isp(_O, _X, _O, _Y, tolerance=0.0)


class TestComputeIspSequence:
    """Tests for temporal ISP sequence computation and continuity."""

    def test_temporal_normal_continuity_across_vertical_crossing(self) -> None:
        """Verify normal continuity when plane tilts smoothly across vertical."""
        th = np.linspace(0.3, np.pi - 0.3, 12)
        hub_p, hub_v = np.zeros((12, 3)), np.zeros((12, 3))
        head_p = np.tile(_X, (12, 1))
        head_v = np.column_stack([np.zeros(12), np.cos(th), np.sin(th)])
        states = compute_isp_sequence(hub_p, head_p, hub_v, head_v)
        assert len(states) == 12 and all(s.valid for s in states)
        for i in range(1, 12):
            assert float(np.dot(states[i - 1].normal_n, states[i].normal_n)) > 0.8

    def test_invalid_frame_does_not_propagate_degeneracy(self) -> None:
        """Verify degenerate middle frames do not corrupt subsequent valid frames."""
        z4 = np.zeros((4, 3))
        head_p = np.array([_X, _X, _O, _X])
        head_v = np.array([[0.0, 2.0, 0.0], _O, [0.0, 2.0, 0.0], [0.0, 2.0, 0.0]])
        st = compute_isp_sequence(z4, head_p, z4, head_v)
        assert st[0].valid and not st[1].valid and st[1].motion_degenerate
        assert not st[2].valid and st[2].shaft_degenerate and st[3].valid
        np.testing.assert_allclose(st[3].normal_n, st[0].normal_n, atol=1e-12)

    def test_empty_sequence_and_shape_mismatch(self) -> None:
        """Verify empty (0, 3) input returns empty tuple and mismatched shape raises."""
        e = np.zeros((0, 3))
        assert compute_isp_sequence(e, e, e, e) == ()
        with pytest.raises(ValueError):
            compute_isp_sequence(
                np.zeros((3, 3)), np.zeros((2, 3)), np.zeros((3, 3)), np.zeros((3, 3))
            )


class TestFspSeparationAndAnalyzerDelegation:
    """Tests for FSP separation and SwingPlaneAnalyzer.analyze_instantaneous_sequence."""

    def test_unsigned_fsp_separation_sign_invariant_and_bounds(self) -> None:
        """Verify separation angle is in [0, 90] and invariant to sign flips."""
        n1 = np.array(_Z)
        n2 = np.array([1.0, 0.0, 1.0]) / np.sqrt(2.0)
        assert compute_unsigned_fsp_separation_deg(n1, n1) == pytest.approx(0.0)
        assert compute_unsigned_fsp_separation_deg(n1, -n1) == pytest.approx(0.0)
        assert compute_unsigned_fsp_separation_deg(n1, n2) == pytest.approx(45.0)
        assert compute_unsigned_fsp_separation_deg(n1, -n2) == pytest.approx(45.0)
        assert compute_unsigned_fsp_separation_deg(-n1, n2) == pytest.approx(45.0)
        assert compute_unsigned_fsp_separation_deg(n1, np.array(_X)) == pytest.approx(
            90.0
        )

    @pytest.mark.parametrize(
        "bad",
        [
            np.zeros(3),
            np.array([np.nan, 0.0, 1.0]),
            np.array([np.inf, 0.0, 1.0]),
            np.array([1.0, 0.0]),
        ],
    )
    def test_unsigned_fsp_separation_fail_closed(self, bad: np.ndarray) -> None:
        """Verify zero, non-finite, or wrong-shape normals raise ValueError."""
        v = np.array(_Z)
        with pytest.raises(ValueError):
            compute_unsigned_fsp_separation_deg(bad, v)
        with pytest.raises(ValueError):
            compute_unsigned_fsp_separation_deg(v, bad)

    def test_analyzer_delegates_to_compute_isp_sequence(self) -> None:
        """Verify analyze_instantaneous_sequence matches compute_isp_sequence."""
        z3 = np.zeros((3, 3))
        head_p = np.array([_X, [0.8, 0.6, 0.0], _Y])
        head_v = np.array([[0.0, 4.0, 0.0], [-2.4, 3.2, 0.0], [-4.0, 0.0, 0.0]])
        via_a = SwingPlaneAnalyzer().analyze_instantaneous_sequence(
            z3, head_p, z3, head_v
        )
        via_f = compute_isp_sequence(z3, head_p, z3, head_v)
        assert len(via_a) == len(via_f) == 3
        for a, b in zip(via_a, via_f, strict=True):
            assert a.valid == b.valid
            np.testing.assert_allclose(a.normal_n, b.normal_n, atol=1e-12)
            np.testing.assert_allclose(a.shaft_axis_s, b.shaft_axis_s, atol=1e-12)
            np.testing.assert_allclose(a.sweep_tangent_t, b.sweep_tangent_t, atol=1e-12)
