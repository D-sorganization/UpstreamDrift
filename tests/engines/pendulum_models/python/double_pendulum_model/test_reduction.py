"""Regenerate the synthetic M1 export and check it through the dynamics (#18196)."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.engines.pendulum_models.python.double_pendulum_model import (
    DoublePendulumDynamics,
    DoublePendulumParameters,
    DoublePendulumState,
    reduction,
)
from src.shared.python.motion_matching.execution.golfer_reference_specs import (
    reference_spec,
)
from src.shared.python.motion_matching.same_input import InputBundle

pytestmark = pytest.mark.unit


def _synthetic() -> InputBundle:
    """Accelerating lead shoulder with a swinging arm in a vertical plane."""
    spec = reference_spec("driver")
    order = tuple(spec["coordinate_order"])
    t = np.arange(4) / 8
    q = np.zeros((len(t), len(order)))
    v = np.zeros_like(q)
    for name, pos, vel in (
        ("TranslationInputX", t**2, 2 * t),
        ("LSInputY", t, np.ones_like(t)),
    ):
        q[:, order.index(name)] = pos
        v[:, order.index(name)] = vel
    return InputBundle(
        json.dumps(spec, sort_keys=True).encode(),
        order,
        float(t[1]),
        q[0],
        v[0],
        np.zeros_like(q[1:]),
        q,
        v,
        "synthetic-open-grip",
    )


def test_locked_lower_inertia_reaches_mass_matrix() -> None:
    params = DoublePendulumParameters.default()
    lower = replace(params.lower_segment, locked_inertia_about_com=0.032)
    model = DoublePendulumDynamics(replace(params, lower_segment=lower))
    expected = 0.032 + lower.total_mass * lower.center_of_mass_distance**2
    assert model.mass_matrix(0.0)[1][1] == pytest.approx(expected)
    for bad in (True, 0, -1, np.nan, np.inf, 10**400):
        with pytest.raises(ValueError):
            replace(lower, locked_inertia_about_com=bad)


def test_regenerate_m1_from_current_driver(tmp_path: Path) -> None:
    bundle = _synthetic()
    target = tmp_path / "m1.json"
    bundle.save(tmp_path / "source.npz")
    reduction.main([str(tmp_path / "source.npz"), str(target)])

    def read(path: Path) -> Any:
        return json.loads(path.read_text(), parse_float=lambda s: round(float(s), 9))

    assert read(target) == read(
        Path(__file__).resolve().parents[5]
        / "docs/development/evidence/18196_m1_driver.json"
    )
    data = json.loads(target.read_text())
    assert data["source_model_sha256"] == bundle.spec_sha256
    assert data["inertia_status"] == "inertia unqualified"
    result = reduction.reduce_bundle(bundle)
    arm, club = result.parameters.upper_segment, result.parameters.lower_segment
    assert arm.mass_kg == pytest.approx(2.1138 + 2 * 0.6318)
    assert club.total_mass == pytest.approx(0.313 + 2 * 0.5491357853472616 + 0.01)
    assert arm.length_m == pytest.approx(0.30435249856404367 + 2 * 0.14526160252728315)
    assert result.parameters.projected_gravity == pytest.approx(9.80665)
    model = DoublePendulumDynamics(result.parameters)
    for index, hub in enumerate(result.hubs):
        assert hub.velocity_m_s == pytest.approx(
            (-2 * index * bundle.dt_s, 0), abs=1e-12
        )
        assert hub.acceleration_m_s2 == pytest.approx((-2, 0), abs=1e-12)
        state = DoublePendulumState(0.1, -0.3, 0, 0)
        model.derivatives(index * bundle.dt_s, state, hub=hub)


@pytest.mark.parametrize("bad", [True, 0, -1, np.nan, np.inf, 1e308])
def test_invalid_clock_is_refused(bad: float) -> None:
    bundle = _synthetic()
    with pytest.raises(ValueError):
        reduction.reduce_bundle(replace(bundle, dt_s=bad, effort_hold_dt_s=None))


def test_degenerate_or_nonfinite_motion_is_refused() -> None:
    bundle = _synthetic()
    bundle.reference_q[:] = 0
    with pytest.raises(ValueError, match="collinear"):
        reduction.reduce_bundle(bundle)
    bundle.reference_q[-1, 1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        reduction.reduce_bundle(bundle)


def test_hub_tracks_the_proximal_frame_and_clock() -> None:
    bundle = _synthetic()
    t = np.arange(bundle.steps + 1) * bundle.dt_s
    bundle.reference_q[:, bundle.coordinate_order.index("HipInputY")] = t**2
    result = reduction.reduce_bundle(bundle)
    np.testing.assert_allclose([h.angle_rad for h in result.hubs], t**2, atol=1e-12)
    np.testing.assert_allclose([h.omega_rad_s for h in result.hubs], 2 * t, atol=1e-12)
    np.testing.assert_allclose([h.alpha_rad_s2 for h in result.hubs], 2, atol=1e-12)


@pytest.mark.parametrize("mass", [True, 0.0, np.nan, 10.0])
def test_invalid_head_mass_rejected(mass: float) -> None:
    bundle = _synthetic()
    spec = json.loads(bundle.spec_bytes)
    spec["club"]["head_mass_kg"] = mass
    with pytest.raises(ValueError, match="mass"):
        reduction.reduce_bundle(replace(bundle, spec_bytes=json.dumps(spec).encode()))


def test_single_precision_motion_exports(tmp_path: Path) -> None:
    bundle = _synthetic()
    motion = replace(bundle, reference_q=bundle.reference_q.astype(np.float32))
    motion.save(tmp_path / "motion.npz")
    reduction.main([str(tmp_path / "motion.npz"), str(tmp_path / "float32.json")])
    assert json.loads((tmp_path / "float32.json").read_text())["dt_s"] == bundle.dt_s


def test_export_refuses_an_unsolvable_mass_matrix() -> None:
    bundle = _synthetic()
    spec = json.loads(bundle.spec_bytes)
    scale = 1e-10
    for body in spec["bodies"]:
        for solid in body["solids"]:
            solid["mass_kg"] *= scale
            solid["inertia_com_kg_m2"] = (
                np.array(solid["inertia_com_kg_m2"]) * scale
            ).tolist()
    spec["club"]["head_mass_kg"] *= scale
    with pytest.raises(ValueError, match="mass matrix"):
        reduction.reduce_bundle(replace(bundle, spec_bytes=json.dumps(spec).encode()))
