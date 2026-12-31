"""Cuff surface step and swing-margin gate for the blended trail wrist (#15329).

Thresholds live in ``blended_wrist_gate_15329`` of ``hand_visual_quality.json``;
the rings below are synthetic float64 cuffs, so the gate runs offline.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping

import numpy as np
import pytest

from src.shared.python.model_appearance.hand_backends.qa import (
    load_hand_visual_quality,
)
from src.shared.python.model_appearance.hand_backends.wrist_blend_gate import (
    CuffStepMetric,
    SwingPhaseMarginSample,
    WristBlendGateConfig,
    measure_cuff_surface_step,
    verify_blended_wrist_swing_margins,
    verify_cuff_surface_step,
)

pytestmark = pytest.mark.unit

_Q = load_hand_visual_quality()
_RAW_SECTION = _Q["blended_wrist_gate_15329"]
if not isinstance(_RAW_SECTION, Mapping):
    raise TypeError("blended_wrist_gate_15329 must be a mapping")
_RAW: Mapping[str, object] = _RAW_SECTION
_CFG = WristBlendGateConfig.from_mapping(_RAW)
_REST_EDGE_M = 0.010
_CUFF_RADIUS_M = 0.028
_RING_VERTICES = 16


def _rings(step_m: float, dihedral_deg: float, stretch: float) -> dict[str, np.ndarray]:
    """Proximal/distal cuff rings about ``x`` with paired outward normals."""
    theta = np.linspace(0.0, 2.0 * np.pi, _RING_VERTICES, endpoint=False)
    cos, sin, zero = np.cos(theta), np.sin(theta), np.zeros_like(theta)
    r_dist = _CUFF_RADIUS_M + step_m
    tilt = np.deg2rad(dihedral_deg)
    return {
        "proximal_ring_m": np.column_stack(
            [zero, _CUFF_RADIUS_M * cos, _CUFF_RADIUS_M * sin]
        ),
        "distal_ring_m": np.column_stack(
            [zero + _REST_EDGE_M * stretch, r_dist * cos, r_dist * sin]
        ),
        "proximal_normals": np.column_stack([zero, cos, sin]),
        "distal_normals": np.column_stack(
            [zero + np.sin(tilt), np.cos(tilt) * cos, np.cos(tilt) * sin]
        ),
    }


def _smooth() -> dict[str, np.ndarray]:
    """A blended cuff: every measure at half its allowance."""
    return _rings(
        step_m=0.5 * _CFG.max_cuff_surface_step_m,
        dihedral_deg=0.5 * _CFG.max_cuff_dihedral_step_deg,
        stretch=1.0,
    )


def _measure(rings: dict[str, np.ndarray], bend_deg: float) -> CuffStepMetric:
    return measure_cuff_surface_step(
        **rings, rest_edge_length_m=_REST_EDGE_M, wrist_bend_deg=bend_deg
    )


def _samples(**override: float) -> list[SwingPhaseMarginSample]:
    """One sample per required phase, each with a margin above every floor."""
    values = {
        "trail_wrist_margin_deg": 2.0 * _CFG.min_trail_wrist_margin_deg,
        "trail_elbow_margin_deg": 2.0 * _CFG.min_trail_elbow_margin_deg,
        "trail_elbow_flexion_deg": 2.0 * _CFG.min_trail_elbow_flexion_deg,
    }
    values.update(override)
    return [SwingPhaseMarginSample(phase=p, **values) for p in _CFG.swing_phases]


def test_config_covers_bends_past_twenty_degrees_and_keeps_default_seat() -> None:
    assert min(_CFG.wrist_bend_sweep_deg) >= 20.0
    assert set(_CFG.swing_phases) == {"address", "top", "impact", "finish"}
    assert _CFG.min_longitudinal_edge_stretch < 1.0
    assert _CFG.max_longitudinal_edge_stretch > 1.0
    assert _Q["owner_trail_seat"] == "palm_on_thumb"  # default seat untouched


@pytest.mark.parametrize("bend_deg", _CFG.wrist_bend_sweep_deg)
def test_measure_reads_radial_step_dihedral_and_stretch(bend_deg: float) -> None:
    metric = _measure(_rings(0.0006, 9.5, 1.04), bend_deg)
    assert metric.wrist_bend_deg == bend_deg
    assert metric.max_radial_step_m == pytest.approx(0.0006, abs=1e-12)
    assert metric.max_dihedral_step_deg == pytest.approx(9.5, abs=1e-9)
    expected = np.hypot(1.04 * _REST_EDGE_M, 0.0006) / _REST_EDGE_M
    assert metric.max_edge_stretch == pytest.approx(expected, rel=1e-12)
    assert metric.min_edge_stretch == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("bend_deg", _CFG.wrist_bend_sweep_deg)
def test_blended_cuff_passes_at_every_bend(bend_deg: float) -> None:
    verify_cuff_surface_step(_measure(_smooth(), bend_deg), _CFG)


@pytest.mark.parametrize(
    ("rings", "reason"),
    [
        (lambda: _rings(2.0 * _CFG.max_cuff_surface_step_m, 0.0, 1.0), "radial"),
        (lambda: _rings(0.0, 2.0 * _CFG.max_cuff_dihedral_step_deg, 1.0), "dihedral"),
        (lambda: _rings(0.0, 0.0, 1.5 * _CFG.max_longitudinal_edge_stretch), "stretch"),
        (lambda: _rings(0.0, 0.0, 0.5 * _CFG.min_longitudinal_edge_stretch), "stretch"),
    ],
)
def test_rigid_cuff_fails_closed(rings: object, reason: str) -> None:
    bend = max(_CFG.wrist_bend_sweep_deg)
    metric = _measure(rings(), bend)  # type: ignore[operator]
    with pytest.raises(ValueError, match=rf"cuff .*{reason}"):
        verify_cuff_surface_step(metric, _CFG)


def test_measure_leaves_caller_arrays_alone() -> None:
    rings = _smooth()
    before = {k: v.copy() for k, v in rings.items()}
    _measure(rings, 25.0)
    for key, value in rings.items():
        np.testing.assert_array_equal(value, before[key])


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r.update(distal_ring_m=r["distal_ring_m"][:-1]),
        lambda r: r.update(proximal_ring_m=r["proximal_ring_m"][:3]),
        lambda r: r["distal_ring_m"].__setitem__((0, 0), np.nan),
        lambda r: r["proximal_normals"].__setitem__((1, 1), np.inf),
        lambda r: r["distal_normals"].__setitem__(0, 0.0),
    ],
)
def test_measure_rejects_bad_rings(mutate: object) -> None:
    rings = _smooth()
    mutate(rings)  # type: ignore[operator]
    with pytest.raises(ValueError):
        _measure(rings, 25.0)


@pytest.mark.parametrize("bad", [float("nan"), -1.0, True])
def test_measure_rejects_bad_scalars(bad: float) -> None:
    with pytest.raises((TypeError, ValueError)):
        measure_cuff_surface_step(
            **_smooth(), rest_edge_length_m=_REST_EDGE_M, wrist_bend_deg=bad
        )  # type: ignore[arg-type]
    with pytest.raises((TypeError, ValueError)):
        measure_cuff_surface_step(
            **_smooth(), rest_edge_length_m=bad, wrist_bend_deg=25.0
        )  # type: ignore[arg-type]


def test_swing_margins_pass_and_report_the_worst_phase() -> None:
    samples = _samples()
    worst = dataclasses.replace(
        samples[1], trail_wrist_margin_deg=1.5 * _CFG.min_trail_wrist_margin_deg
    )
    samples[1] = worst
    report = verify_blended_wrist_swing_margins(samples, _CFG)
    assert report.passed is True
    assert report.worst_wrist_margin_deg == worst.trail_wrist_margin_deg
    assert report.worst_elbow_margin_deg == samples[0].trail_elbow_margin_deg
    assert report.min_elbow_flexion_deg == samples[0].trail_elbow_flexion_deg


@pytest.mark.parametrize(
    ("field", "floor", "word"),
    [
        ("trail_wrist_margin_deg", "min_trail_wrist_margin_deg", "wrist"),
        ("trail_elbow_margin_deg", "min_trail_elbow_margin_deg", "elbow"),
        ("trail_elbow_flexion_deg", "min_trail_elbow_flexion_deg", "elbow"),
    ],
)
def test_swing_margin_below_floor_fails_closed(
    field: str, floor: str, word: str
) -> None:
    samples = _samples()
    low = 0.5 * getattr(_CFG, floor)
    samples[2] = dataclasses.replace(samples[2], **{field: low})
    with pytest.raises(ValueError, match=rf"impact.*{word}"):
        verify_blended_wrist_swing_margins(samples, _CFG)


def test_swing_margins_need_every_phase_once() -> None:
    samples = _samples()
    with pytest.raises(ValueError, match="phase"):
        verify_blended_wrist_swing_margins(samples[:-1], _CFG)
    with pytest.raises(ValueError, match="phase"):
        verify_blended_wrist_swing_margins([*samples, samples[0]], _CFG)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), True])
def test_sample_rejects_non_finite_or_bool(bad: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        SwingPhaseMarginSample(
            phase="top",
            trail_wrist_margin_deg=bad,  # type: ignore[arg-type]
            trail_elbow_margin_deg=1.0,
            trail_elbow_flexion_deg=1.0,
        )


def test_config_rejects_nan_bool_and_inverted_stretch() -> None:
    with pytest.raises(ValueError):
        WristBlendGateConfig.from_mapping({**_RAW, "max_cuff_surface_step_m": np.nan})
    with pytest.raises(TypeError):
        WristBlendGateConfig.from_mapping({**_RAW, "min_trail_elbow_flexion_deg": True})
    with pytest.raises(ValueError):
        WristBlendGateConfig.from_mapping(
            {**_RAW, "min_longitudinal_edge_stretch": 1.1}
        )
    with pytest.raises(ValueError):
        WristBlendGateConfig.from_mapping({**_RAW, "swing_phases": []})
    missing = {k: v for k, v in _RAW.items() if k != "max_cuff_dihedral_step_deg"}
    with pytest.raises(ValueError):
        WristBlendGateConfig.from_mapping(missing)


# Review 6379951358: a metric that cannot be compared must not pass the gate.
_CUFF_FIELDS = tuple(f.name for f in dataclasses.fields(CuffStepMetric))


def _metric_kwargs() -> dict[str, object]:
    metric = _measure(_smooth(), _CFG.wrist_bend_sweep_deg[-1])
    return {name: getattr(metric, name) for name in _CUFF_FIELDS}


@pytest.mark.parametrize("field", _CUFF_FIELDS)
@pytest.mark.parametrize(
    ("bad", "error"),
    [
        (float("nan"), ValueError),
        (float("inf"), ValueError),
        (-1.0, ValueError),
        (True, TypeError),
        (np.True_, TypeError),
        ("0.1", TypeError),
    ],
)
def test_cuff_metric_rejects_unusable_values(
    field: str, bad: object, error: type[Exception]
) -> None:
    with pytest.raises(error, match=field):
        CuffStepMetric(**{**_metric_kwargs(), field: bad})  # type: ignore[arg-type]


def test_cuff_metric_rejects_an_inverted_stretch_band() -> None:
    kwargs = _metric_kwargs()
    kwargs["max_edge_stretch"] = 0.5 * float(kwargs["min_edge_stretch"])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="min_edge_stretch"):
        CuffStepMetric(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize("key", list(_smooth()))
@pytest.mark.parametrize(
    "convert",
    [
        pytest.param(lambda a: a > 0, id="bool"),
        pytest.param(lambda a: a.astype(np.complex128), id="complex"),
        pytest.param(lambda a: a.astype(object), id="object"),
    ],
)
def test_measure_rejects_non_real_rings(key: str, convert: object) -> None:
    rings = _smooth()
    rings[key] = convert(rings[key])  # type: ignore[operator]
    with pytest.raises(TypeError, match=key):
        _measure(rings, _CFG.wrist_bend_sweep_deg[-1])


def test_each_cuff_edge_may_have_its_own_rest_length() -> None:
    rings = _smooth()
    own = np.linalg.norm(rings["distal_ring_m"] - rings["proximal_ring_m"], axis=1)
    metric = measure_cuff_surface_step(
        **rings, rest_edge_length_m=own, wrist_bend_deg=25.0
    )
    assert metric.min_edge_stretch == pytest.approx(1.0)
    assert metric.max_edge_stretch == pytest.approx(1.0)
    for bad in (own[:-1], np.zeros_like(own), np.full_like(own, np.nan)):
        with pytest.raises(ValueError, match="rest_edge_length_m"):
            measure_cuff_surface_step(
                **rings, rest_edge_length_m=bad, wrist_bend_deg=25.0
            )
    with pytest.raises(TypeError, match="rest_edge_length_m"):
        measure_cuff_surface_step(
            **rings, rest_edge_length_m=own > 0.0, wrist_bend_deg=25.0
        )
