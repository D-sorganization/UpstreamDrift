"""Penetration and clearance metrics for hand visual backends."""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import numpy as np
import pytest

from scripts.render_hand_backend_comparison import _metrics_for_backend
from src.shared.python.grip_spec import GripSpec
from src.shared.python.hand_size import hand_mesh_scale
from src.shared.python.model_appearance.geometry import Mesh
from src.shared.python.model_appearance.grip_hand_mesh import (
    FINGER_NAMES,
    HandMeshParams,
    build_grip_hand_mesh,
)
from src.shared.python.model_appearance.grip_pose import Hand
from src.shared.python.model_appearance.hand_backends.comparison import (
    build_for_comparison,
)
from src.shared.python.model_appearance.hand_backends.golf_grip import load_golf_grip
from src.shared.python.model_appearance.hand_backends.metrics import (
    grip_shaft_penetration_fraction,
    inter_finger_penetration_fraction,
    result_grip_penetration_fraction,
)
from src.shared.python.model_appearance.hand_backends.procedural_settings import (
    DEFAULT_VISUAL_GRIP_RADIUS_M,
    HandVisualSettings,
)
from src.shared.python.model_appearance.hand_backends.skinned_human import (
    build_hand_visual as build_skinned_hand,
    default_settings as default_skinned_settings,
)
from src.shared.python.model_appearance.hand_backends.tapered_grip import (
    TaperedGripProfile,
    hand_frame_anchor,
    tapered_grip_radius,
)
from src.shared.python.model_appearance.hand_backends.types import HandVisualResult

pytestmark = pytest.mark.unit

_PROFILE = TaperedGripProfile(0.014, 0.010, 0.26, 0.012, 0.003)
_UNIT_MESH = Mesh(
    np.array([[0.02, 0.0, 0.0], [0.0, 0.02, 0.0], [-0.02, 0.0, 0.0]]),
    np.array([[0, 1, 2]], dtype=np.int64),
)
_PEN = grip_shaft_penetration_fraction


def _tri(points: np.ndarray) -> Mesh:
    """Wrap an ``(N, 3)`` array of points as a triangle mesh."""
    n = len(points)
    return Mesh(points, np.array([[0, min(1, n - 1), min(2, n - 1)]], dtype=np.int64))


@pytest.mark.parametrize("backend_id", ["capsule", "procedural_skin"])
def test_no_shaft_or_finger_penetration_beyond_tolerance(backend_id: str) -> None:
    """Shaft and finger penetration stay inside the configured tolerance."""
    spec = GripSpec.legacy()
    settings = HandVisualSettings()
    for role in ("lead", "trail"):
        vis = build_for_comparison(
            backend_id,
            spec,
            role,
            grip_radius_m=DEFAULT_VISUAL_GRIP_RADIUS_M,
            settings=settings,
        )
        shaft_pct = _PEN(
            vis.mesh,
            grip_radius_m=DEFAULT_VISUAL_GRIP_RADIUS_M,
            tolerance_m=settings.shaft_penetration_tolerance_m,
        )
        hand = Hand.LEAD if role == "lead" else Hand.TRAIL
        reference = build_grip_hand_mesh(
            hand,
            grip_radius_m=DEFAULT_VISUAL_GRIP_RADIUS_M,
            pose=spec.to_grip_pose(),
            params=HandMeshParams(scale=hand_mesh_scale(spec.hand_size.length_m)),
        )
        finger_clouds = [
            (part.finger, part.mesh.vertices)
            for part in reference.components
            if part.finger in FINGER_NAMES and part.name.endswith("_proximal")
        ]
        finger_pct = inter_finger_penetration_fraction(
            finger_clouds,
            tolerance_m=settings.finger_penetration_tolerance_m,
        )
        assert shaft_pct <= settings.max_shaft_penetration_fraction
        assert finger_pct <= settings.max_finger_penetration_fraction


def test_constant_profile_reproduces_constant_cylinder_penetration() -> None:
    """Constant profile (zero taper, zero flare) matches constant cylinder (#15185)."""
    r, tol = 0.014, 0.0005
    flat = TaperedGripProfile(r, r, 0.26, 0.010, 0.0)
    mesh = _tri(
        np.array(
            [
                [r - 0.002, 0.0, -0.04],
                [r - 0.0002, 0.0, 0.0],
                [r + 0.001, 0.0, 0.05],
                [0.0, r - 0.003, 0.08],
            ],
            dtype=np.float64,
        )
    )
    cyl = _PEN(mesh, grip_radius_m=r, tolerance_m=tol)
    zero_taper = _PEN(mesh, grip_radius_m=r, tolerance_m=tol, grip_taper=0.0)
    flat_cap = _PEN(
        mesh,
        grip_radius_m=r,
        tolerance_m=tol,
        grip_profile=flat,
        grip_below_butt_m=0.06,
    )
    assert cyl == pytest.approx(0.5, abs=1e-12)
    assert zero_taper == pytest.approx(cyl, abs=1e-12)
    assert flat_cap == pytest.approx(cyl, abs=1e-12)


def test_tapered_and_butt_cap_penetration_uses_shared_obstacle() -> None:
    """Penetration evaluates the tapered shaft and butt cap, not a flat cylinder (#15185)."""
    r, below, tol = 0.012, 0.06, 0.0005
    taper = (_PROFILE.tip_radius_m - _PROFILE.butt_radius_m) / _PROFILE.length_m
    cap_edge, offset = hand_frame_anchor(_PROFILE, r, below)
    cap_kw = {"grip_profile": _PROFILE, "grip_below_butt_m": below}

    z_s = 0.10
    r_s = r + taper * z_s
    on_taper = _tri(np.array([[r_s, 0.0, z_s], [0.0, r_s, z_s], [-r_s, 0.0, z_s]]))
    assert _PEN(on_taper, grip_radius_m=r, tolerance_m=tol) == 1.0
    assert _PEN(on_taper, grip_radius_m=r, tolerance_m=tol, grip_taper=taper) == 0.0
    assert _PEN(on_taper, grip_radius_m=r, tolerance_m=tol, **cap_kw) == 0.0  # type: ignore[arg-type]

    z_pc = 0.75 * _PROFILE.butt_cap_height_m
    z_hc = -z_pc - cap_edge
    r_cap = float(tapered_grip_radius(z_pc, _PROFILE)) + offset
    r_mid = 0.5 * ((r + taper * z_hc) + r_cap)
    assert r_cap - r_mid > tol
    in_cap = _tri(
        np.array([[r_mid, 0.0, z_hc], [0.0, r_mid, z_hc], [-r_mid, 0.0, z_hc]])
    )
    assert _PEN(in_cap, grip_radius_m=r, tolerance_m=tol, grip_taper=taper) == 0.0
    assert _PEN(in_cap, grip_radius_m=r, tolerance_m=tol, **cap_kw) == 1.0  # type: ignore[arg-type]


@pytest.mark.parametrize("role", ("lead", "trail"))
def test_skinned_human_comparison_metrics_report_zero_penetration(role: str) -> None:
    """Comparison harness measures skinned_human against its tapered grip (#15185)."""
    spec, settings = GripSpec.legacy(), HandVisualSettings()
    metrics = _metrics_for_backend("skinned_human", spec, role, settings)  # type: ignore[arg-type]
    assert (
        metrics["shaft_penetration_fraction"] <= settings.max_shaft_penetration_fraction
    )
    capped = dataclasses.replace(
        default_skinned_settings(), grip_profile=load_golf_grip().to_tapered_profile()
    )
    vis_cap = build_skinned_hand(
        spec,
        role,
        grip_radius_m=DEFAULT_VISUAL_GRIP_RADIUS_M,
        settings=capped,  # type: ignore[arg-type]
    )
    assert (
        result_grip_penetration_fraction(
            vis_cap, tolerance_m=settings.shaft_penetration_tolerance_m
        )
        <= settings.max_shaft_penetration_fraction
    )


def test_plain_taper_lead_hand_fails_butt_cap_penetration_check() -> None:
    """A lead hand posed without the butt cap penetrates the drawn butt cap (#15185)."""
    spec = GripSpec.legacy()
    plain = dataclasses.replace(default_skinned_settings(), grip_profile=None)
    vis = build_skinned_hand(
        spec, "lead", grip_radius_m=DEFAULT_VISUAL_GRIP_RADIUS_M, settings=plain
    )
    assert (
        _PEN(
            vis.mesh,
            grip_radius_m=vis.grip_radius_m,
            tolerance_m=HandVisualSettings().shaft_penetration_tolerance_m,
            grip_profile=load_golf_grip().to_tapered_profile(),
            grip_below_butt_m=spec.lead_below_butt_m,
        )
        > 0.0
    )


def test_result_penetration_recomputes_ignoring_forged_records() -> None:
    """Verifier recomputes from vertices and refuses forged cap metadata (#15185)."""
    r, below, tol = 0.012, 0.06, 0.0005
    cap_edge, offset = hand_frame_anchor(_PROFILE, r, below)
    z_cap = -0.75 * _PROFILE.butt_cap_height_m - cap_edge
    r_cap = (
        float(tapered_grip_radius(0.75 * _PROFILE.butt_cap_height_m, _PROFILE)) + offset
    )
    mesh = _tri(
        np.array(
            [
                [r_cap - 0.002, 0.0, z_cap],
                [r_cap + 0.005, 0.0, z_cap],
                [r_cap + 0.005, 0.0, 0.0],
            ]
        )
    )
    forged = HandVisualResult(
        "stub",
        "lead",
        mesh,
        (0.8, 0.6, 0.5),
        r,
        contact_gaps_m={"hand": 0.05},
        grip_profile=_PROFILE,
        grip_below_butt_m=below,
    )
    assert result_grip_penetration_fraction(forged, tolerance_m=tol) == pytest.approx(
        1.0 / 3.0, rel=1e-9
    )

    object.__setattr__(forged, "grip_below_butt_m", None)
    with pytest.raises(
        ValueError, match="grip_profile and grip_below_butt_m must be given together"
    ):
        result_grip_penetration_fraction(forged, tolerance_m=tol)

    bad_profile = object.__new__(TaperedGripProfile)
    for k, v in (
        ("butt_radius_m", float("nan")),
        ("tip_radius_m", 0.01),
        ("length_m", 0.26),
        ("butt_cap_height_m", 0.012),
        ("butt_cap_flare_m", 0.003),
    ):
        object.__setattr__(bad_profile, k, v)
    with pytest.raises(ValueError, match="finite"):
        _PEN(
            mesh,
            grip_radius_m=r,
            tolerance_m=tol,
            grip_profile=bad_profile,
            grip_below_butt_m=below,
        )


_DBC_CASES: list[tuple[dict[str, Any], type[Exception], str]] = (
    [({"grip_radius_m": v}, TypeError, "grip_radius_m") for v in (True, "0.014")]
    + [
        ({"grip_radius_m": v}, ValueError, "grip_radius_m")
        for v in (0.0, -0.01, float("nan"), float("inf"))
    ]
    + [({"tolerance_m": v}, TypeError, "tolerance_m") for v in (True, "0.0005")]
    + [
        ({"tolerance_m": v}, ValueError, "tolerance_m")
        for v in (-0.001, float("nan"), float("inf"))
    ]
    + [
        (
            {"tolerance_m": 0.014},
            ValueError,
            "grip_radius_m must exceed shaft_penetration_tolerance_m",
        ),
        ({"grip_taper": True}, TypeError, "grip_taper"),
        ({"grip_taper": "0.0"}, TypeError, "grip_taper"),
        ({"grip_taper": float("nan")}, ValueError, "grip_taper"),
        ({"grip_taper": float("inf")}, ValueError, "grip_taper"),
        (
            {"grip_profile": _PROFILE},
            ValueError,
            "grip_profile and grip_below_butt_m must be given together",
        ),
        (
            {"grip_below_butt_m": 0.06},
            ValueError,
            "grip_profile and grip_below_butt_m must be given together",
        ),
        ({"grip_profile": "bad", "grip_below_butt_m": 0.06}, TypeError, "profile"),
        (
            {"grip_profile": _PROFILE, "grip_below_butt_m": True},
            TypeError,
            "below_butt_m",
        ),
        (
            {"grip_profile": _PROFILE, "grip_below_butt_m": -0.01},
            ValueError,
            "below_butt_m",
        ),
    ]
)


@pytest.mark.parametrize(("kwargs", "exc", "pattern"), _DBC_CASES)
def test_grip_shaft_penetration_fraction_dbc_guards(
    kwargs: dict[str, object], exc: type[Exception], pattern: str
) -> None:
    """DbC: bool, NaN, inf, out-of-range, and wrong-type inputs fail closed."""
    with pytest.raises(exc, match=pattern):
        _PEN(_UNIT_MESH, **{"grip_radius_m": 0.014, "tolerance_m": 0.0005, **kwargs})  # type: ignore[arg-type]


def test_grip_shaft_penetration_fraction_rejects_bad_mesh_and_result() -> None:
    """DbC: non-Mesh, empty, bool, or non-finite vertices fail closed."""
    kw = {"grip_radius_m": 0.014, "tolerance_m": 0.0005}
    with pytest.raises(TypeError, match="mesh"):
        _PEN("bad", **kw)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty"):
        _PEN(Mesh(np.empty((0, 3)), np.empty((0, 3), dtype=np.int64)), **kw)
    with pytest.raises(TypeError, match="real numeric"):
        _PEN(
            Mesh(
                np.array([[True, False, True]], dtype=bool),
                np.array([[0, 0, 0]], dtype=np.int64),
            ),
            **kw,
        )
    with pytest.raises(ValueError, match="finite"):
        _PEN(
            _tri(np.array([[math.nan, 0.0, 0.0], [0.02, 0.0, 0.0], [0.0, 0.02, 0.0]])),
            **kw,
        )
    with pytest.raises(TypeError, match="HandVisualResult"):
        result_grip_penetration_fraction("bad", tolerance_m=0.0005)  # type: ignore[arg-type]
