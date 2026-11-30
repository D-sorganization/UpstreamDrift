"""Least-cancellation hand loads on the 3D MuJoCo golfer (#16057).

The two-hand loop has a null space; the exported render must show the member
that cancels the least opposing force, evaluated on the strict Pinocchio ZTCF
and ZVCF split. No approximation stands in when Pinocchio is missing.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from src.shared.python.force_overlay.contracts import WrenchKind
from src.shared.python.force_overlay.glyphs import ForceGlyphStyle
from src.shared.python.hand_load_nullspace.solver import solve
from src.tools.native_viewer_export.core import BackendUnavailable
from src.tools.native_viewer_export.hand_nullspace_feed import (
    NULLSPACE_LOADS,
    NULLSPACE_OBJECTIVES,
    cancellation_n,
    nullspace_arrows,
    nullspace_wrenches,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

STYLE = ForceGlyphStyle(force_scale_m_per_n=0.001, max_length_m=5.0, min_length_m=0.01)
LEFT = (-0.09, 0.0, 1.35)
RIGHT = (0.09, 0.0, 1.35)
FORCE = (12.0, -40.0, 65.0)
MOMENT = (0.4, -1.1, 0.25)


def _labels(wrenches) -> set[str]:
    return {w.label for w in wrenches}


def test_the_hands_carry_the_net_wrench_exactly() -> None:
    wrenches = nullspace_wrenches(
        LEFT, RIGHT, FORCE, MOMENT, reference_point_m=(0, 0, 0)
    )
    assert _labels(wrenches) == {
        "swing_plane:nullspace_lead",
        "swing_plane:nullspace_trail",
    }
    total = sum(np.asarray(w.force_n, float) for w in wrenches)
    assert total == pytest.approx(FORCE, abs=1e-9)
    assert all(w.kind is WrenchKind.GRIP for w in wrenches)
    assert all("pinocchio" in w.source for w in wrenches)


def test_the_chosen_member_cancels_no_more_opposing_force_than_alpha_zero() -> None:
    best = nullspace_wrenches(
        LEFT,
        RIGHT,
        FORCE,
        MOMENT,
        reference_point_m=(0, 0, 0),
        objective="min_cancellation",
    )
    plain = nullspace_wrenches(
        LEFT,
        RIGHT,
        FORCE,
        MOMENT,
        reference_point_m=(0, 0, 0),
        objective="min_squared_force",
    )
    assert cancellation_n(best) < cancellation_n(plain)


def test_the_couples_are_the_axial_half_split_of_the_free_moment() -> None:
    wrenches = nullspace_wrenches(
        LEFT, RIGHT, FORCE, MOMENT, reference_point_m=(0, 0, 0)
    )
    couple = sum(np.asarray(w.torque_nm, float) for w in wrenches)
    axis = np.asarray(RIGHT, float) - np.asarray(LEFT, float)
    axis /= np.linalg.norm(axis)
    assert np.cross(couple, axis) == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("load_kind", NULLSPACE_LOADS)
def test_every_ztcf_zvcf_load_kind_is_accepted(load_kind: str) -> None:
    wrenches = nullspace_wrenches(
        LEFT, RIGHT, FORCE, MOMENT, load_kind=load_kind, reference_point_m=(0, 0, 0)
    )
    assert len(wrenches) == 2


def test_an_unsolvable_allocation_fails_closed_instead_of_zero_filling() -> None:
    # A grip limit that the total load cannot meet: the solver reports
    # UNAVAILABLE, and the feed must refuse rather than draw a zero force.
    with pytest.raises(ValueError, match="grip force limit"):
        nullspace_wrenches(
            LEFT, RIGHT, (0.0, 0.0, 900.0), (0.0, 0.0, 0.0), max_force_n=5.0
        )


@pytest.mark.parametrize("objective", ["", "min_peak_force"])
def test_an_unknown_objective_is_refused(objective: str) -> None:
    assert "min_cancellation" in NULLSPACE_OBJECTIVES
    with pytest.raises(ValueError):
        nullspace_wrenches(LEFT, RIGHT, FORCE, MOMENT, objective=objective)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"load_kind": "club"}, "load_kind"),
        ({"objective": "min_peak_force"}, "objective"),
    ],
)
def test_the_feed_refuses_bad_selection_before_reading_the_rollout(
    kwargs: dict, match: str
) -> None:
    # The bundle below has no efforts, so any check that ran after _stream()
    # would raise "efforts" instead of the selection error: this pins the
    # preconditions of least_cancellation_arrows to fire first, whichever
    # module-level helper carries them.
    from src.tools.native_viewer_export.hand_nullspace_feed import (
        least_cancellation_arrows,
    )

    bundle = SimpleNamespace(efforts=np.zeros((3, 4)), spec_bytes=b"{}")
    with pytest.raises(ValueError, match=match):
        least_cancellation_arrows(SimpleNamespace(bundle=bundle), STYLE, **kwargs)


def test_the_arrows_carry_both_hands_for_the_legend() -> None:
    arrows = nullspace_arrows(
        LEFT, RIGHT, FORCE, MOMENT, STYLE, reference_point_m=(0, 0, 0)
    )
    labels = {g.label for g in arrows}
    assert labels == {"swing_plane:nullspace_lead", "swing_plane:nullspace_trail"}
    assert any(isinstance(g, type(arrows[0])) for g in arrows)


def test_a_kinematic_replay_never_draws_a_null_space_split() -> None:
    from src.tools.native_viewer_export.hand_nullspace_feed import (
        least_cancellation_arrows,
    )

    bundle = SimpleNamespace(efforts=np.zeros((3, 4)), spec_bytes=b"{}")
    with pytest.raises(ValueError, match="efforts"):
        least_cancellation_arrows(SimpleNamespace(bundle=bundle), STYLE)


def test_missing_pinocchio_raises_instead_of_substituting_a_proxy(monkeypatch) -> None:
    import builtins

    from src.tools.native_viewer_export import hand_nullspace_feed as feed

    real_import = builtins.__import__

    def without_pinocchio(name, *args, **kwargs):
        if name.startswith("src.engines.physics_engines.pinocchio"):
            raise ImportError("no pinocchio")
        return real_import(name, *args, **kwargs)

    bundle = SimpleNamespace(
        efforts=np.ones((3, 4)),
        spec_bytes=b'{"closure": {}}',
        coordinate_order=("a", "b"),
        dt_s=0.01,
        reference_q=np.zeros((3, 2)),
        reference_v=np.zeros((3, 2)),
    )
    swing = SimpleNamespace(bundle=bundle, q=np.zeros((3, 2)), v=np.zeros((3, 2)))
    monkeypatch.setattr(builtins, "__import__", without_pinocchio)
    with pytest.raises(BackendUnavailable, match="pinocchio"):
        feed.least_cancellation_arrows(swing, STYLE)
    monkeypatch.setattr(builtins, "__import__", real_import)
    assert NULLSPACE_LOADS == ("total", "ztcf", "zvcf")


def test_the_solver_reproduces_the_same_cancellation_metric() -> None:
    from src.shared.python.hand_load_nullspace.solver import HandLoadProblem

    solution = solve(
        HandLoadProblem(
            p_l=LEFT,
            p_r=RIGHT,
            force_n=FORCE,
            moment_nm=MOMENT,
            reference_point_m=(0, 0, 0),
            objective="min_cancellation",
        )
    )
    wrenches = nullspace_wrenches(
        LEFT, RIGHT, FORCE, MOMENT, reference_point_m=(0, 0, 0)
    )
    assert cancellation_n(wrenches) == pytest.approx(
        solution.opposing_force_cancellation, abs=1e-12
    )
