"""Headless shaft flex control contract (#15684 F1/F4 groundwork)."""

from __future__ import annotations

import dataclasses
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.motion_matching.club_shaft_chain import (
    DEFAULT_FLEX,
    DEFAULT_LINKS,
    checked_shaft_options,
)
from src.shared.python.motion_matching.shaft_flex_control_contract import (
    STIFFNESS_SCALE_BOUNDS,
    ShaftFlexControlController,
    ShaftFlexControlError,
    ShaftFlexControlState,
    ShaftModelSwitchError,
    flex_ratings_from_config,
    project_state_across_shaft_model,
    validate_trajectory_switch_compat,
)

pytestmark = pytest.mark.unit

BODY_NQ = 44
REPO_ROOT = Path(__file__).resolve().parents[3]


def test_default_state_is_stiff_chain() -> None:
    state = ShaftFlexControlState.default(body_nq=BODY_NQ)
    assert state.shaft_model == "chain"
    assert state.flex == DEFAULT_FLEX == "Stiff"
    assert state.stiffness_scale == 1.0
    assert state.n_links == DEFAULT_LINKS
    assert state.n_shaft_dof == 2 * DEFAULT_LINKS
    assert state.nq == BODY_NQ + 2 * DEFAULT_LINKS
    assert state.config_revision == 0
    assert state.is_ballpark_rigid_fallback is False


def test_flex_ratings_come_from_config_most_flexible_first() -> None:
    ratings = flex_ratings_from_config()
    assert ratings == ("Ladies", "Senior", "Regular", "Stiff", "X-Stiff")
    assert DEFAULT_FLEX in ratings


@pytest.mark.parametrize(
    "bad_scale",
    [True, False, np.bool_(True), np.nan, np.inf, -np.inf, 0.499, 2.001, -1.0, "1"],
)
def test_stiffness_scale_bounds_reject_and_roll_back(bad_scale: object) -> None:
    ctrl = ShaftFlexControlController(body_nq=BODY_NQ)
    before = ctrl.state
    with pytest.raises(ShaftFlexControlError):
        ctrl.set_stiffness_scale(bad_scale)  # type: ignore[arg-type]
    assert ctrl.state == before


@pytest.mark.parametrize("bad_flex", ["S", "stiff", "", None, 3])
def test_unknown_flex_rejected_and_rolled_back(bad_flex: object) -> None:
    ctrl = ShaftFlexControlController(body_nq=BODY_NQ)
    before = ctrl.state
    with pytest.raises(ShaftFlexControlError):
        ctrl.set_flex(bad_flex)  # type: ignore[arg-type]
    assert ctrl.state == before


@pytest.mark.parametrize("bad_nq", [0, -3, True, 4.0, None])
def test_body_nq_precondition(bad_nq: object) -> None:
    with pytest.raises(ShaftFlexControlError):
        ShaftFlexControlController(body_nq=bad_nq)  # type: ignore[arg-type]


def test_in_place_updates_keep_nq_and_bump_revision() -> None:
    ctrl = ShaftFlexControlController(body_nq=BODY_NQ)
    low, high = STIFFNESS_SCALE_BOUNDS
    ctrl.set_stiffness_scale(low)
    ctrl.set_flex("X-Stiff")
    ctrl.set_stiffness_scale(high)
    assert ctrl.state.nq == BODY_NQ + 2 * DEFAULT_LINKS
    assert ctrl.state.flex == "X-Stiff"
    assert ctrl.state.stiffness_scale == high
    assert type(ctrl.state.stiffness_scale) is float
    assert ctrl.state.config_revision == 3


def test_shaft_options_feed_the_chain_builder_contract() -> None:
    ctrl = ShaftFlexControlController(body_nq=BODY_NQ)
    ctrl.set_flex("Regular")
    ctrl.set_stiffness_scale(1.25)
    options = ctrl.state.shaft_options()
    assert options == {"flex": "Regular", "stiffness_scale": 1.25, "n_links": 4}
    assert checked_shaft_options("chain", options) == options

    n = ctrl.state.nq
    ctrl.switch_shaft_model("rigid", qpos=np.zeros(n), qvel=np.zeros(n))
    assert ctrl.state.shaft_options() == {}
    assert checked_shaft_options("rigid", ctrl.state.shaft_options()) == {}


def test_switch_chain_to_rigid_and_back_preserves_body_dofs() -> None:
    ctrl = ShaftFlexControlController(body_nq=BODY_NQ)
    nq = ctrl.state.nq
    q = np.linspace(-0.25, 0.25, nq)
    v = np.linspace(-1.0, 1.0, nq)

    to_rigid = ctrl.switch_shaft_model("rigid", qpos=q, qvel=v)
    assert ctrl.state.shaft_model == "rigid"
    assert ctrl.state.is_ballpark_rigid_fallback is True
    assert ctrl.state.nq == BODY_NQ and ctrl.state.n_shaft_dof == 0
    assert to_rigid.qpos.shape == (BODY_NQ,)
    np.testing.assert_array_equal(to_rigid.qpos, q[:BODY_NQ])
    np.testing.assert_array_equal(to_rigid.qvel, v[:BODY_NQ])
    assert to_rigid.invalidated_prior_trajectory is True
    assert to_rigid.previous_state.shaft_model == "chain"
    assert ctrl.state.config_revision == 1

    to_chain = ctrl.switch_shaft_model("chain", qpos=to_rigid.qpos, qvel=to_rigid.qvel)
    assert ctrl.state.nq == nq
    np.testing.assert_array_equal(to_chain.qpos[:BODY_NQ], q[:BODY_NQ])
    np.testing.assert_array_equal(to_chain.qpos[BODY_NQ:], 0.0)
    np.testing.assert_array_equal(to_chain.qvel[BODY_NQ:], 0.0)
    assert ctrl.state.flex == DEFAULT_FLEX  # flex survives the fallback
    assert ctrl.state.config_revision == 2


def test_switch_result_arrays_are_copies() -> None:
    ctrl = ShaftFlexControlController(body_nq=BODY_NQ)
    q = np.zeros(ctrl.state.nq)
    result = ctrl.switch_shaft_model("rigid", qpos=q, qvel=q)
    result_q = result.qpos
    q[0] = 9.0
    assert result_q[0] == 0.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.state = ctrl.state  # type: ignore[misc]


@pytest.mark.parametrize(
    ("target", "q_len", "fill"),
    [
        ("chain", 52, 0.0),  # same model: not a switch
        ("beam", 52, 0.0),
        ("rigid", 51, 0.0),
        ("rigid", 52, np.nan),
    ],
)
def test_bad_switch_rolls_back(target: str, q_len: int, fill: float) -> None:
    ctrl = ShaftFlexControlController(body_nq=BODY_NQ)
    before = ctrl.state
    q = np.full(q_len, fill)
    with pytest.raises(ShaftFlexControlError):
        ctrl.switch_shaft_model(target, qpos=q, qvel=np.zeros(q_len))
    assert ctrl.state == before


def test_bool_state_vector_rejected() -> None:
    ctrl = ShaftFlexControlController(body_nq=BODY_NQ)
    q = np.zeros(ctrl.state.nq, dtype=bool)
    with pytest.raises(ShaftFlexControlError):
        ctrl.switch_shaft_model("rigid", qpos=q, qvel=q)


def test_trajectory_pairing_rejects_nq_mismatch() -> None:
    state = ShaftFlexControlState.default(body_nq=BODY_NQ)
    validate_trajectory_switch_compat(state, trajectory_nq=state.nq)
    with pytest.raises(ShaftModelSwitchError):
        validate_trajectory_switch_compat(state, trajectory_nq=BODY_NQ)
    assert issubclass(ShaftModelSwitchError, ValueError)


def test_controller_import_stays_headless() -> None:
    code = (
        "import sys\n"
        "from src.shared.python.motion_matching.shaft_flex_control_contract "
        "import ShaftFlexControlController\n"
        "c = ShaftFlexControlController(body_nq=44)\n"
        "c.set_flex('Regular')\n"
        "bad = [m for m in ('PyQt6', 'mujoco') if m in sys.modules]\n"
        "sys.exit(1 if bad else 0)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=50,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_config_ratings_match_shaft_flex_data() -> None:
    """The headless read agrees with ``SHAFT_FLEX_DATA`` (one source)."""
    pytest.importorskip("PyQt6")
    from src.shared.python.motion_matching.club_shaft_chain import flex_ratings

    assert flex_ratings_from_config() == flex_ratings()


def _state(
    model: str = "chain", body_nq: int = BODY_NQ, n_links: int = 4
) -> ShaftFlexControlState:
    return ShaftFlexControlState(model, DEFAULT_FLEX, 1.0, body_nq, n_links, 0)


@pytest.mark.parametrize(("source_nq", "target_nq"), [(50, 44), (44, 50)])
def test_projection_requires_equal_body_nq(source_nq: int, target_nq: int) -> None:
    """A body-size mismatch must not overwrite shaft DOFs or zero-fill the body."""
    source, target = _state("rigid", source_nq), _state("chain", target_nq)
    with pytest.raises(ShaftModelSwitchError, match="body_nq"):
        project_state_across_shaft_model(np.ones(source.nq), source, target)


@pytest.mark.parametrize(
    ("values", "error"),
    [
        (np.ones(BODY_NQ), ShaftModelSwitchError),  # rigid length, chain source
        (np.ones(BODY_NQ + 8 + 1), ShaftModelSwitchError),  # oversized
        (np.ones(3), ShaftModelSwitchError),  # shorter than body_nq
        (np.full(BODY_NQ + 8, np.nan), ShaftFlexControlError),
        (np.full(BODY_NQ + 8, np.inf), ShaftFlexControlError),
        (np.ones(BODY_NQ + 8, dtype=bool), ShaftFlexControlError),
    ],
)
def test_projection_validates_values_with_checked_vector(
    values: np.ndarray, error: type[Exception]
) -> None:
    source, target = _state("chain"), _state("rigid")
    with pytest.raises(error):
        project_state_across_shaft_model(values, source, target)


def test_projection_keeps_body_prefix_for_matching_states() -> None:
    source, target = _state("chain"), _state("rigid")
    values = np.arange(source.nq, dtype=np.float64)
    np.testing.assert_array_equal(
        project_state_across_shaft_model(values, source, target), values[:BODY_NQ]
    )


@pytest.mark.parametrize("which", ["qpos", "qvel"])
@pytest.mark.parametrize(
    "bad",
    [
        ["1.0"] * (BODY_NQ + 2 * DEFAULT_LINKS),
        ["bad"] * (BODY_NQ + 2 * DEFAULT_LINKS),
        [1 + 2j] * (BODY_NQ + 2 * DEFAULT_LINKS),
    ],
)
def test_state_vectors_must_be_real_numeric(which: str, bad: list[object]) -> None:
    controller = ShaftFlexControlController(BODY_NQ)
    before = controller.state
    vectors = {"qpos": np.zeros(before.nq), "qvel": np.zeros(before.nq), which: bad}
    with pytest.raises(ShaftFlexControlError, match=which):
        controller.switch_shaft_model("rigid", **vectors)
    assert controller.state == before


@pytest.mark.parametrize("bad_revision", [True, False, -1, 1.0, "0"])
def test_config_revision_rejects_bool_and_non_int(bad_revision: object) -> None:
    with pytest.raises(ShaftFlexControlError, match="config_revision"):
        ShaftFlexControlState("chain", DEFAULT_FLEX, 1.0, BODY_NQ, 4, bad_revision)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_links", [0, -1, True, 2.0])
def test_state_n_links_precondition(bad_links: object) -> None:
    with pytest.raises(ShaftFlexControlError, match="n_links"):
        ShaftFlexControlState("chain", DEFAULT_FLEX, 1.0, BODY_NQ, bad_links, 0)  # type: ignore[arg-type]
