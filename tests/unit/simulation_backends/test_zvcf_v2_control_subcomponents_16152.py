"""ADR-0062 D4 control sub-components: actuator partition and task split (#16152).

The two splits lock the epic's normative claims: a declared partition of the
actuator indices reproduces ``zvcf/2`` exactly, so no control acceleration is
dropped or counted twice; the task/null-space split depends on its declared
metric and must carry the label, while the null-space part leaves the task
coordinates unaccelerated; control sub-components hold no passive term, so they
vanish at ``tau = 0`` and never move with ``v``; and only a ``direct_operator``
adapter may publish them (D5). Tolerances stay at machine precision and are
never widened to pass.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.simulation_backends.zvcf_v2 import (
    AdapterCapability,
    AffinePlantState,
    UnsupportedCounterfactualError,
    ZvcfControlPartition,
    ZvcfTaskNullSpaceSplit,
    affine_counterfactuals,
    zvcf_control_partition,
    zvcf_task_nullspace_split,
)

pytestmark = pytest.mark.unit

_CLOSE = {"rtol": 1e-12, "atol": 1e-14}

_MASS = np.array([[1.8, 0.22, 0.0], [0.22, 0.6, -0.04], [0.0, -0.04, 0.95]])
_CLOSURE = np.array([[1.0, -0.6, 0.25]])
_TASK = np.array([[1.0, 2.0, 0.0]])
_TAU = np.array([2.5, -1.75, 0.9])
_GROUPS = {"proximal": (0, 2), "distal": (1,)}
_DIRECT = AdapterCapability.DIRECT_OPERATOR


def _plant(v_scale: float = 1.0) -> AffinePlantState:
    """Constrained 3-DOF plant with every passive term and a rank-1 closure."""
    return AffinePlantState(
        mass=_MASS,
        actuation=np.eye(3),
        gravity=np.array([1.1, -0.4, 0.7]),
        coriolis=np.array([0.05, -0.02, 0.08]) * v_scale,
        elastic=np.array([-0.3, 0.9, 0.0]),
        damping=np.array([0.2, 0.0, -0.15]) * v_scale,
        preload=np.array([0.0, 0.0, 0.42]),
        constraint_jacobian=_CLOSURE,
        constraint_curvature=np.array([0.35]) * v_scale,
    )


def _partition(plant: AffinePlantState, tau: np.ndarray) -> dict[str, np.ndarray]:
    split = zvcf_control_partition(plant, tau, _GROUPS, capability=_DIRECT)
    return dict(split.parts)


def _task_split(
    plant: AffinePlantState, tau: np.ndarray, metric: str, task: np.ndarray = _TASK
) -> ZvcfTaskNullSpaceSplit:
    return zvcf_task_nullspace_split(
        plant, tau, task, metric=metric, capability=_DIRECT
    )


# --- D4: declared actuator partition -----------------------------------------


def test_partition_reproduces_zvcf_from_the_per_actuator_columns() -> None:
    plant = _plant()
    result = affine_counterfactuals(plant, _TAU)
    assert np.linalg.norm(result.zvcf - np.linalg.solve(_MASS, _TAU)) > 0.05
    parts = _partition(plant, _TAU)
    assert set(parts) == {"proximal", "distal"}
    np.testing.assert_allclose(
        parts["proximal"], result.per_actuator[:, [0, 2]].sum(axis=1), **_CLOSE
    )
    np.testing.assert_allclose(
        parts["distal"], result.per_actuator[:, [1]].sum(axis=1), **_CLOSE
    )
    np.testing.assert_allclose(sum(parts.values()), result.zvcf, **_CLOSE)


def test_partition_carries_no_passive_term_and_never_moves_with_velocity() -> None:
    zero = _partition(_plant(), np.zeros(3))
    assert all(not np.any(part) for part in zero.values())
    np.testing.assert_allclose(
        _partition(_plant(1.0), _TAU)["proximal"],
        _partition(_plant(3.0), _TAU)["proximal"],
        **_CLOSE,
    )


def test_partition_is_read_only_and_records_the_zvcf_v2_identifier() -> None:
    split = zvcf_control_partition(_plant(), _TAU, _GROUPS, capability=_DIRECT)
    assert split.zvcf_id == "zvcf/2"
    with pytest.raises(ValueError):
        split.parts["proximal"][0] = 0.0
    with pytest.raises(TypeError):
        split.parts["extra"] = np.zeros(3)  # type: ignore[index]


@pytest.mark.parametrize(
    ("groups", "message"),
    [
        ({}, "cover"),
        ({"": (0, 1, 2)}, "non-blank"),
        ({"proximal": (0, 1), "distal": (1, 2)}, "overlap"),
        ({"proximal": (0, 1)}, "cover"),
        ({"proximal": (0, 1, 2), "distal": (3,)}, "outside"),
        ({"proximal": (0, True, 2), "distal": (1,)}, "integer"),
        ({"proximal": (0, 2), "distal": 1}, "sequence"),
    ],
)
def test_partition_declarations_that_are_not_a_strict_cover_are_invalid(
    groups: dict, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        zvcf_control_partition(_plant(), _TAU, groups, capability=_DIRECT)


# --- D4: metric-labeled task vs null-space split -----------------------------


def test_task_nullspace_split_is_exact_and_metric_dependent() -> None:
    plant = _plant()
    zvcf = affine_counterfactuals(plant, _TAU).zvcf
    splits = {m: _task_split(plant, _TAU, m) for m in ("M", "I")}
    for metric, split in splits.items():
        assert split.metric == metric
        assert split.zvcf_id == "zvcf/2"
        np.testing.assert_allclose(split.task + split.null_space, zvcf, **_CLOSE)
        np.testing.assert_allclose(
            _TASK @ split.null_space, np.zeros(1), rtol=1e-11, atol=1e-12
        )
        np.testing.assert_allclose(
            split.projector @ split.projector, split.projector, rtol=1e-11, atol=1e-12
        )
    assert np.linalg.norm(splits["M"].task - splits["I"].task) > 1e-3


def test_task_nullspace_split_matches_the_closed_form_projector() -> None:
    plant = _plant()
    minv = np.linalg.inv(_MASS)
    expected = minv @ _TASK.T @ np.linalg.pinv(_TASK @ minv @ _TASK.T) @ _TASK
    np.testing.assert_allclose(
        _task_split(plant, _TAU, "M").projector, expected, rtol=1e-11, atol=1e-13
    )
    kinematic = _TASK.T @ np.linalg.pinv(_TASK @ _TASK.T) @ _TASK
    np.testing.assert_allclose(
        _task_split(plant, _TAU, "I").projector, kinematic, rtol=1e-11, atol=1e-13
    )


def test_partition_value_object_holds_its_own_invariants() -> None:
    with pytest.raises(ValueError, match="share one length"):
        ZvcfControlPartition({"proximal": np.zeros(3), "distal": np.zeros(2)})
    with pytest.raises(ValueError, match="at least one part"):
        ZvcfControlPartition({})
    with pytest.raises(ValueError, match="metric"):
        ZvcfTaskNullSpaceSplit(np.zeros(3), np.zeros(3), "", np.eye(3))
    with pytest.raises(ValueError, match="null_space"):
        ZvcfTaskNullSpaceSplit(np.zeros(3), np.zeros(2), "M", np.eye(3))


def test_rank_deficient_task_jacobian_keeps_an_exact_split() -> None:
    plant = _plant()
    stacked = np.vstack([_TASK, _TASK])
    single = _task_split(plant, _TAU, "M")
    redundant = _task_split(plant, _TAU, "M", stacked)
    np.testing.assert_allclose(redundant.task, single.task, **_CLOSE)
    np.testing.assert_allclose(redundant.null_space, single.null_space, **_CLOSE)
    np.testing.assert_allclose(
        redundant.task + redundant.null_space, affine_counterfactuals(plant, _TAU).zvcf
    )


@pytest.mark.parametrize("metric", ["", "G", "mass", None])
def test_an_unlabeled_or_unknown_task_metric_is_invalid(metric: object) -> None:
    with pytest.raises(ValueError, match="metric"):
        zvcf_task_nullspace_split(
            _plant(), _TAU, _TASK, metric=metric, capability=_DIRECT
        )


def test_task_split_rejects_a_jacobian_outside_the_tangent_space() -> None:
    with pytest.raises(ValueError, match="task_jacobian"):
        _task_split(_plant(), _TAU, "M", np.array([[1.0, 2.0]]))


# --- D5: only direct_operator adapters may publish sub-components ------------


@pytest.mark.parametrize(
    ("capability", "reason"),
    [
        (AdapterCapability.SAME_BRANCH, "sub-components"),
        (AdapterCapability.UNSUPPORTED, "adapter declares"),
    ],
)
def test_sub_component_publication_is_gated_on_the_declared_capability(
    capability: AdapterCapability, reason: str
) -> None:
    with pytest.raises(UnsupportedCounterfactualError, match=reason):
        zvcf_control_partition(_plant(), _TAU, _GROUPS, capability=capability)
    with pytest.raises(UnsupportedCounterfactualError, match=reason):
        zvcf_task_nullspace_split(
            _plant(), _TAU, _TASK, metric="M", capability=capability
        )
