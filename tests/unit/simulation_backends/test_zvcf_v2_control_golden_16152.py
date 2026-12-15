"""P4 control-sub-component golden for ADR-0062 (#16152).

``tests/fixtures/zvcf_v2/goldens/control_subcomponents_v1.json`` is the
cross-repository contract for the two additive D4 control splits: a declared
actuator partition and the metric-labeled task / null-space split. Its expected
values come from the independent tangent-space derivation in
``zvcf_v2_golden``; the self-consistency checks below read the stored documents
only, so a downstream repository can reuse them without importing this one.

Tolerances stay at machine precision and are never widened (ADR-0062).
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

from src.shared.python.simulation_backends.zvcf_v2 import (
    AdapterCapability,
    AffinePlantState,
    zvcf_control_partition,
    zvcf_task_nullspace_split,
)
from tests.unit.simulation_backends import zvcf_v2_golden as golden

pytestmark = [pytest.mark.unit, pytest.mark.scientific]

RTOL = 1e-11
ATOL = 1e-12
_DIRECT = AdapterCapability.DIRECT_OPERATOR

CONTROL_FIXTURE: dict[str, Any] = json.loads(
    golden.CONTROL_GOLDEN_PATH.read_text(encoding="utf-8")
)
AFFINE_FIXTURE: dict[str, Any] = json.loads(
    golden.GOLDEN_PATH.read_text(encoding="utf-8")
)
CASES = {case["name"]: case for case in CONTROL_FIXTURE["cases"]}
AFFINE_CASES = {case["name"]: case for case in AFFINE_FIXTURE["cases"]}


def _close(actual: Any, expected: Any) -> None:
    np.testing.assert_allclose(
        np.asarray(actual, dtype=float),
        np.asarray(expected, dtype=float),
        rtol=RTOL,
        atol=ATOL,
    )


def test_control_fixture_header_is_a_pinned_contract() -> None:
    assert CONTROL_FIXTURE["schema"] == "upstreamdrift.zvcf_v2.control_golden/1"
    assert CONTROL_FIXTURE["adr"] == "ADR-0062"
    assert "#16152" in CONTROL_FIXTURE["issue"]
    assert set(CONTROL_FIXTURE["identifiers"].values()) == {"zvcf/2"}
    assert CONTROL_FIXTURE["metrics"] == ["M", "I"]
    assert CONTROL_FIXTURE["source_golden"] == golden.GOLDEN_PATH.name
    assert set(CASES) == set(AFFINE_CASES) == set(golden.CASE_BUILDERS)


def test_control_fixture_matches_regeneration() -> None:
    regenerated = golden.build_control_payload()
    assert regenerated["identifiers"] == CONTROL_FIXTURE["identifiers"]
    assert regenerated["metrics"] == CONTROL_FIXTURE["metrics"]
    for case in regenerated["cases"]:
        stored = CASES[case["name"]]
        assert stored["inputs"]["groups"] == case["inputs"]["groups"]
        for key in ("plant", "task_jacobian"):
            original = case["inputs"][key]
            if key == "plant":
                assert set(stored["inputs"][key]) == set(original)
                for term, value in original.items():
                    _close(stored["inputs"][key][term], value)
            else:
                _close(stored["inputs"][key], original)
        _close(stored["inputs"]["tau"], case["inputs"]["tau"])
        for key, value in case["expected"].items():
            if isinstance(value, dict):
                for part, expected in value.items():
                    if isinstance(expected, dict):
                        for sub, array in expected.items():
                            _close(stored["expected"][key][part][sub], array)
                    else:
                        _close(stored["expected"][key][part], expected)
            else:
                _close(stored["expected"][key], value)


@pytest.mark.parametrize("name", sorted(CASES))
def test_control_fixture_is_self_consistent(name: str) -> None:
    case = CASES[name]
    expected = case["expected"]
    zvcf = np.asarray(AFFINE_CASES[name]["expected"]["zvcf"])
    partition = {
        part: np.asarray(value) for part, value in expected["partition"].items()
    }
    assert set(partition) == set(case["inputs"]["groups"])
    _close(np.sum(list(partition.values()), axis=0), zvcf)
    _close(np.sum(expected["per_actuator"], axis=1), zvcf)
    task_jacobian = np.asarray(case["inputs"]["task_jacobian"])
    for split in expected["task_split"].values():
        task = np.asarray(split["task"])
        null_space = np.asarray(split["null_space"])
        projector = np.asarray(split["projector"])
        _close(task + null_space, zvcf)
        _close(projector @ projector, projector)
        _close(task_jacobian @ null_space, np.zeros(task_jacobian.shape[0]))
        _close(projector @ zvcf, task)


@pytest.mark.parametrize("name", sorted(CASES))
def test_production_control_splits_reproduce_golden(name: str) -> None:
    case = CASES[name]
    plant = AffinePlantState(**case["inputs"]["plant"])
    tau = np.asarray(case["inputs"]["tau"])
    partition = zvcf_control_partition(
        plant, tau, case["inputs"]["groups"], capability=_DIRECT
    )
    assert partition.zvcf_id == "zvcf/2"
    for part, expected in case["expected"]["partition"].items():
        _close(partition.parts[part], expected)
    task_jacobian = np.asarray(case["inputs"]["task_jacobian"])
    for metric, split in case["expected"]["task_split"].items():
        result = zvcf_task_nullspace_split(
            plant, tau, task_jacobian, metric=metric, capability=_DIRECT
        )
        assert result.metric == metric
        assert result.zvcf_id == "zvcf/2"
        _close(result.task, split["task"])
        _close(result.null_space, split["null_space"])
        _close(result.projector, split["projector"])


@pytest.mark.parametrize("name", sorted(CASES))
def test_the_metric_label_changes_the_split_unless_the_task_is_full_rank(
    name: str,
) -> None:
    case = CASES[name]
    task = np.asarray(case["inputs"]["task_jacobian"])
    n = np.asarray(AFFINE_CASES[name]["expected"]["zvcf"]).shape[0]
    splits = case["expected"]["task_split"]
    if task.shape[0] == n:
        _close(splits["M"]["task"], splits["I"]["task"])
    else:
        assert not np.allclose(
            splits["M"]["task"], splits["I"]["task"], rtol=0, atol=1e-6
        )
