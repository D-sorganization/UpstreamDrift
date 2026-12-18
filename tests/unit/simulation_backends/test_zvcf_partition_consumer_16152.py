"""P4 consumer-side contract for published ADR-0062 D4 control splits (#16152).

A consumer that reads a published ``zvcf/2`` split -- the actuator partition
(proximal/distal) or the metric-labeled task / null-space split -- must refuse a
payload whose parts do not add up to the ``zvcf/2`` it carries, that is not
tagged ``zvcf/2``, or that is malformed. Every check raises explicitly, so the
contract also holds under ``python -O``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from src.shared.python.simulation_backends.zvcf_partition_consumer import (
    PARTITION_KIND,
    TASK_SPLIT_KIND,
    AcceptedZvcfSplit,
    ZvcfConsumerSettings,
    accept_published_zvcf_split,
    load_zvcf_consumer_settings,
    publish_zvcf_split,
)
from src.shared.python.simulation_backends.zvcf_v2 import (
    AdapterCapability,
    AffinePlantState,
    ZvcfContractError,
    affine_counterfactuals,
    zvcf_control_partition,
    zvcf_task_nullspace_split,
)

pytestmark = pytest.mark.unit

DIRECT = AdapterCapability.DIRECT_OPERATOR
SETTINGS = load_zvcf_consumer_settings()

# A three-link plant with coupled inertia and a constrained distal link, so the
# projector H is not diagonal and every part mixes coordinates.
PLANT = AffinePlantState(
    mass=[[3.0, 0.4, 0.1], [0.4, 2.0, 0.3], [0.1, 0.3, 1.0]],
    actuation=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    gravity=[0.2, -0.1, 0.05],
    constraint_jacobian=[[0.0, 1.0, -1.0]],
)
TAU = np.array([4.0, -2.5, 1.5])
GROUPS = {"proximal": [0], "distal": [1, 2]}
TASK_JACOBIAN = [[1.0, 1.0, 0.0]]


def _zvcf() -> np.ndarray:
    return np.asarray(affine_counterfactuals(PLANT, TAU).zvcf)


def _partition_payload() -> dict[str, Any]:
    split = zvcf_control_partition(PLANT, TAU, GROUPS, capability=DIRECT)
    return publish_zvcf_split(split, _zvcf())


def _task_payload(metric: str = "M") -> dict[str, Any]:
    split = zvcf_task_nullspace_split(
        PLANT, TAU, TASK_JACOBIAN, metric=metric, capability=DIRECT
    )
    return publish_zvcf_split(split, _zvcf())


def _with(payload: dict[str, Any], **changes: Any) -> dict[str, Any]:
    out = json.loads(json.dumps(payload))
    out.update(changes)
    return out


# --- a faithful producer is accepted --------------------------------------------


def test_a_published_actuator_partition_is_accepted() -> None:
    accepted = accept_published_zvcf_split(_partition_payload())
    assert isinstance(accepted, AcceptedZvcfSplit)
    assert accepted.kind == PARTITION_KIND
    assert accepted.metric is None
    assert set(accepted.parts) == set(GROUPS)
    np.testing.assert_allclose(accepted.total, _zvcf(), rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("metric", ["M", "I"])
def test_a_published_task_split_is_accepted_with_its_label(metric: str) -> None:
    accepted = accept_published_zvcf_split(_task_payload(metric))
    assert accepted.kind == TASK_SPLIT_KIND
    assert accepted.metric == metric
    assert set(accepted.parts) == {"task", "null_space"}
    np.testing.assert_allclose(accepted.total, _zvcf(), rtol=1e-12, atol=1e-14)


def test_the_payload_survives_a_json_round_trip() -> None:
    for payload in (_partition_payload(), _task_payload()):
        stored = json.loads(json.dumps(payload))
        assert accept_published_zvcf_split(stored).kind == payload["kind"]


def test_the_payload_is_tagged_and_plain_json() -> None:
    payload = _partition_payload()
    assert payload["zvcf_id"] == "zvcf/2"
    assert json.loads(json.dumps(payload)) == payload


def test_accepted_arrays_are_read_only_copies() -> None:
    payload = _partition_payload()
    before = json.dumps(payload)
    accepted = accept_published_zvcf_split(payload)
    assert json.dumps(payload) == before
    assert not accepted.zvcf.flags.writeable
    assert all(not part.flags.writeable for part in accepted.parts.values())


def test_a_residual_inside_the_settings_tolerance_is_accepted() -> None:
    payload = _partition_payload()
    nudge = SETTINGS.sum_atol / 4.0
    payload["parts"]["distal"][0] += nudge
    accept_published_zvcf_split(payload)


# --- the P4 contract: parts that do not sum to zvcf/2 are refused ---------------


def test_a_tampered_part_is_refused() -> None:
    payload = _partition_payload()
    payload["parts"]["distal"][1] += 1e-6
    with pytest.raises(ZvcfContractError, match="do not sum to zvcf/2"):
        accept_published_zvcf_split(payload)


def test_a_dropped_part_is_refused() -> None:
    payload = _partition_payload()
    del payload["parts"]["distal"]
    with pytest.raises(ZvcfContractError, match="do not sum to zvcf/2"):
        accept_published_zvcf_split(payload)


def test_a_double_counted_part_is_refused() -> None:
    payload = _partition_payload()
    payload["parts"]["distal_again"] = list(payload["parts"]["distal"])
    with pytest.raises(ZvcfContractError, match="do not sum to zvcf/2"):
        accept_published_zvcf_split(payload)


def test_a_task_split_whose_parts_disagree_with_zvcf_is_refused() -> None:
    payload = _task_payload()
    payload["zvcf"] = [2.0 * x for x in payload["zvcf"]]
    with pytest.raises(ZvcfContractError, match="do not sum to zvcf/2"):
        accept_published_zvcf_split(payload)


def test_a_partition_summing_to_another_counterfactual_is_refused() -> None:
    ztcf = np.asarray(affine_counterfactuals(PLANT, TAU).ztcf)
    payload = _with(_partition_payload(), zvcf=ztcf.tolist())
    with pytest.raises(ZvcfContractError, match="do not sum to zvcf/2"):
        accept_published_zvcf_split(payload)


# --- identifiers ---------------------------------------------------------------


@pytest.mark.parametrize("tag", [None, "zvcf/1", "zvbl/1", "zvcp/1", "ztcf/1"])
def test_a_split_not_tagged_zvcf_v2_is_refused(tag: str | None) -> None:
    with pytest.raises(ZvcfContractError, match="zvcf/2"):
        accept_published_zvcf_split(_with(_partition_payload(), zvcf_id=tag))


@pytest.mark.parametrize("tag", ["zvcf/3", "", 2])
def test_an_unknown_identifier_is_refused(tag: object) -> None:
    with pytest.raises((ZvcfContractError, TypeError)):
        accept_published_zvcf_split(_with(_partition_payload(), zvcf_id=tag))


def test_a_missing_identifier_is_refused() -> None:
    payload = _partition_payload()
    del payload["zvcf_id"]
    with pytest.raises(ZvcfContractError, match="zvcf_id"):
        accept_published_zvcf_split(payload)


# --- shape of the payload ------------------------------------------------------


@pytest.mark.parametrize("kind", [None, "", "proximal_distal", 3])
def test_an_unknown_kind_is_refused(kind: object) -> None:
    with pytest.raises((ZvcfContractError, TypeError), match="kind"):
        accept_published_zvcf_split(_with(_partition_payload(), kind=kind))


@pytest.mark.parametrize("metric", [None, "", "G", "m", 1])
def test_a_task_split_needs_a_d4_metric_label(metric: object) -> None:
    with pytest.raises((ZvcfContractError, TypeError), match="metric"):
        accept_published_zvcf_split(_with(_task_payload(), metric=metric))


def test_an_actuator_partition_carries_no_metric() -> None:
    with pytest.raises(ZvcfContractError, match="metric"):
        accept_published_zvcf_split(_with(_partition_payload(), metric="M"))


def test_a_task_split_has_exactly_task_and_null_space() -> None:
    payload = _task_payload()
    payload["parts"]["extra"] = [0.0, 0.0, 0.0]
    with pytest.raises(ZvcfContractError, match="task"):
        accept_published_zvcf_split(payload)


@pytest.mark.parametrize("payload", [None, [], "zvcf/2", 3.0])
def test_a_non_mapping_payload_is_refused(payload: object) -> None:
    with pytest.raises(TypeError, match="payload"):
        accept_published_zvcf_split(cast(Any, payload))


@pytest.mark.parametrize("parts", [None, [], {}, "distal"])
def test_parts_must_be_a_non_empty_mapping(parts: object) -> None:
    with pytest.raises((ZvcfContractError, TypeError), match="parts"):
        accept_published_zvcf_split(_with(_partition_payload(), parts=parts))


@pytest.mark.parametrize("name", ["", "   "])
def test_part_names_must_be_non_blank(name: str) -> None:
    payload = _partition_payload()
    payload["parts"][name] = payload["parts"].pop("distal")
    with pytest.raises(ZvcfContractError, match="name"):
        accept_published_zvcf_split(payload)


@pytest.mark.parametrize(
    "bad",
    [
        [math.nan, 0.0, 0.0],
        [math.inf, 0.0, 0.0],
        [True, 0.0, 0.0],
        ["1.0", 0.0, 0.0],
        [0.0, 0.0],
        [[0.0, 0.0, 0.0]],
        None,
    ],
)
def test_non_finite_or_misshapen_arrays_are_refused(bad: object) -> None:
    for payload in (
        _with(_partition_payload(), zvcf=bad),
        _with(
            _partition_payload(),
            parts={"proximal": bad, "distal": [0.0, 0.0, 0.0]},
        ),
    ):
        with pytest.raises(ZvcfContractError):
            accept_published_zvcf_split(payload)


# --- producer side --------------------------------------------------------------


@pytest.mark.parametrize("split", [None, {"parts": {}}, "split"])
def test_publish_refuses_a_non_split(split: object) -> None:
    with pytest.raises(TypeError, match="split"):
        publish_zvcf_split(cast(Any, split), _zvcf())


def test_publish_refuses_a_split_that_does_not_sum_to_zvcf() -> None:
    split = zvcf_control_partition(PLANT, TAU, GROUPS, capability=DIRECT)
    with pytest.raises(ZvcfContractError, match="do not sum to zvcf/2"):
        publish_zvcf_split(split, 2.0 * _zvcf())


# --- settings ------------------------------------------------------------------


@pytest.mark.parametrize(
    "overrides",
    [
        {"sum_rtol": True},
        {"sum_rtol": math.nan},
        {"sum_rtol": math.inf},
        {"sum_rtol": 0.0},
        {"sum_atol": -1.0},
        {"sum_atol": "1e-14"},
        {"sum_atol": 10**400},
    ],
)
def test_unusable_settings_are_refused(overrides: dict[str, Any]) -> None:
    fields = {"sum_rtol": SETTINGS.sum_rtol, "sum_atol": SETTINGS.sum_atol}
    fields.update(overrides)
    with pytest.raises((TypeError, ValueError), match="sum_"):
        ZvcfConsumerSettings(**fields)


def test_settings_load_from_a_str_path(tmp_path: Path) -> None:
    path = tmp_path / "s.json"
    path.write_text(json.dumps({"sum_rtol": 1e-10, "sum_atol": 1e-12}))
    loaded = load_zvcf_consumer_settings(str(path))
    assert loaded == ZvcfConsumerSettings(sum_rtol=1e-10, sum_atol=1e-12)


@pytest.mark.parametrize("path", [5, None, b"s.json"])
def test_settings_path_must_be_a_path(path: object) -> None:
    with pytest.raises(TypeError, match="path"):
        load_zvcf_consumer_settings(cast(Any, path))


@pytest.mark.parametrize("content", ["{", "[]", json.dumps({"sum_rtol": 1e-12})])
def test_malformed_settings_files_are_named(tmp_path: Path, content: str) -> None:
    path = tmp_path / "s.json"
    path.write_text(content)
    with pytest.raises(ValueError, match="s.json"):
        load_zvcf_consumer_settings(path)


def test_missing_or_directory_settings_paths_are_named(tmp_path: Path) -> None:
    for path in (tmp_path / "absent.json", tmp_path):
        with pytest.raises(ValueError, match="zvcf consumer settings"):
            load_zvcf_consumer_settings(path)


def test_looser_settings_admit_a_residual_the_defaults_refuse() -> None:
    payload = _partition_payload()
    payload["parts"]["distal"][1] += 1e-6
    loose = ZvcfConsumerSettings(sum_rtol=SETTINGS.sum_rtol, sum_atol=1e-5)
    accept_published_zvcf_split(payload, settings=loose)
    with pytest.raises(TypeError, match="settings"):
        accept_published_zvcf_split(payload, settings=cast(Any, {"sum_atol": 1.0}))
