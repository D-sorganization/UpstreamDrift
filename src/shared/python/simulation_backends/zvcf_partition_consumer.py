"""Publish and accept ADR-0062 D4 ``zvcf/2`` control splits (#16152 P4).

A producer with the ``direct_operator`` capability builds a control split --
the actuator partition (:func:`~.zvcf_v2.zvcf_control_partition`, e.g. a
golfer's proximal and distal sets) or the metric-labeled task / null-space split
(:func:`~.zvcf_v2.zvcf_task_nullspace_split`). :func:`publish_zvcf_split` turns
it into a plain-JSON payload tagged ``zvcf/2`` that carries the ``zvcf/2`` it
splits. :func:`accept_published_zvcf_split` is the consumer side of the
contract: it refuses a payload that is not tagged ``zvcf/2``, is malformed, or
whose parts do not add up to the ``zvcf/2`` it carries -- a dropped,
double-counted or tampered part, or parts that sum to another counterfactual.

The acceptance tolerance is a setting (``zvcf_partition_consumer_settings.json``).
Every check is an explicit ``raise``, so the contract holds under ``python -O``.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from .zvcf_v2 import (
    CONTROL_METRIC_LABELS,
    ZVCF_V2_ID,
    CounterfactualId,
    ZvcfContractError,
    ZvcfControlPartition,
    ZvcfShapeMismatchError,
    ZvcfTaskNullSpaceSplit,
    check_identity_residual,
    read_counterfactual_id,
    real_array,
)

__all__ = [
    "PARTITION_KIND",
    "SETTINGS_PATH",
    "TASK_SPLIT_KIND",
    "AcceptedZvcfSplit",
    "ZvcfConsumerSettings",
    "accept_published_zvcf_split",
    "load_zvcf_consumer_settings",
    "publish_zvcf_split",
]

SETTINGS_PATH = Path(__file__).with_name("zvcf_partition_consumer_settings.json")
PARTITION_KIND = "actuator_partition"
TASK_SPLIT_KIND = "task_null_space"
_KINDS = (PARTITION_KIND, TASK_SPLIT_KIND)
_TASK_PARTS = frozenset({"task", "null_space"})
_SETTING_KEYS = ("sum_rtol", "sum_atol")
_SUM_IDENTITY = "published parts do not sum to zvcf/2:"


def _positive_finite(name: str, value: object) -> float:
    """Return ``value`` as a finite float > 0; refuse bool and non-numbers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} does not fit in a float: {value!r}") from exc
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return number


@dataclass(frozen=True)
class ZvcfConsumerSettings:
    """Acceptance tolerance of the ``sum(parts) == zvcf/2`` identity.

    Postcondition: both fields are finite floats > 0. A payload is accepted when
    ``max|sum(parts) - zvcf/2| <= sum_atol + sum_rtol * max|zvcf/2|``.
    """

    sum_rtol: float
    sum_atol: float

    def __post_init__(self) -> None:
        """Coerce both tolerances to plain finite positive floats."""
        for name in _SETTING_KEYS:
            object.__setattr__(self, name, _positive_finite(name, getattr(self, name)))


def load_zvcf_consumer_settings(
    path: str | os.PathLike[str] = SETTINGS_PATH,
) -> ZvcfConsumerSettings:
    """Load the consumer settings from ``path``.

    Raises:
        TypeError: If ``path`` is not a ``str`` or path object, or a setting has
            the wrong type.
        ValueError: If the file is missing, unreadable, not a JSON object with
            ``sum_rtol`` and ``sum_atol``, or a setting is not finite and > 0.
    """
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError(f"path must be a str or os.PathLike, got {type(path).__name__}")
    file = Path(path)
    try:
        raw = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read zvcf consumer settings {file}: {exc}") from exc
    if not isinstance(raw, dict) or any(key not in raw for key in _SETTING_KEYS):
        raise ValueError(
            f"zvcf consumer settings {file} must be an object with {_SETTING_KEYS}"
        )
    return ZvcfConsumerSettings(sum_rtol=raw["sum_rtol"], sum_atol=raw["sum_atol"])


_DEFAULT_SETTINGS = load_zvcf_consumer_settings()


@dataclass(frozen=True)
class AcceptedZvcfSplit:
    """A published ``zvcf/2`` split that passed the consumer contract.

    Invariant: ``parts`` is a read-only mapping of read-only ``(n,)`` arrays
    whose :attr:`total` reproduces the read-only ``zvcf`` within the settings
    tolerance; ``metric`` is a D4 label for a task split and ``None`` otherwise.
    """

    kind: str
    metric: str | None
    zvcf: np.ndarray
    parts: Mapping[str, np.ndarray]
    zvcf_id = ZVCF_V2_ID

    @property
    def total(self) -> np.ndarray:
        """Sum of the parts; equals ``zvcf`` by the acceptance contract."""
        return np.sum(list(self.parts.values()), axis=0)


def _frozen_vector(value: object, name: str, size: int | None) -> np.ndarray:
    """Copy ``value`` into a finite read-only 1-D float array of ``size``."""
    arr = np.array(real_array(value, name), dtype=np.float64)
    if arr.ndim != 1 or not arr.size or size not in (None, arr.shape[0]):
        want = "(n,)" if size is None else f"({size},)"
        raise ZvcfShapeMismatchError(f"{name} must have shape {want}, got {arr.shape}")
    arr.flags.writeable = False
    return arr


def _checked_tag(payload: Mapping[str, Any]) -> None:
    """Refuse a payload whose ``zvcf_id`` does not read as ``zvcf/2``."""
    if "zvcf_id" not in payload:
        raise ZvcfContractError("published split needs a zvcf_id")
    tag = payload["zvcf_id"]
    if tag is not None and not isinstance(tag, str):
        raise ZvcfContractError(f"zvcf_id must be the string 'zvcf/2', got {tag!r}")
    try:
        identifier = read_counterfactual_id(tag)
    except ValueError as exc:
        raise ZvcfContractError(f"zvcf_id must be 'zvcf/2', got {tag!r}") from exc
    if identifier is not CounterfactualId.ZVCF_V2:
        raise ZvcfContractError(
            f"published split must be tagged zvcf/2, got {tag!r} "
            f"(read as {identifier.value})"
        )


def _checked_kind_and_metric(payload: Mapping[str, Any]) -> tuple[str, str | None]:
    """Return ``(kind, metric)``; a task split needs a D4 label, a partition none."""
    kind = payload.get("kind")
    if not isinstance(kind, str) or kind not in _KINDS:
        raise ZvcfContractError(f"kind must be one of {_KINDS}, got {kind!r}")
    metric = payload.get("metric")
    if kind == PARTITION_KIND:
        if metric is not None:
            raise ZvcfContractError("an actuator partition carries no metric label")
        return kind, None
    if not isinstance(metric, str) or metric not in CONTROL_METRIC_LABELS:
        raise ZvcfContractError(
            f"a task split metric must be one of {CONTROL_METRIC_LABELS}, "
            f"got {metric!r}"
        )
    return kind, metric


def _checked_parts(raw_parts: object, kind: str, size: int) -> Mapping[str, np.ndarray]:
    """Return the parts as read-only vectors under non-blank names."""
    if not isinstance(raw_parts, Mapping) or not raw_parts:
        raise ZvcfContractError("parts must be a non-empty mapping of named vectors")
    parts: dict[str, np.ndarray] = {}
    for name, value in raw_parts.items():
        if not isinstance(name, str) or not name.strip():
            raise ZvcfContractError(f"part names must be non-blank str, got {name!r}")
        parts[name] = _frozen_vector(value, f"part {name!r}", size)
    if kind == TASK_SPLIT_KIND and set(parts) != _TASK_PARTS:
        raise ZvcfContractError(
            f"a task split has exactly the parts {sorted(_TASK_PARTS)}, "
            f"got {sorted(parts)}"
        )
    return MappingProxyType(parts)


def accept_published_zvcf_split(
    payload: Mapping[str, Any], *, settings: ZvcfConsumerSettings | None = None
) -> AcceptedZvcfSplit:
    """Accept a published ``zvcf/2`` split only if its parts sum to ``zvcf/2``.

    Preconditions: ``payload`` is a mapping (``TypeError``) with ``zvcf_id``
    reading as ``zvcf/2`` -- an untagged split reads as ``zvcf/1`` and is refused;
    ``kind`` is ``actuator_partition`` (no ``metric``) or ``task_null_space``
    (``metric`` a D4 label, parts exactly ``task`` and ``null_space``); ``zvcf``
    and every part are finite real ``(n,)`` vectors of one length
    (``ZvcfContractError`` and its subclasses). ``settings`` is a
    :class:`ZvcfConsumerSettings` (``TypeError``).

    Postcondition: ``max|sum(parts) - zvcf| <= sum_atol + sum_rtol * max|zvcf|``,
    else ``ZvcfContractError``. The payload is never mutated.
    """
    cfg = _DEFAULT_SETTINGS if settings is None else settings
    if not isinstance(cfg, ZvcfConsumerSettings):
        raise TypeError(
            f"settings must be ZvcfConsumerSettings, got {type(cfg).__name__}"
        )
    if not isinstance(payload, Mapping):
        raise TypeError(f"payload must be a mapping, got {type(payload).__name__}")
    _checked_tag(payload)
    kind, metric = _checked_kind_and_metric(payload)
    if "zvcf" not in payload:
        raise ZvcfContractError("published split needs the zvcf/2 it splits")
    zvcf = _frozen_vector(payload["zvcf"], "zvcf", None)
    parts = _checked_parts(payload.get("parts"), kind, int(zvcf.shape[0]))
    accepted = AcceptedZvcfSplit(kind, metric, zvcf, parts)
    scale = float(np.max(np.abs(zvcf)))
    check_identity_residual(
        accepted.total - zvcf, _SUM_IDENTITY, cfg.sum_atol + cfg.sum_rtol * scale
    )
    return accepted


def publish_zvcf_split(
    split: ZvcfControlPartition | ZvcfTaskNullSpaceSplit,
    zvcf: Any,
    *,
    settings: ZvcfConsumerSettings | None = None,
) -> dict[str, Any]:
    """Return the plain-JSON payload of ``split`` and the ``zvcf/2`` it splits.

    Preconditions: ``split`` is a D4 split (``TypeError``) and ``zvcf`` is the
    ``zvcf/2`` vector of the same fixed state. Postcondition: the payload passes
    :func:`accept_published_zvcf_split` under ``settings``, so a producer can
    never publish a split that a consumer would refuse (``ZvcfContractError``).
    """
    if isinstance(split, ZvcfControlPartition):
        kind, metric = PARTITION_KIND, None
        parts = dict(split.parts)
    elif isinstance(split, ZvcfTaskNullSpaceSplit):
        kind, metric = TASK_SPLIT_KIND, split.metric
        parts = {"task": split.task, "null_space": split.null_space}
    else:
        raise TypeError(
            "split must be ZvcfControlPartition or ZvcfTaskNullSpaceSplit, "
            f"got {type(split).__name__}"
        )
    payload: dict[str, Any] = {
        "zvcf_id": ZVCF_V2_ID,
        "kind": kind,
        "metric": metric,
        "zvcf": _frozen_vector(zvcf, "zvcf", None).tolist(),
        "parts": {name: np.asarray(part).tolist() for name, part in parts.items()},
    }
    accept_published_zvcf_split(payload, settings=settings)
    return payload
