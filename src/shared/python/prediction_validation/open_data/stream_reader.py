"""Read one MultiSenseGolf per-swing body-kinematics stream, failing closed.

The published HDF5 layout (keys, units, joint order, quaternion order, file
granularity) is not documented in this repository, so nothing here assumes one.
The caller supplies every key, unit and order in a :class:`StreamKeyMapping`
that records where that knowledge came from, and :func:`audit_stream_layout`
lists a real file's contents so that a true mapping can be written. A read
never guesses, reorders, rescales or defaults a value.

One file holds one swing as far as this reader is concerned: every mapped
dataset is read whole. Timestamps and event times are seconds on the stream
clock.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from src.shared.python.motion_datasets.canonical import CanonicalSwingError
from src.shared.python.motion_datasets.multisense_adapter import (
    adapt_multisense_to_canonical,
)
from src.shared.python.motion_datasets.multisense_contract import (
    LENGTH_UNIT_TO_METRES,
    PNS_JOINT_COUNT,
    QUAT_ORDER_TO_WXYZ,
    MultiSenseContractError,
    MultiSenseEventsV1,
    MultiSenseSequenceV1,
)
from src.shared.python.prediction_validation.errors import ContractError
from src.shared.python.prediction_validation.open_data.outcomes import swing_unit_id

if TYPE_CHECKING:
    import h5py

__all__ = [
    "EventSource",
    "LayoutComparison",
    "LayoutEntry",
    "StreamKeyMapping",
    "StreamLayoutAudit",
    "audit_stream_layout",
    "compare_layout",
    "read_swing_stream",
    "stream_content_digest",
    "stream_unit_id",
]

_DATASET: Final = "dataset"
_ATTRIBUTE: Final = "attribute"
_ANNOTATION: Final = "annotation_table"
_EVENT_FIELDS: Final = ("swing_start", "impact", "swing_end")
_NUMERIC_KINDS: Final = frozenset("iuf")
# Replaces the participant/swing identity before hashing, so that the same
# motion filed under two names still collides in the duplicate-content check.
_CONTENT_DATASET_ID: Final = "multisense_golf:content"


def _require_text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"{name} must be a non-empty string, got {value!r}")
    return value


def _normalise(path: str) -> str:
    """Return the absolute form of an HDF5 object path."""
    return "/" + path.strip("/")


@dataclass(frozen=True)
class EventSource:
    """Where one swing event time (seconds) comes from.

    Build with :meth:`dataset`, :meth:`attribute` or
    :meth:`from_annotation_table`.
    """

    kind: str
    path: str = ""
    name: str = ""

    def __post_init__(self) -> None:
        """Refuse a source that does not say exactly where to look."""
        if self.kind == _ANNOTATION:
            if self.path or self.name:
                raise ContractError("an annotation-table source takes no HDF5 path")
            return
        if self.kind not in (_DATASET, _ATTRIBUTE):
            raise ContractError(f"unknown event source kind {self.kind!r}")
        _require_text("event source path", self.path)
        if self.kind == _ATTRIBUTE:
            _require_text("event source attribute name", self.name)
        elif self.name:
            raise ContractError("a dataset event source takes no attribute name")

    @classmethod
    def dataset(cls, path: str) -> EventSource:
        """A scalar dataset at ``path``."""
        return cls(_DATASET, path)

    @classmethod
    def attribute(cls, path: str, name: str) -> EventSource:
        """A scalar attribute ``name`` on the group or dataset at ``path``."""
        return cls(_ATTRIBUTE, path, name)

    @classmethod
    def from_annotation_table(cls) -> EventSource:
        """The caller passes the time in, taken from the annotation table."""
        return cls(_ANNOTATION)


@dataclass(frozen=True)
class StreamKeyMapping:
    """Caller-declared layout of a per-swing HDF5 file.

    ``provenance_note`` says where the mapping came from, for example
    "confirmed against file X on date Y" or "ASSUMED, unverified".
    """

    timestamps_path: str
    joint_positions_path: str
    root_quat_path: str
    length_unit: str
    quat_order: str
    native_frame: str
    swing_start: EventSource
    impact: EventSource
    swing_end: EventSource
    provenance_note: str

    def __post_init__(self) -> None:
        """Validate paths, declared unit and order, sources and provenance."""
        for name in ("timestamps_path", "joint_positions_path", "root_quat_path"):
            _require_text(name, getattr(self, name))
        _require_text("native_frame", self.native_frame)
        _require_text("provenance_note", self.provenance_note)
        if self.length_unit not in LENGTH_UNIT_TO_METRES:
            raise ContractError(
                f"length_unit must be one of {sorted(LENGTH_UNIT_TO_METRES)}, "
                f"got {self.length_unit!r}"
            )
        if self.quat_order not in QUAT_ORDER_TO_WXYZ:
            raise ContractError(
                f"quat_order must be one of {sorted(QUAT_ORDER_TO_WXYZ)}, "
                f"got {self.quat_order!r}"
            )
        for name in _EVENT_FIELDS:
            if not isinstance(getattr(self, name), EventSource):
                raise ContractError(f"{name} must be an EventSource")


@dataclass(frozen=True)
class LayoutEntry:
    """One object found in a file; nothing about its meaning is inferred."""

    path: str
    kind: str
    shape: tuple[int, ...] | None
    dtype: str | None
    attribute_names: tuple[str, ...]


@dataclass(frozen=True)
class StreamLayoutAudit:
    """Every group, dataset and link of a file, sorted by path."""

    path: str
    entries: tuple[LayoutEntry, ...]


@dataclass(frozen=True)
class LayoutComparison:
    """Which mapped keys an audited file has; attributes read ``path@name``."""

    present: tuple[str, ...]
    missing: tuple[str, ...]


@contextmanager
def _open_read_only(path: str | Path) -> Iterator[h5py.File]:
    """Open an HDF5 file read-only; h5py is imported only when a file is read."""
    import h5py

    try:
        handle = h5py.File(Path(path), "r")
    except OSError as exc:
        raise ContractError(f"cannot open {path} as HDF5: {exc}") from exc
    with handle:
        yield handle


def _dataset(handle: h5py.File, key: str) -> h5py.Dataset:
    import h5py

    node = handle.get(key)
    if node is None:
        raise ContractError(f"missing dataset {key!r}")
    if not isinstance(node, h5py.Dataset):
        raise ContractError(f"{key!r} is not a dataset")
    return node


def _numeric(key: str, value: object) -> np.ndarray:
    """Return ``value`` as a finite real array, naming the key on refusal."""
    array = np.asarray(value)
    if array.dtype.kind not in _NUMERIC_KINDS:
        raise ContractError(f"{key!r} must be numeric, got dtype {array.dtype}")
    if not np.all(np.isfinite(array)):
        raise ContractError(f"{key!r} contains NaN or infinity")
    return array


def _read_array(
    handle: h5py.File, key: str, trailing: tuple[int, ...], frames: int | None
) -> np.ndarray:
    """Read a ``(frames, *trailing)`` dataset exactly as stored."""
    array = _numeric(key, _dataset(handle, key)[()])
    count = array.shape[0] if frames is None and array.ndim else frames
    if array.ndim != 1 + len(trailing) or array.shape != (count, *trailing):
        wanted = ("N" if frames is None else frames, *trailing)
        raise ContractError(f"{key!r} must have shape {wanted}, got {array.shape}")
    return array


def _read_event(handle: h5py.File, source: EventSource) -> float:
    if source.kind == _DATASET:
        key = source.path
        raw = _dataset(handle, key)[()]
    else:
        key = f"{source.path}@{source.name}"
        node = handle.get(source.path)
        if node is None or source.name not in node.attrs:
            raise ContractError(f"missing attribute {key!r}")
        raw = node.attrs[source.name]
    array = _numeric(key, raw)
    if array.size != 1 or array.ndim > 1:
        raise ContractError(f"{key!r} must be a scalar, got shape {array.shape}")
    return float(array.reshape(()))


def _resolve_events(
    handle: h5py.File,
    mapping: StreamKeyMapping,
    supplied: MultiSenseEventsV1 | None,
) -> MultiSenseEventsV1:
    """Take each event from its declared source; never substitute one."""
    sources = {name: getattr(mapping, name) for name in _EVENT_FIELDS}
    from_table = [n for n, s in sources.items() if s.kind == _ANNOTATION]
    if from_table and supplied is None:
        raise ContractError(
            f"events {from_table} come from the annotation table: pass events="
        )
    if not from_table and supplied is not None:
        raise ContractError(
            "events= was passed but the mapping reads every event from the file"
        )
    times = {
        f"{name}_s": getattr(supplied, f"{name}_s")
        if source.kind == _ANNOTATION
        else _read_event(handle, source)
        for name, source in sources.items()
    }
    return MultiSenseEventsV1(**times)


def read_swing_stream(
    path: str | Path,
    mapping: StreamKeyMapping,
    *,
    participant_id: str,
    swing_id: str,
    skill_group: str,
    events: MultiSenseEventsV1 | None = None,
) -> MultiSenseSequenceV1:
    """Read exactly the mapped datasets into a validated sequence.

    Args:
        path: HDF5 file holding one swing.
        mapping: Declared keys, unit, orders and event sources.
        participant_id: ``P01`` to ``P24``.
        swing_id: ASCII slug naming the swing.
        skill_group: Beginner, Intermediate or Professional.
        events: Annotation-table times in seconds on the stream clock; required
            exactly when the mapping takes an event from the table.

    Returns:
        The sequence, after all of the existing contract's validation.

    Raises:
        ContractError: On any missing key, wrong shape or type, non-finite
            value, missing event, or violation of the sequence contract.
    """
    with _open_read_only(path) as handle:
        times = _read_array(handle, mapping.timestamps_path, (), None)
        frames = times.shape[0]
        positions = _read_array(
            handle, mapping.joint_positions_path, (PNS_JOINT_COUNT, 3), frames
        )
        quats = _read_array(handle, mapping.root_quat_path, (4,), frames)
        try:
            return MultiSenseSequenceV1(
                participant_id=participant_id,
                swing_id=swing_id,
                skill_group=skill_group,
                native_frame=mapping.native_frame,
                native_length_unit=mapping.length_unit,
                quat_order=mapping.quat_order,
                timestamps_s=times,
                joint_positions=positions,
                root_quat=quats,
                events=_resolve_events(handle, mapping, events),
            )
        except MultiSenseContractError as exc:
            raise ContractError(f"{path}: {exc}") from exc


def _entry(path: str, node: Any) -> LayoutEntry:
    import h5py

    names = tuple(sorted(node.attrs))
    if isinstance(node, h5py.Dataset):
        shape = None if node.shape is None else tuple(node.shape)
        return LayoutEntry(path, _DATASET, shape, str(node.dtype), names)
    kind = "group" if isinstance(node, h5py.Group) else "datatype"
    return LayoutEntry(path, kind, None, None, names)


def _walk(group: h5py.Group, prefix: str, seen: set[Any]) -> Iterator[LayoutEntry]:
    """Yield the children of ``group`` without following soft or external links."""
    import h5py

    for name in group:
        path = f"{prefix}/{name}"
        link = group.get(name, getlink=True)
        if isinstance(link, (h5py.SoftLink, h5py.ExternalLink)):
            kind = "soft_link" if isinstance(link, h5py.SoftLink) else "external_link"
            yield LayoutEntry(path, kind, None, None, ())
            continue
        node = group[name]
        yield _entry(path, node)
        # A hard link back to an ancestor would otherwise recurse for ever.
        if isinstance(node, h5py.Group) and node.id not in seen:
            seen.add(node.id)
            yield from _walk(node, path, seen)


def audit_stream_layout(path: str | Path) -> StreamLayoutAudit:
    """List every object, shape, dtype and attribute name without interpretation."""
    with _open_read_only(path) as handle:
        root = _entry("/", handle["/"])
        children = _walk(handle, "", {handle["/"].id})
        entries = sorted((root, *children), key=lambda entry: entry.path)
    return StreamLayoutAudit(str(path), tuple(entries))


def compare_layout(
    audit: StreamLayoutAudit, mapping: StreamKeyMapping
) -> LayoutComparison:
    """Report which mapped keys exist; annotation-table events have no key.

    A dataset reached only through a soft or external link is reported missing,
    because the audit does not follow links.
    """
    by_path = {entry.path: entry for entry in audit.entries}
    sources = [
        EventSource.dataset(mapping.timestamps_path),
        EventSource.dataset(mapping.joint_positions_path),
        EventSource.dataset(mapping.root_quat_path),
        *(getattr(mapping, name) for name in _EVENT_FIELDS),
    ]
    present: list[str] = []
    missing: list[str] = []
    for source in sources:
        if source.kind == _ANNOTATION:
            continue
        entry = by_path.get(_normalise(source.path))
        if source.kind == _DATASET:
            key, found = source.path, entry is not None and entry.kind == _DATASET
        else:
            key = f"{source.path}@{source.name}"
            found = entry is not None and source.name in entry.attribute_names
        (present if found else missing).append(key)
    return LayoutComparison(tuple(present), tuple(missing))


def stream_content_digest(sequence: MultiSenseSequenceV1) -> str:
    """Canonical-trajectory SHA-256 of the motion, independent of its identity.

    Covers joint positions, timestamps, events and the declared frame and unit.
    The canonical trajectory carries no root quaternion, so neither does this.

    Raises:
        ContractError: If the sequence cannot be adapted to canonical form.
    """
    try:
        trajectory = adapt_multisense_to_canonical(sequence)
        anonymous = replace(
            trajectory,
            provenance=replace(trajectory.provenance, dataset_id=_CONTENT_DATASET_ID),
        )
        return anonymous.canonical_sha256()
    except (MultiSenseContractError, CanonicalSwingError) as exc:
        raise ContractError(f"cannot digest swing content: {exc}") from exc


def stream_unit_id(sequence: MultiSenseSequenceV1, swing_number: int) -> str:
    """Join key of this stream in the outcome tables.

    The swing number is passed in because ``swing_id`` has no documented format
    to parse it from.
    """
    return swing_unit_id(sequence.participant_id, swing_number)
