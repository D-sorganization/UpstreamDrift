"""Detect sustained changes in signed grip projections on a physical clock."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any
import numpy as np


class RoleTransitionError(ValueError):
    def __init__(self, message: str, *, code: str):
        super().__init__(message)
        self.code = code


def _require(ok: Any, code: str) -> None:
    if not ok:
        raise RoleTransitionError(code, code=code)


def _array(values: Any) -> np.ndarray:
    try:
        if isinstance(values, np.ndarray) and values.dtype.kind != "O":
            _require(values.dtype.kind in "iuf", "INVALID_NUMERIC_TYPE")
            result = np.array(values, dtype=np.float64, copy=True)
        else:
            raw = np.asarray(values, dtype=object)
            for x in raw.flat:
                _require(
                    isinstance(x, (int, float, np.integer, np.floating))
                    and not isinstance(x, (bool, np.bool_)),
                    "INVALID_NUMERIC_TYPE",
                )
            result = raw.astype(np.float64)
    except OverflowError as exc:
        raise RoleTransitionError("Overflow", code="NON_FINITE_VALUE") from exc
    _require(np.isfinite(result).all(), "NON_FINITE_VALUE")
    result.setflags(write=False)
    return result


@dataclass(frozen=True, slots=True)
class ClubGripFrame:
    e_shaft: np.ndarray
    e_plane_normal: np.ndarray
    e_release: np.ndarray

    def __post_init__(self) -> None:
        code = "INVALID_SO3_FRAME"
        for key in self.__slots__:
            axis = _array(getattr(self, key))
            _require(axis.shape == (3,), code)
            object.__setattr__(self, key, axis)
        r = np.column_stack((self.e_shaft, self.e_plane_normal, self.e_release))
        _require(np.linalg.norm(r.T @ r - np.eye(3)) <= 1e-9, code)
        _require(abs(np.linalg.det(r) - 1) <= 1e-9, code)
        _require(np.linalg.norm(np.cross(r[:, 0], r[:, 1]) - r[:, 2]) <= 1e-9, code)


class TransitionKind(StrEnum):
    DOMINANCE_CROSSOVER = "dominance_crossover"
    RELEASE_POWER_REVERSAL = "release_power_reversal"
    AXIAL_FORCE_REVERSAL = "axial_force_reversal"
    TRANSVERSE_FORCE_REVERSAL = "transverse_force_reversal"


@dataclass(frozen=True, slots=True)
class TransitionConfig:
    dwell_ms: float = 15.0
    dominance_hysteresis: float = 0.10
    moment_noise_floor_nm: float = 0.50
    power_hysteresis_w: float = 5.0
    force_hysteresis_n: float = 5.0

    def __post_init__(self) -> None:
        try:
            values = _array([getattr(self, k) for k in TransitionConfig.__slots__])
        except (ValueError, TypeError) as exc:
            raise RoleTransitionError("INVALID_CONFIG", code="INVALID_CONFIG") from exc
        _require((values > 0).all() and self.dominance_hysteresis < 1, "INVALID_CONFIG")


@dataclass(frozen=True, slots=True)
class RoleTransitionEvent:
    kind: TransitionKind
    frame_index: int
    timestamp_s: float
    confirmed_frame_index: int
    confirmed_timestamp_s: float
    dwell_elapsed_ms: float
    from_role: str
    to_role: str
    signal_value: float
    axis: str
    m_ztcf_rel_nm: float
    m_zvcf_rel_nm: float
    dominance_index: float


def _detect_bipolar_transitions(
    timestamps_s: np.ndarray,
    signal: np.ndarray,
    noise_mask: np.ndarray,
    hysteresis: float,
    dwell_ms: float,
) -> Iterator[tuple[int, int, int]]:
    confirmed = pending = start = 0
    for i, x in enumerate(signal):
        state = 0 if noise_mask[i] or abs(x) < hysteresis else (1 if x > 0 else -1)
        if state != pending:
            pending, start = state, i
        if not state or state == confirmed:
            continue
        if timestamps_s[i] - timestamps_s[start] >= dwell_ms / 1000 - 1e-12:
            if confirmed:
                yield start, i, state
            confirmed = state


MAX_DEPTH = 16


def _validate_metadata(metadata: Mapping[str, Any] | None) -> None:
    _require(metadata is None or isinstance(metadata, Mapping), "INVALID_METADATA")
    stack: list[tuple[Any, frozenset[int]]] = [(metadata, frozenset())]
    while stack:
        obj, parents = stack.pop()
        if isinstance(obj, (float, np.floating)):
            _require(np.isfinite(obj), "INVALID_METADATA")
        if isinstance(obj, Mapping):
            _require(all(isinstance(k, str) for k in obj), "INVALID_METADATA")
        if isinstance(obj, (Mapping, list, tuple)):
            _require(
                len(parents) < MAX_DEPTH and id(obj) not in parents,
                "CYCLIC_OR_DEEP_METADATA",
            )
            children = obj.values() if isinstance(obj, Mapping) else obj
            stack.extend((v, parents | {id(obj)}) for v in children)


def _validate_clock_and_frames(
    timestamps_s: np.ndarray, frame: ClubGripFrame | Sequence[ClubGripFrame]
) -> tuple[np.ndarray, Sequence[ClubGripFrame]]:
    """Return the finite, strictly increasing clock and one grip frame per sample."""
    t = _array(timestamps_s)
    _require(t.ndim == 1, "SHAPE_MISMATCH")
    _require(t.size > 0, "EMPTY_SERIES")
    dt = np.diff(t)
    _require(
        t.size >= 2 and (dt > 0).all() and np.isfinite(dt).all(),
        "NON_MONOTONIC_TIMESTAMPS",
    )
    frames = [frame] * len(t) if isinstance(frame, ClubGripFrame) else frame
    _require(
        isinstance(frames, Sequence)
        and not isinstance(frames, (str, bytes, bytearray))
        and len(frames) == len(t)
        and all(isinstance(f, ClubGripFrame) for f in frames),
        "SHAPE_MISMATCH",
    )
    return t, frames


@dataclass(frozen=True, slots=True)
class _ReleaseMoments:
    """Release-axis ZTCF/ZVCF moments and dominance index on the sample clock."""

    t: np.ndarray
    z: np.ndarray
    v: np.ndarray
    dom: np.ndarray

    def events(
        self,
        kind: TransitionKind,
        s: np.ndarray,
        noise_mask: np.ndarray,
        hysteresis: float,
        dwell_ms: float,
        roles: tuple[str, str],
        axis: str,
    ) -> list[RoleTransitionEvent]:
        """Return confirmed sign reversals of ``s`` labelled ``(negative, positive)``."""
        _require(np.isfinite(s).all(), "NON_FINITE_VALUE")
        t = self.t
        found: list[RoleTransitionEvent] = []
        for i, j, state in _detect_bipolar_transitions(
            t, s, noise_mask, hysteresis, dwell_ms
        ):
            elapsed = float(t[j] - t[i]) * 1000
            _require(np.isfinite(elapsed), "NON_FINITE_VALUE")
            found.append(
                RoleTransitionEvent(
                    kind,
                    i,
                    float(t[i]),
                    j,
                    float(t[j]),
                    elapsed,
                    roles[int(state < 0)],
                    roles[int(state > 0)],
                    float(s[i]),
                    axis,
                    float(self.z[i]),
                    float(self.v[i]),
                    float(self.dom[i]),
                )
            )
        return found


@np.errstate(over="ignore", invalid="ignore")
def detect_role_transitions(
    *,
    timestamps_s: np.ndarray,
    frame: ClubGripFrame | Sequence[ClubGripFrame],
    m_ztcf_nm: np.ndarray,
    m_zvcf_nm: np.ndarray,
    omega_club_rad_s: np.ndarray,
    f_hand_n: np.ndarray,
    config: TransitionConfig = TransitionConfig(),
    metadata: Mapping[str, Any] | None = None,
) -> tuple[RoleTransitionEvent, ...]:
    """Detect sustained grip-role transitions on a physical-time dwell clock.

    Projects ZTCF/ZVCF moments, club angular velocity, and hand force onto the
    provided right-handed SO(3) club-grip frame(s), then emits confirmed
    dominance-crossover, release-power, axial-force, and transverse-force
    transitions that hold across hysteresis thresholds for at least
    ``config.dwell_ms``.

    Supply finite (N, 3) SI vectors and strictly increasing timestamps.
    Invalid inputs raise RoleTransitionError. Events sort by onset and kind.
    """
    _validate_metadata(metadata)
    _require(isinstance(config, TransitionConfig), "INVALID_CONFIG")
    t, frames = _validate_clock_and_frames(timestamps_s, frame)

    def project(data: np.ndarray, axis: str = "e_release") -> np.ndarray:
        a = _array(data)
        _require(a.shape == (len(t), 3), "SHAPE_MISMATCH")
        return np.einsum("ij,ij->i", a, [getattr(f, axis) for f in frames])

    z, v = project(m_ztcf_nm), project(m_zvcf_nm)
    total = abs(z) + abs(v)
    _require(np.isfinite(total).all(), "NON_FINITE_VALUE")
    noise = total < config.moment_noise_floor_nm
    dom = (abs(z) - abs(v)) / np.where(total > 0, total, 1.0)
    power = (z + v) * project(omega_club_rad_s)
    moments = _ReleaseMoments(t, z, v, dom)
    events = moments.events(
        TransitionKind.DOMINANCE_CROSSOVER,
        dom,
        noise,
        config.dominance_hysteresis,
        config.dwell_ms,
        ("zvcf_dominant", "ztcf_dominant"),
        "e_release",
    )
    unmasked = np.zeros_like(noise)
    events += moments.events(
        TransitionKind.RELEASE_POWER_REVERSAL,
        power,
        unmasked,
        config.power_hysteresis_w,
        config.dwell_ms,
        ("opposing", "assisting"),
        "e_release",
    )
    for kind, axis in [
        (TransitionKind.AXIAL_FORCE_REVERSAL, "e_shaft"),
        (TransitionKind.TRANSVERSE_FORCE_REVERSAL, "e_plane_normal"),
    ]:
        events += moments.events(
            kind,
            project(f_hand_n, axis),
            unmasked,
            config.force_hysteresis_n,
            config.dwell_ms,
            ("pull", "push"),
            axis,
        )
    return tuple(sorted(events, key=lambda e: (e.frame_index, e.kind)))
