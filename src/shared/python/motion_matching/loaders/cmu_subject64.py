"""CMU Subject 64 C3D -> BodyTarget mapping (#15786 WP-5).

Maps the CMU MoCap Subject 64 Plug-in-Gait marker set (``64_01.c3d``..
``64_15.c3d``: 44 marker labels per trial, 45 in ``64_01``, which also
carries a duplicate ``RHEE-1``) into canonical :class:`BodyTarget` marker
names, recording club-marker presence (``Subject1:WEP1``..``WEP3``), the
reason each unmapped marker is unused, and the basis of the trial kind.

Every setting lives in ``src/config/cmu_subject64_marker_map.json``:

* each mapped entry cites the canonical target's definition in
  ``src/config/cov_landmark_correspondence.json``;
* the source up axis is declared (``+z`` for the CMU capture, so no rotation
  is applied) and checked against the data: the mean shoulder-over-ankle
  offset of the output must point along +Z;
* the trial kind is pinned to the sha256 of each committed C3D file, so a
  renamed copy cannot change it.

All contract checks are explicit ``raise`` statements and hold under
``python -O``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from ..body_target import BodyTarget
from ..club_target import AlignOptions
from ._marker_clusters import fill_short_gaps, y_up_to_z_up
from .c3d_body import (
    assemble_body_target_on_own_clock,
    canonical_body_marker_names,
    file_sha256,
    read_c3d_marker_arrays,
)

CMU_SUBJECT64_CONFIG_PATH: Path = (
    Path(__file__).resolve().parents[4] / "config" / "cmu_subject64_marker_map.json"
)
_SCHEMA = "cmu-subject64-marker-map/1"
_TRIAL_KINDS = frozenset({"golf_swing", "putt"})
_UP_AXIS_TRANSFORMS: Mapping[str, Callable[[np.ndarray], np.ndarray]] = (
    MappingProxyType({"+z": lambda xyz: xyz, "+y": y_up_to_z_up})
)
_Z = 2


@dataclass(frozen=True)
class CmuSubject64Config:
    """Validated CMU Subject 64 mapping settings (see the module docstring)."""

    sample_rate_hz: float
    default_simulation_time_s: float
    source_up_axis: str
    orientation_upper_targets: tuple[str, ...]
    orientation_lower_targets: tuple[str, ...]
    club_markers: tuple[str, ...]
    marker_map: Mapping[str, str]
    marker_basis: Mapping[str, str]
    unmapped_reasons: Mapping[str, str]
    trials: Mapping[str, tuple[str, str]]


@dataclass(frozen=True)
class CmuSubject64TrialMapping:
    """Validated ``BodyTarget`` and marker-mapping provenance for one CMU 64 trial."""

    trial_id: str
    trial_kind: str
    trial_kind_basis: str
    body_target: BodyTarget
    mapped_markers: tuple[str, ...]
    unmapped_markers: tuple[str, ...]
    unmapped_reasons: Mapping[str, str]
    club_markers_present: tuple[str, ...]
    club_marker_status: str


def _positive_finite(value: object, name: str) -> float:
    """Return ``value`` as float; reject bool, non-numbers, inf, NaN and <= 0."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return float(value)


def _validate_marker_map(
    marker_map: object, club_markers: tuple[str, ...]
) -> Mapping[str, str]:
    """Return ``marker_map`` after checking sources, targets and uniqueness."""
    if not isinstance(marker_map, Mapping):
        raise TypeError(
            f"marker_map must be a Mapping, got {type(marker_map).__name__}"
        )
    if not marker_map:
        raise ValueError("marker_map must be non-empty")
    for src, tgt in marker_map.items():
        if not isinstance(src, str) or not isinstance(tgt, str):
            raise TypeError(f"marker_map entries must be str, got {src!r}: {tgt!r}")
        if not src or not tgt:
            raise ValueError(f"marker_map names must be non-empty: {src!r}: {tgt!r}")
    clubs = sorted(set(marker_map) & set(club_markers))
    if clubs:
        raise ValueError(f"club marker(s) cannot be body marker sources: {clubs}")
    unknown = sorted(set(marker_map.values()) - set(canonical_body_marker_names()))
    if unknown:
        raise ValueError(f"marker_map targets are not canonical BodyTarget: {unknown}")
    targets = list(marker_map.values())
    if len(set(targets)) != len(targets):
        dupes = sorted({t for t in targets if targets.count(t) > 1})
        raise ValueError(f"marker_map has duplicate target names: {dupes}")
    return marker_map


def load_cmu_subject64_config(
    path: Path = CMU_SUBJECT64_CONFIG_PATH,
) -> CmuSubject64Config:
    """Load and validate the CMU Subject 64 mapping settings.

    Raises:
        ValueError / TypeError: If any setting is missing, mistyped or invalid.
    """
    raw: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
    if raw.get("schema_version") != _SCHEMA:
        raise ValueError(f"schema_version must be {_SCHEMA!r}")
    if raw["source_up_axis"] not in _UP_AXIS_TRANSFORMS:
        raise ValueError(
            f"source_up_axis must be one of {sorted(_UP_AXIS_TRANSFORMS)}, "
            f"got {raw['source_up_axis']!r}"
        )
    club_markers = tuple(raw["club_markers"])
    entries: dict[str, dict[str, str]] = raw["marker_map"]
    marker_map = _validate_marker_map(
        {src: e["target"] for src, e in entries.items()}, club_markers
    )
    basis = {src: e["basis"] for src, e in entries.items()}
    if not all(isinstance(b, str) and b for b in basis.values()):
        raise ValueError("every marker_map entry needs a non-empty basis")
    reasons: dict[str, str] = raw["unmapped_reasons"]
    if set(reasons) & (set(marker_map) | set(club_markers)):
        raise ValueError("unmapped_reasons overlaps mapped or club markers")
    orient = (
        tuple(raw["orientation_upper_targets"]),
        tuple(raw["orientation_lower_targets"]),
    )
    if not all(orient) or not set(orient[0] + orient[1]) <= set(marker_map.values()):
        raise ValueError("orientation targets must be non-empty mapped targets")
    trials: dict[str, tuple[str, str]] = {}
    for trial_id, spec in raw["trials"].items():
        kind, digest = spec["kind"], spec["sha256"]
        if kind not in _TRIAL_KINDS:
            raise ValueError(f"trials[{trial_id}].kind must be in {_TRIAL_KINDS}")
        if len(digest) != 64 or set(digest) - set("0123456789abcdef"):
            raise ValueError(f"trials[{trial_id}].sha256 must be a hex sha256")
        trials[trial_id] = (kind, digest)
    return CmuSubject64Config(
        sample_rate_hz=_positive_finite(raw["sample_rate_hz"], "sample_rate_hz"),
        default_simulation_time_s=_positive_finite(
            raw["default_simulation_time_s"], "default_simulation_time_s"
        ),
        source_up_axis=raw["source_up_axis"],
        orientation_upper_targets=orient[0],
        orientation_lower_targets=orient[1],
        club_markers=club_markers,
        marker_map=MappingProxyType(dict(marker_map)),
        marker_basis=MappingProxyType(basis),
        unmapped_reasons=MappingProxyType(dict(reasons)),
        trials=MappingProxyType(trials),
    )


_CONFIG = load_cmu_subject64_config()
CMU_SUBJECT64_SAMPLE_RATE_HZ: float = _CONFIG.sample_rate_hz
CMU_SUBJECT64_DEFAULT_SIM_TIME_S: float = _CONFIG.default_simulation_time_s
CMU_SUBJECT64_CLUB_MARKERS: tuple[str, ...] = _CONFIG.club_markers
CMU_SUBJECT64_MARKER_MAP: Mapping[str, str] = _CONFIG.marker_map


def classify_cmu_subject64_trial(
    trial_id: str, *, config: CmuSubject64Config | None = None
) -> str:
    """Return the pinned kind (``'golf_swing'`` or ``'putt'``) of ``trial_id``.

    Raises:
        TypeError: If ``trial_id`` is not a ``str``.
        ValueError: If ``trial_id`` is not one of the pinned trial ids.
    """
    cfg = config or _CONFIG
    if not isinstance(trial_id, str):
        raise TypeError(f"trial_id must be str, got {type(trial_id).__name__}")
    if trial_id not in cfg.trials:
        raise ValueError(f"trial_id {trial_id!r} is not one of {sorted(cfg.trials)}")
    return cfg.trials[trial_id][0]


def _validate_opts(opts: object) -> AlignOptions:
    if not isinstance(opts, AlignOptions):
        raise TypeError(f"opts must be AlignOptions, got {type(opts).__name__}")
    _positive_finite(opts.sample_rate_hz, "sample_rate_hz")
    _positive_finite(opts.simulation_time_s, "simulation_time_s")
    return opts


def _check_z_up(
    z_up: Mapping[str, np.ndarray], cfg: CmuSubject64Config, source: str
) -> None:
    """Raise unless the mean upper-minus-lower target offset points along +Z."""
    for name in cfg.orientation_upper_targets + cfg.orientation_lower_targets:
        if name not in z_up:
            raise ValueError(f"up axis check needs mapped target {name!r}")
    upper = np.mean([z_up[n] for n in cfg.orientation_upper_targets], axis=0)
    lower = np.mean([z_up[n] for n in cfg.orientation_lower_targets], axis=0)
    diff = upper - lower
    finite = np.isfinite(diff).all(axis=1)
    offset = diff[finite].mean(axis=0) if finite.any() else np.full(3, np.nan)
    if not (np.isfinite(offset).all() and np.argmax(np.abs(offset)) == _Z):
        raise ValueError(
            f"{source}: declared source up axis {cfg.source_up_axis!r} does not "
            f"give Z-up output (mean upper-lower offset {offset.round(3)} m)"
        )
    if offset[_Z] <= 0:
        raise ValueError(
            f"{source}: declared source up axis {cfg.source_up_axis!r} gives an "
            f"inverted body (mean upper-lower offset {offset.round(3)} m)"
        )


def _resolve_trial(
    p: Path, trial_id: str | None, cfg: CmuSubject64Config
) -> tuple[str, str, str]:
    """Return ``(trial_id, kind, basis)`` after checking the pinned file digest."""
    tid = p.stem if trial_id is None else trial_id
    kind = classify_cmu_subject64_trial(tid, config=cfg)
    pinned = cfg.trials[tid][1]
    actual = file_sha256(p)
    if actual != pinned:
        raise ValueError(
            f"{p.name}: sha256 digest {actual} does not match the pinned digest "
            f"of trial {tid} ({pinned}); the trial kind cannot be trusted"
        )
    return tid, kind, f"pinned_sha256:{pinned}"


def load_cmu_subject64_body_target(
    path: Path | str,
    opts: AlignOptions | None = None,
    *,
    marker_map: Mapping[str, str] | None = None,
    trial_id: str | None = None,
    config: CmuSubject64Config | None = None,
) -> CmuSubject64TrialMapping:
    """Load and map a CMU Subject 64 C3D file into a canonical ``BodyTarget``.

    Args:
        path: The trial's ``.c3d`` file (``str`` or ``Path``).
        opts: Resampling options; defaults to the configured rate and duration.
        marker_map: Source-label -> canonical-target map; defaults to the
            configured, documented map.
        trial_id: Trial id; defaults to the file stem. Either way the file's
            sha256 must match the pinned digest of that trial.
        config: Settings; defaults to ``cmu_subject64_marker_map.json``.

    Returns:
        A :class:`CmuSubject64TrialMapping` whose ``body_target`` is Z-up and
        whose provenance lists every unmapped marker with its reason.

    Raises:
        TypeError: For a mistyped ``path``, ``opts``, ``marker_map`` or ``trial_id``.
        FileNotFoundError: If ``path`` is not a file.
        ValueError: For invalid options or map entries, an unknown trial, a
            digest mismatch, missing source markers or a failed up axis check.
    """
    cfg = config or _CONFIG
    if not isinstance(path, (str, Path)):
        raise TypeError(f"path must be str or Path, got {type(path).__name__}")
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"CMU Subject 64 C3D file not found: {p}")
    effective_opts = _validate_opts(
        AlignOptions(
            sample_rate_hz=cfg.sample_rate_hz,
            simulation_time_s=cfg.default_simulation_time_s,
        )
        if opts is None
        else opts
    )
    effective_map = _validate_marker_map(
        cfg.marker_map if marker_map is None else marker_map, cfg.club_markers
    )
    tid, trial_kind, kind_basis = _resolve_trial(p, trial_id, cfg)

    src_names = tuple(effective_map)
    metadata, raw_time, raw_dict = read_c3d_marker_arrays(p, src_names)
    to_z_up = _UP_AXIS_TRANSFORMS[cfg.source_up_axis]
    z_up = {
        effective_map[src]: to_z_up(fill_short_gaps(raw_dict[src])) for src in src_names
    }
    _check_z_up(z_up, cfg, p.name)
    body_target = assemble_body_target_on_own_clock(
        p, metadata, raw_time, z_up, tuple(effective_map.values()), effective_opts
    )

    available = list(metadata.marker_labels)
    club_present = tuple(m for m in cfg.club_markers if m in set(available))
    unmapped = tuple(
        m for m in available if m not in set(src_names) | set(club_present)
    )
    return CmuSubject64TrialMapping(
        trial_id=tid,
        trial_kind=trial_kind,
        trial_kind_basis=kind_basis,
        body_target=body_target,
        mapped_markers=src_names,
        unmapped_markers=unmapped,
        unmapped_reasons=MappingProxyType(
            {
                m: cfg.unmapped_reasons.get(m, "no documented correspondence")
                for m in unmapped
            }
        ),
        club_markers_present=club_present,
        club_marker_status="wep_markers_present" if club_present else "absent",
    )
