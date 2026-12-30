"""CMU Subject 64 C3D -> BodyTarget mapping (#15786 WP-5).

Maps the CMU MoCap Subject 64 Plug-in-Gait marker set (``64_01.c3d``..
``64_15.c3d``: 44 marker labels per trial, 45 in ``64_01``, which also
carries a duplicate ``RHEE-1``) into canonical :class:`BodyTarget` marker
names, recording club-marker presence (``Subject1:WEP1``..``WEP3``), the
reason each unmapped marker is unused, and the basis of the trial kind.

Every setting lives in ``src/config/cmu_subject64_marker_map.json``:

* reference targets cite the landmark correspondence file. Additional
  Plug-in-Gait targets preserve measured surface locations;
* the source up axis is declared (``+z`` for the CMU capture, so no rotation
  is applied) and checked against the data: the mean shoulder-over-ankle
  offset of the output must point along +Z;
* the trial kind is pinned to the sha256 of each committed C3D file, so a
  renamed copy cannot change it;
* by default the output window covers the whole trial (``address``
  alignment, duration taken from the data), so the backswing is kept; any
  window whose valid-frame fraction falls below ``min_valid_frame_fraction``
  (for example an impact-aligned window that runs past the data) is rejected.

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

from src.shared.python._contracts_validators import require_mapping_field

from ..body_target import BodyTarget
from ..club_target import AlignOptions, ValidAlignment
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
# Required even if a configuration accidentally lists them as unused.
_RECOVERED_SOURCES = frozenset(
    f"Subject1:{label}"
    for label in (
        "CLAV",
        "STRN",
        "T10",
        "RBAC",
        *(
            side + suffix
            for side in "LR"
            for suffix in ("WRA", "FIN", "FRM", "FHD", "BHD", "THI", "SHN", "HEE")
        ),
    )
)
_HEEL_ALIAS = "Subject1:RHEE-1"
#: Alignments whose window starts at the first source frame, so a window of the
#: trial's own length covers the whole trial.
_WHOLE_TRIAL_ALIGNMENTS: Mapping[str, ValidAlignment] = MappingProxyType(
    {"address": "address", "none": "none"}
)


@dataclass(frozen=True)
class CmuSubject64Config:
    """Validated CMU Subject 64 mapping settings (see the module docstring)."""

    sample_rate_hz: float
    default_time_alignment: ValidAlignment
    min_valid_frame_fraction: float
    source_up_axis: str
    orientation_upper_targets: tuple[str, ...]
    orientation_lower_targets: tuple[str, ...]
    club_markers: tuple[str, ...]
    marker_map: Mapping[str, str]
    marker_basis: Mapping[str, str]
    marker_aliases: Mapping[str, str]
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


def _finite_float(value: object, name: str) -> float:
    """Return ``value`` as a finite float, naming ``name`` when it is not one."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(
            f"{name} must be finite, got an integer too large for a float"
        ) from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _positive_finite(value: object, name: str) -> float:
    """Return ``value`` as float; reject bool, non-numbers, inf, NaN and <= 0."""
    number = _finite_float(value, name)
    if number <= 0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return number


def _non_negative_finite(value: object, name: str) -> float:
    """Return ``value`` as float; require a finite real number >= 0."""
    number = _finite_float(value, name)
    if number < 0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return number


def _unit_fraction(value: object, name: str) -> float:
    """Return ``value`` as float; require a finite number in (0, 1]."""
    fraction = _positive_finite(value, name)
    if fraction > 1.0:
        raise ValueError(f"{name} must be in (0, 1], got {value!r}")
    return fraction


def _non_empty_text(value: str, name: str) -> str:
    """Return ``value`` when it has content beyond whitespace, else raise."""
    if not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _field(container: object, key: str, kind: type, where: str) -> Any:
    """Return ``container[key]`` after checking presence and type.

    Raises ``ValueError`` naming ``where`` and ``key`` when the field is missing
    and ``TypeError`` when it has the wrong type, so a malformed settings file
    never escapes as a bare ``KeyError`` or ``TypeError``.
    """
    value = require_mapping_field(container, key, where)
    if not isinstance(value, kind) or (
        isinstance(value, bool) and kind not in (bool, object)
    ):
        raise TypeError(
            f"{where}.{key} must be {kind.__name__}, got {type(value).__name__}"
        )
    return value


def _str_tuple(container: object, key: str, where: str) -> tuple[str, ...]:
    """Return ``container[key]`` as a tuple of strings (a JSON list of strings)."""
    items = _field(container, key, list, where)
    if not all(isinstance(item, str) for item in items):
        raise TypeError(f"{where}.{key} must be a list of strings, got {items!r}")
    return tuple(items)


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
    missing = sorted(_RECOVERED_SOURCES - marker_map.keys())
    if missing:
        raise ValueError(f"marker_map missing anatomical sources: {missing}")
    if _HEEL_ALIAS in marker_map or _HEEL_ALIAS in club_markers:
        raise ValueError(f"{_HEEL_ALIAS} is reserved for the right heel alias")
    return marker_map


def _require_file(path: object, label: str) -> Path:
    """Return ``path`` as a file ``Path``, or raise a labelled contract error."""
    if not isinstance(path, (str, Path)):
        raise TypeError(f"path must be str or Path, got {type(path).__name__}")
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"{label} not found: {p}")
    return p


def load_cmu_subject64_config(
    path: Path = CMU_SUBJECT64_CONFIG_PATH,
) -> CmuSubject64Config:
    """Load and validate the CMU Subject 64 mapping settings.

    Raises:
        TypeError: If ``path`` is not a ``str`` or ``Path``, or a setting is
            mistyped.
        FileNotFoundError: If ``path`` is not a file.
        ValueError: If a setting is missing or invalid, or the file is not JSON.
    """
    p = _require_file(path, "CMU Subject 64 config")
    where = p.name
    text = p.read_text(encoding="utf-8")
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{where}: not valid JSON ({exc})") from exc
    if _field(raw, "schema_version", str, where) != _SCHEMA:
        raise ValueError(f"{where}: schema_version must be {_SCHEMA!r}")
    up_axis = _field(raw, "source_up_axis", str, where)
    if up_axis not in _UP_AXIS_TRANSFORMS:
        raise ValueError(
            f"{where}: source_up_axis must be one of {sorted(_UP_AXIS_TRANSFORMS)}, "
            f"got {up_axis!r}"
        )
    alignment = _field(raw, "default_time_alignment", str, where)
    if alignment not in _WHOLE_TRIAL_ALIGNMENTS:
        raise ValueError(
            f"{where}: default_time_alignment must be one of "
            f"{sorted(_WHOLE_TRIAL_ALIGNMENTS)} (a whole-trial window), got "
            f"{alignment!r}"
        )
    club_markers = _str_tuple(raw, "club_markers", where)
    entries = _field(raw, "marker_map", dict, where)
    marker_map = _validate_marker_map(
        {
            src: _field(e, "target", str, f"{where}: marker_map[{src}]")
            for src, e in entries.items()
        },
        club_markers,
    )
    basis = {
        src: _non_empty_text(
            _field(e, "basis", str, f"{where}: marker_map[{src}]"),
            f"{where}: marker_map[{src}].basis",
        )
        for src, e in entries.items()
    }
    aliases = _field(raw, "marker_aliases", dict, where)
    if aliases != {_HEEL_ALIAS: "Subject1:RHEE"}:
        raise ValueError(f"{where}: {_HEEL_ALIAS} must alias Subject1:RHEE")
    reasons = _field(raw, "unmapped_reasons", dict, where)
    for marker in reasons:
        _non_empty_text(
            _field(reasons, marker, str, f"{where}: unmapped_reasons[{marker}]"),
            f"{where}: unmapped_reasons[{marker}]",
        )
    if set(reasons) & (set(marker_map) | set(aliases) | set(club_markers)):
        raise ValueError(f"{where}: unmapped_reasons overlaps mapped or club markers")
    orient = (
        _str_tuple(raw, "orientation_upper_targets", where),
        _str_tuple(raw, "orientation_lower_targets", where),
    )
    if not all(orient) or not set(orient[0] + orient[1]) <= set(marker_map.values()):
        raise ValueError(
            f"{where}: orientation targets must be non-empty mapped targets"
        )
    trials: dict[str, tuple[str, str]] = {}
    trial_specs = _field(raw, "trials", dict, where)
    if not trial_specs:
        raise ValueError(f"{where}: trials must be non-empty")
    for trial_id, spec in trial_specs.items():
        at = f"{where}: trials[{trial_id}]"
        kind = _field(spec, "kind", str, at)
        digest = _field(spec, "sha256", str, at)
        if kind not in _TRIAL_KINDS:
            raise ValueError(f"{at}.kind must be in {sorted(_TRIAL_KINDS)}")
        if len(digest) != 64 or set(digest) - set("0123456789abcdef"):
            raise ValueError(f"{at}.sha256 must be a hex sha256")
        trials[trial_id] = (kind, digest)
    return CmuSubject64Config(
        sample_rate_hz=_positive_finite(
            _field(raw, "sample_rate_hz", object, where), "sample_rate_hz"
        ),
        default_time_alignment=_WHOLE_TRIAL_ALIGNMENTS[alignment],
        min_valid_frame_fraction=_unit_fraction(
            _field(raw, "min_valid_frame_fraction", object, where),
            "min_valid_frame_fraction",
        ),
        source_up_axis=up_axis,
        orientation_upper_targets=orient[0],
        orientation_lower_targets=orient[1],
        club_markers=club_markers,
        marker_map=MappingProxyType(dict(marker_map)),
        marker_basis=MappingProxyType(basis),
        marker_aliases=MappingProxyType(aliases),
        unmapped_reasons=MappingProxyType(dict(reasons)),
        trials=MappingProxyType(trials),
    )


_CONFIG = load_cmu_subject64_config()
CMU_SUBJECT64_SAMPLE_RATE_HZ: float = _CONFIG.sample_rate_hz
CMU_SUBJECT64_MIN_VALID_FRAME_FRACTION: float = _CONFIG.min_valid_frame_fraction
CMU_SUBJECT64_CLUB_MARKERS: tuple[str, ...] = _CONFIG.club_markers
CMU_SUBJECT64_MARKER_MAP: Mapping[str, str] = _CONFIG.marker_map


def _config_or_default(config: object) -> CmuSubject64Config:
    """Return ``config`` when given, else the module default; reject non-configs."""
    if config is None:
        return _CONFIG
    if not isinstance(config, CmuSubject64Config):
        raise TypeError(
            f"config must be CmuSubject64Config, got {type(config).__name__}"
        )
    return config


def classify_cmu_subject64_trial(
    trial_id: str, *, config: CmuSubject64Config | None = None
) -> str:
    """Return the pinned kind (``'golf_swing'`` or ``'putt'``) of ``trial_id``.

    Raises:
        TypeError: If ``trial_id`` is not a ``str`` or ``config`` is not a
            :class:`CmuSubject64Config`.
        ValueError: If ``trial_id`` is not one of the pinned trial ids.
    """
    cfg = _config_or_default(config)
    if not isinstance(trial_id, str):
        raise TypeError(f"trial_id must be str, got {type(trial_id).__name__}")
    if trial_id not in cfg.trials:
        raise ValueError(f"trial_id {trial_id!r} is not one of {sorted(cfg.trials)}")
    return cfg.trials[trial_id][0]


def _validate_opts(opts: object) -> AlignOptions:
    """Return ``opts`` after checking its types, finiteness and window fit."""
    if not isinstance(opts, AlignOptions):
        raise TypeError(f"opts must be AlignOptions, got {type(opts).__name__}")
    _positive_finite(opts.sample_rate_hz, "sample_rate_hz")
    duration = _positive_finite(opts.simulation_time_s, "simulation_time_s")
    impact = _non_negative_finite(opts.impact_target_t_s, "impact_target_t_s")
    if opts.time_alignment == "impact" and impact > duration:
        raise ValueError(
            "impact_target_t_s must be <= simulation_time_s under impact "
            f"alignment, got {impact} > {duration}"
        )
    return opts


def _whole_trial_opts(cfg: CmuSubject64Config, raw_time: np.ndarray) -> AlignOptions:
    """Default options: the configured rate over the trial's own duration."""
    return _validate_opts(
        AlignOptions(
            sample_rate_hz=cfg.sample_rate_hz,
            simulation_time_s=float(raw_time[-1] - raw_time[0]),
            time_alignment=cfg.default_time_alignment,
        )
    )


def _require_valid_frames(
    target: BodyTarget, cfg: CmuSubject64Config, source: str
) -> None:
    """Raise unless enough output frames carry every marker (no window past data)."""
    valid = float(np.isfinite(target.marker_xyz).all(axis=(1, 2)).mean())
    if valid < cfg.min_valid_frame_fraction:
        raise ValueError(
            f"{source}: valid-frame fraction {valid:.3f} is below the floor "
            f"{cfg.min_valid_frame_fraction:.3f}; the output window extends past "
            "the captured data (use the default whole-trial window)"
        )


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


def _merge_marker_aliases(
    raw: dict[str, np.ndarray], aliases: Mapping[str, str]
) -> None:
    """Prefer whole primary samples and never mix axes from different traces."""
    for name, xyz in raw.items():
        if np.isinf(xyz).any() or not np.isfinite(xyz).all(axis=1).any():
            raise ValueError(f"{name}: infinite coordinates or no finite samples")
    for alias, source in aliases.items():
        if alias in raw:
            primary, alternate = raw[source], raw[alias]
            use = ~np.isfinite(primary).all(axis=1) & np.isfinite(alternate).all(axis=1)
            primary[use] = alternate[use]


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
        opts: Resampling options; defaults to the configured rate and alignment
            over the trial's own duration, so the whole trial is kept.
        marker_map: Source-label -> canonical-target map; defaults to the
            configured, documented map.
        trial_id: Trial id; defaults to the file stem. Either way the file's
            sha256 must match the pinned digest of that trial.
        config: Settings; defaults to ``cmu_subject64_marker_map.json``.

    Returns:
        A :class:`CmuSubject64TrialMapping` whose ``body_target`` is Z-up, has
        a valid-frame fraction of at least ``min_valid_frame_fraction``, and
        whose provenance lists every unmapped marker with its reason.

    Raises:
        TypeError: For a mistyped ``path``, ``opts``, ``marker_map``,
            ``trial_id`` or ``config``.
        FileNotFoundError: If ``path`` is not a file.
        ValueError: For invalid options or map entries, an unknown trial, a
            digest mismatch, missing source markers, a failed up axis check
            or a window whose valid-frame fraction is below the floor.
    """
    cfg = _config_or_default(config)
    p = _require_file(path, "CMU Subject 64 C3D file")
    explicit_opts = None if opts is None else _validate_opts(opts)
    effective_map = _validate_marker_map(
        cfg.marker_map if marker_map is None else marker_map, cfg.club_markers
    )
    tid, trial_kind, kind_basis = _resolve_trial(p, trial_id, cfg)

    src_names = tuple(effective_map)
    metadata, raw_time, raw_dict = read_c3d_marker_arrays(
        p, src_names, optional_names=tuple(cfg.marker_aliases)
    )
    _merge_marker_aliases(raw_dict, cfg.marker_aliases)
    to_z_up = _UP_AXIS_TRANSFORMS[cfg.source_up_axis]
    z_up = {
        effective_map[src]: to_z_up(fill_short_gaps(raw_dict[src])) for src in src_names
    }
    _check_z_up(z_up, cfg, p.name)
    effective_opts = explicit_opts or _whole_trial_opts(cfg, raw_time)
    body_target = assemble_body_target_on_own_clock(
        p, metadata, raw_time, z_up, tuple(effective_map.values()), effective_opts
    )
    _require_valid_frames(body_target, cfg, p.name)

    available = set(metadata.marker_labels)
    club_present = tuple(m for m in cfg.club_markers if m in available)
    accounted = raw_dict.keys() | set(club_present)
    unmapped = tuple(m for m in metadata.marker_labels if m not in accounted)
    undocumented = sorted(set(unmapped) - cfg.unmapped_reasons.keys())
    if undocumented:
        raise ValueError(f"{p.name}: undocumented markers: {undocumented}")
    return CmuSubject64TrialMapping(
        trial_id=tid,
        trial_kind=trial_kind,
        trial_kind_basis=kind_basis,
        body_target=body_target,
        mapped_markers=tuple(raw_dict),
        unmapped_markers=unmapped,
        unmapped_reasons=MappingProxyType(
            {m: cfg.unmapped_reasons[m] for m in unmapped}
        ),
        club_markers_present=club_present,
        club_marker_status="wep_markers_present" if club_present else "absent",
    )
