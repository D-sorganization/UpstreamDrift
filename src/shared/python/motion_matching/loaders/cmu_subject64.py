"""CMU Subject 64 44-marker C3D -> BodyTarget mapping (#15786 WP-5).

Maps the CMU MoCap Subject 64 Plug-in-Gait marker set (``64_01.c3d``..
``64_15.c3d``) into canonical :class:`BodyTarget` marker names while
recording club-marker presence (``Subject1:WEP1``..``WEP3``) and any
unmapped markers in explicit provenance.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np

from src.shared.python.contracts import postcondition, precondition

from ..body_target import BodyTarget
from ..club_target import AlignOptions
from ._marker_clusters import fill_short_gaps, y_up_to_z_up
from .c3d_body import (
    _align_to_own_clock,
    _c3d_source_provenance,
    _events_from_metadata,
    _import_c3d_reader_class,
    _pivot_marker_dict,
    _resample_markers,
)

CMU_SUBJECT64_SAMPLE_RATE_HZ: float = 120.0
CMU_SUBJECT64_DEFAULT_SIM_TIME_S: float = 3.0
CMU_SUBJECT64_SWING_COUNT: int = 10
CMU_SUBJECT64_TOTAL_TRIALS: int = 15

CMU_SUBJECT64_CLUB_MARKERS: tuple[str, ...] = (
    "Subject1:WEP1",
    "Subject1:WEP2",
    "Subject1:WEP3",
)

CMU_SUBJECT64_MARKER_MAP: Mapping[str, str] = MappingProxyType(
    {
        "Subject1:LFWT": "WaistLeft",
        "Subject1:RFWT": "WaistRight",
        "Subject1:LBWT": "WaistLBack",
        "Subject1:RBWT": "WaistRBack",
        "Subject1:C7": "BackTop",
        "Subject1:T10": "BackLeft",
        "Subject1:RBAC": "BackRight",
        "Subject1:RFHD": "HeadFront",
        "Subject1:LFHD": "HeadSide",
        "Subject1:LBHD": "HeadTop",
        "Subject1:LSHO": "LShoulderTop",
        "Subject1:LELB": "LElbowOut",
        "Subject1:LUPA": "LUArmHigh",
        "Subject1:LWRB": "LWristTop",
        "Subject1:RSHO": "RShoulderBack",
        "Subject1:RELB": "RElbowOut",
        "Subject1:RUPA": "RUArmHigh",
        "Subject1:RWRB": "RWristTop",
        "Subject1:LKNE": "LKneeOut",
        "Subject1:LTOE": "LToeIn",
        "Subject1:LMT5": "LToeOut",
        "Subject1:LANK": "LAnkleOut",
        "Subject1:RKNE": "RKneeOut",
        "Subject1:RTOE": "RToeIn",
        "Subject1:RMT5": "RToeOut",
        "Subject1:RANK": "RAnkleOut",
    }
)


@dataclass(frozen=True)
class CmuSubject64TrialMapping:
    """Validated ``BodyTarget`` and marker-mapping provenance for one CMU 64 trial."""

    trial_id: str
    trial_kind: str
    body_target: BodyTarget
    mapped_markers: tuple[str, ...]
    unmapped_markers: tuple[str, ...]
    club_markers_present: tuple[str, ...]
    club_marker_status: str


def _valid_trial_ids() -> frozenset[str]:
    return frozenset(
        f"64_{idx:02d}" for idx in range(1, CMU_SUBJECT64_TOTAL_TRIALS + 1)
    )


@precondition(
    lambda trial_id: trial_id in _valid_trial_ids(),
    "trial_id must be one of 64_01..64_15",
)
def classify_cmu_subject64_trial(trial_id: str) -> str:
    """Return ``'golf_swing'`` for 64_01..64_10 and ``'putt'`` for 64_11..64_15."""
    idx = int(trial_id.split("_", maxsplit=1)[1])
    return "golf_swing" if idx <= CMU_SUBJECT64_SWING_COUNT else "putt"


def _validate_marker_map(marker_map: Mapping[str, str]) -> bool:
    """Return True when ``marker_map`` is non-empty with unique target names."""
    if not marker_map:
        return False
    targets = list(marker_map.values())
    return all(
        isinstance(k, str) and k and isinstance(v, str) and v
        for k, v in marker_map.items()
    ) and len(set(targets)) == len(targets)


@precondition(
    lambda path, opts=None, *, marker_map=None: Path(path).is_file(),
    "CMU Subject 64 C3D file must exist",
)
@precondition(
    lambda path, opts=None, *, marker_map=None: (
        opts is None or (opts.sample_rate_hz > 0 and opts.simulation_time_s > 0)
    ),
    "AlignOptions sample_rate_hz and simulation_time_s must be > 0",
)
@precondition(
    lambda path, opts=None, *, marker_map=None: (
        marker_map is None or _validate_marker_map(marker_map)
    ),
    "marker_map must be non-empty with unique target names",
)
@postcondition(
    lambda result: isinstance(result, CmuSubject64TrialMapping),
    "load_cmu_subject64_body_target must return CmuSubject64TrialMapping",
)
def load_cmu_subject64_body_target(
    path: Path | str,
    opts: AlignOptions | None = None,
    *,
    marker_map: Mapping[str, str] | None = None,
) -> CmuSubject64TrialMapping:
    """Load and map a CMU Subject 64 C3D file into a canonical ``BodyTarget``."""
    p = Path(path)
    effective_opts = opts or AlignOptions(
        sample_rate_hz=CMU_SUBJECT64_SAMPLE_RATE_HZ,
        simulation_time_s=CMU_SUBJECT64_DEFAULT_SIM_TIME_S,
    )
    effective_map = CMU_SUBJECT64_MARKER_MAP if marker_map is None else marker_map

    trial_id = p.stem
    trial_kind = classify_cmu_subject64_trial(trial_id)

    reader = _import_c3d_reader_class()(p)
    metadata = reader.get_metadata()
    available = list(metadata.marker_labels)
    available_set = set(available)

    missing_src = [src for src in effective_map if src not in available_set]
    if missing_src:
        raise ValueError(
            f"CMU Subject 64 source markers missing from {p.name}: {missing_src}"
        )

    df = reader.points_dataframe(include_time=True, target_units="m")
    src_names = list(effective_map.keys())
    raw_dict, raw_time = _pivot_marker_dict(df, int(metadata.frame_count), src_names)

    z_up_mapped: dict[str, np.ndarray] = {
        target_name: y_up_to_z_up(fill_short_gaps(raw_dict[src_name]))
        for src_name, target_name in effective_map.items()
    }
    chosen_targets = tuple(effective_map.values())

    sim_time, impact_idx_out, time_offset = _align_to_own_clock(
        effective_opts, raw_time, z_up_mapped, event_raw_idx=None
    )
    marker_xyz = _resample_markers(
        sim_time,
        raw_time - time_offset,
        z_up_mapped,
        chosen_targets,
        float(metadata.frame_rate),
    )

    body_target = BodyTarget(
        time=sim_time,
        marker_xyz=marker_xyz,
        marker_names=chosen_targets,
        impact_idx=int(impact_idx_out),
        events=_events_from_metadata(metadata, sim_time, time_offset),
        source=_c3d_source_provenance(p),
    )

    club_present = tuple(m for m in CMU_SUBJECT64_CLUB_MARKERS if m in available_set)
    club_status = "wep_markers_present" if club_present else "absent"
    mapped_set = set(effective_map.keys()) | set(club_present)
    unmapped = tuple(m for m in available if m not in mapped_set)

    return CmuSubject64TrialMapping(
        trial_id=trial_id,
        trial_kind=trial_kind,
        body_target=body_target,
        mapped_markers=tuple(effective_map.keys()),
        unmapped_markers=unmapped,
        club_markers_present=club_present,
        club_marker_status=club_status,
    )
