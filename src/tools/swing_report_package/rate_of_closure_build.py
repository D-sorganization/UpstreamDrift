"""Build rate-of-closure report data and a viewer page from an RW3 capture (#18584)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from src.shared.python.biomechanics.conventions import fit_functional_swing_plane
from src.shared.python.biomechanics.rate_of_closure import (
    RateOfClosure,
    rate_of_closure,
)
from src.shared.python.biomechanics.rate_of_closure_inputs import (
    ClubMotion,
    address_return_time,
    read_rw3_club,
)
from src.tools.swing_report_package import report_data as rd
from src.tools.swing_report_package.model_viewer.build import write_viewer
from src.tools.swing_report_package.model_viewer.scene import Scene, validate_scene
from src.tools.swing_report_package.rate_of_closure_data import (
    closure_channels,
    closure_metrics,
    closure_scene_fields,
    twist_release_event,
)

#: Sensor orientations and digitized points pass through a model of the shaft.
_SOURCE = "estimated"


@dataclass(frozen=True)
class ClosureSettings:
    """What the capture file does not say.

    ``target_direction`` is the horizontal (x, y) from the ball to the target.
    ``impact_time_s`` of ``None`` uses the source's Impact Sample.
    """

    handedness: str
    plane_window_s: tuple[float, float]
    target_direction: tuple[float, float]
    impact_time_s: float | None = None


def _report_data(
    capture: Path,
    motion: ClubMotion,
    result: RateOfClosure,
    settings: ClosureSettings,
    impact: float,
    target: tuple[float, float, float],
) -> rd.ReportData:
    channels = closure_channels(result, _SOURCE)
    why = "Not computed by the rate-of-closure build"
    return rd.ReportData(
        time_s=motion.times_s,
        channels=channels,
        target_direction=target,
        handedness=settings.handedness,
        synthetic=False,
        events=[
            rd.Scalar("impact", "Impact", impact, "s", _SOURCE),
            *twist_release_event(result, _SOURCE),
        ],
        metrics=closure_metrics(result, _SOURCE),
        inputs={"capture": capture},
        settings=asdict(settings),
        missing={
            name: why
            for name, row in rd.load_dictionary().items()
            if row["videos"] and name not in channels
        },
    )


def _scene(motion: ClubMotion, data: rd.ReportData, result: RateOfClosure) -> Scene:
    quats = Rotation.from_matrix(motion.club.rotations).as_quat()[:, [3, 0, 1, 2]]
    ends = np.stack([motion.butt_positions_m, motion.head_positions_m], axis=1)
    return validate_scene(
        {
            "t": motion.times_s,
            "body_names": np.array(["Club"]),
            "body_pos_m": motion.butt_positions_m[:, None],
            "body_quat_wxyz": quats[:, None],
            "point_names": np.array(["Butt", "Clubhead"]),
            "point_pos_m": ends,
            "skeleton_links": np.array([[0, 1]]),
            "event_names": np.array([event.title for event in data.events]),
            "event_time_s": np.array([event.value for event in data.events]),
            "target_direction": np.array(data.target_direction),
            "handedness": np.array(data.handedness),
            **closure_scene_fields(result),
        }
    )


def build_closure_package(capture: Path, out: Path, settings: ClosureSettings) -> None:
    """Write ``out/report_data`` and ``out/viewer.html`` for one capture.

    Preconditions: ``out`` does not exist; ``capture`` is an RW3 file with a
    digitized Club shaft. Postcondition: both outputs are valid. Raises
    ``ValueError`` before writing when the capture or settings cannot be used.
    """
    if out.exists():
        raise ValueError(f"output already exists: {out}")
    x, y = settings.target_direction
    length = float(np.hypot(x, y))
    if not np.isfinite(length) or length == 0:
        raise ValueError("target_direction must be a non-zero horizontal direction")
    motion = read_rw3_club(capture)
    impact = settings.impact_time_s
    if impact is None:
        impact = address_return_time(motion.times_s, motion.head_positions_m)
    plane = fit_functional_swing_plane(
        motion.times_s, motion.head_positions_m, settings.plane_window_s
    )
    result = rate_of_closure(
        motion.times_s,
        motion.club,
        plane,
        handedness=settings.handedness,
        impact_time_s=impact,
    )
    target = (x / length, y / length, 0.0)
    data = _report_data(capture, motion, result, settings, impact, target)
    scene = _scene(motion, data, result)
    rd.write_report_data(data, out / "report_data")
    write_viewer(scene, out / "viewer.html")
