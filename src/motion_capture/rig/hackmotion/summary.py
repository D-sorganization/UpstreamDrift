"""Operator screens for ``record --hackmotion`` (#16853).

Plain language only: no hex, no codes and no tracebacks reach the operator.
The Stop summary is one screen, so it refuses to render past its line budget
rather than scroll.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ..session import CameraStats, SessionManifest

CAMERAS_ONLY_QUESTION = "Record cameras only? [y/N] "
VERDICT_TEXT = {
    "complete": "Wrist data recorded for the whole take.",
    "partial_imu": "Wrist data is partial: the wrist app stopped during the take. "
    "The camera video is complete.",
    "cameras_only": "Recorded cameras only, without wrist data.",
}


def missing_sensor_message(missing: Sequence[str]) -> str:
    """Tell the operator which wrist is missing and offer a cameras-only take.

    Raises:
        ValueError: ``missing`` is empty (there is nothing to report).
    """
    if not missing:
        raise ValueError("missing must name at least one wrist sensor")
    names = ", ".join(missing)
    return (
        f"Wrist sensor not detected: {names}.\n"
        "Check that it is charged, switched on and close to the laptop.\n"
        "You can still record cameras only: the swing video is captured, "
        "without wrist data."
    )


def _dropped(camera: CameraStats, duration_s: float) -> int:
    expected = round(duration_s * camera.requested_mode.fps)
    return max(0, expected - camera.frames) + camera.failed_reads


@dataclass(frozen=True)
class StopSummary:
    """The counts the operator needs once Stop is pressed."""

    cameras_ok: int
    cameras_total: int
    wrists_ok: int
    wrists_total: int
    sync_quality: str
    frames_dropped: int
    verdict: str

    @classmethod
    def from_session(
        cls, manifest: SessionManifest, imu: Mapping[str, Any]
    ) -> StopSummary:
        """Count cameras from the manifest and wrists and sync from its IMU block."""
        wrists = imu["wrists"]
        verdict = str(imu["verdict"])
        if verdict not in VERDICT_TEXT:
            raise ValueError(f"unknown IMU verdict {verdict!r}")
        cameras = manifest.cameras
        return cls(
            cameras_ok=sum(1 for c in cameras if c.state == "ok"),
            cameras_total=len(cameras),
            wrists_ok=len(wrists["present"]),
            wrists_total=len(wrists["expected"]),
            sync_quality=str(imu["timing"]["quality"]),
            frames_dropped=sum(_dropped(c, manifest.duration_s) for c in cameras),
            verdict=verdict,
        )

    def render(self, max_lines: int) -> str:
        """One screen of plain text.

        Raises:
            ValueError: The summary would not fit in ``max_lines`` lines.
        """
        sync = (
            "cameras only (no wrist sync)"
            if self.verdict == "cameras_only"
            else self.sync_quality
        )
        lines = [
            "Take stopped.",
            f"Cameras {self.cameras_ok}/{self.cameras_total}",
            f"Wrists {self.wrists_ok}/{self.wrists_total}",
            f"Sync quality: {sync}",
            f"Frames dropped: {self.frames_dropped}",
            VERDICT_TEXT[self.verdict],
        ]
        if len(lines) > max_lines:
            raise ValueError(
                f"summary needs {len(lines)} lines but one screen allows {max_lines}"
            )
        return "\n".join(lines)
