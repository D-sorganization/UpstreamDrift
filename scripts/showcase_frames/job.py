"""One Blender frame render, checked before and after (#18279).

The work folder holds ``tl_<key>.json`` (camera timeline), ``static_<key>.json``
and ``mesh_<key>.npz`` (posed meshes). The scene script reads the work folder
from ``SHOWCASE_WORK``, takes ``<key> <mode> <samples>`` after ``--`` and writes
``<ks|fr>_<key>/<fo|dtl>/<sample>.png``. Nothing falls back to another renderer.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import subprocess

MODES = {"keys": "ks", "full": "fr"}
PANES = ("fo", "dtl")


@dataclass(frozen=True)
class RenderJob:
    """What to render. Precondition: known mode, positive samples, plain key."""

    blender: Path
    scene: Path
    work: Path
    key: str
    mode: str
    samples: int

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {', '.join(MODES)}: {self.mode}")
        if type(self.samples) is not int:
            raise TypeError(f"samples must be an int: {self.samples!r}")
        if self.samples < 1:
            raise ValueError(f"samples must be positive: {self.samples}")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", self.key):
            raise ValueError(f"key may hold letters, digits, _ and -: {self.key}")

    @property
    def timeline(self) -> Path:
        """Camera timeline file for this key."""
        return self.work / f"tl_{self.key}.json"

    @property
    def frame_folder(self) -> Path:
        """Folder the scene script writes this job's frames to."""
        return self.work / f"{MODES[self.mode]}_{self.key}"

    def command(self) -> list[str]:
        """Blender command line; a script error gives a non-zero exit code."""
        options = ["-b", "--factory-startup", "--python-exit-code", "1", "-P"]
        script = str(self.scene.resolve())
        tail = ["--", self.key, self.mode, str(self.samples)]
        return [str(self.blender), *options, script, *tail]

    def missing_inputs(self) -> list[Path]:
        """Required files that do not exist; empty when the job can start."""
        meshes = (f"static_{self.key}.json", f"mesh_{self.key}.npz")
        needed = [self.blender, self.scene, self.timeline]
        return [
            p for p in [*needed, *(self.work / n for n in meshes)] if not p.is_file()
        ]

    def expected_frames(self) -> list[Path]:
        """Every PNG this job must leave behind, read from the timeline."""
        try:
            data = json.loads(self.timeline.read_text(encoding="utf-8"))
            count = len(data["frames"])
            samples = list(data["keys"]) if self.mode == "keys" else range(count)
            if not samples or any(i not in range(count) for i in samples):
                raise ValueError("no samples, or a key outside the frames")
        except (ValueError, KeyError, TypeError) as error:
            raise ValueError(f"bad timeline {self.timeline.name}: {error}") from error
        folder = self.frame_folder
        return [folder / pane / f"{i:05d}.png" for pane in PANES for i in samples]


def render(
    job: RenderJob, run: Callable[..., subprocess.CompletedProcess] = subprocess.run
) -> int:
    """Run Blender and return the number of frames present.

    Frames already on disk are kept by the scene script, so a rerun resumes.
    Raises ``FileNotFoundError`` or ``ValueError`` before Blender starts, and
    ``RuntimeError`` if it fails or any expected frame is missing or empty.
    """
    if missing := job.missing_inputs():
        raise FileNotFoundError(f"missing: {', '.join(str(p) for p in missing)}")
    from scripts.showcase_frames.quality import admit_timeline

    frames = job.expected_frames()
    admit_timeline(job.work, job.key)
    env = {**os.environ, "SHOWCASE_WORK": str(job.work.resolve())}
    code = run(job.command(), env=env, check=False).returncode
    if code != 0:
        raise RuntimeError(f"Blender failed with exit code {code}")
    absent = [p for p in frames if not p.is_file() or p.stat().st_size == 0]
    if absent:
        raise RuntimeError(f"{len(absent)} frame(s) not written, first: {absent[0]}")
    return len(frames)
