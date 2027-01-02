"""One Blender frame render, checked before and after (#18279).

The work folder holds ``tl_<key>.json`` (camera timeline), ``static_<key>.json``
and ``mesh_<key>.npz`` (posed meshes). The scene script reads the work folder
from ``SHOWCASE_WORK``, takes ``<key> <mode> <samples>`` after ``--`` and writes
``<ks|fr>_<key>/<fo|dtl>/<sample>.png``. Nothing falls back to another renderer.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np

from .shaft import deform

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
        meshes = (
            (f"scene_{self.key}.blend",)
            if self.baked_scene
            else (f"static_{self.key}.json", f"mesh_{self.key}.npz")
        )
        needed = [self.blender, self.scene, self.timeline]
        return [
            p for p in [*needed, *(self.work / n for n in meshes)] if not p.is_file()
        ]

    @property
    def baked_scene(self) -> bool:
        """Whether the tracked consumer reads an already baked native scene."""
        return self.scene.resolve() == Path(__file__).with_name("scene.py").resolve()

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


def _prepare(job: RenderJob) -> RenderJob:
    """Keep source poses intact and never resume a segmented frame as a tube."""
    if job.baked_scene:
        return job
    static = job.work / f"static_{job.key}.json"
    scene = json.loads(static.read_text(encoding="utf-8"))
    if not any("_shaft_link" in g["name"] for g in scene["geoms"]):
        return job
    mesh = job.work / f"mesh_{job.key}.npz"
    with np.load(mesh, allow_pickle=False) as archive:
        poses = dict(archive)
    if not deform(scene, poses):
        raise ValueError("unrecognized shaft link names")
    # Keep resumable frames separate when a solver export or scene changes.
    signature = hashlib.sha256()
    for source in (static, mesh, job.timeline, job.scene):
        with source.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                signature.update(chunk)
    work = job.work / ".shaft-v1" / f"{job.samples}-{signature.hexdigest()[:16]}"
    work.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(job.timeline, work / job.timeline.name)
    (work / static.name).write_text(json.dumps(scene), encoding="utf-8")
    np.savez(work / mesh.name, **poses)
    return replace(job, work=work)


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
    prepared = _prepare(job)
    env = {**os.environ, "SHOWCASE_WORK": str(prepared.work.resolve())}
    code = run(prepared.command(), env=env, check=False).returncode
    if code != 0:
        raise RuntimeError(f"Blender failed with exit code {code}")
    outputs = prepared.expected_frames()
    absent = [p for p in outputs if not p.is_file() or p.stat().st_size == 0]
    if absent:
        raise RuntimeError(f"{len(absent)} frame(s) not written, first: {absent[0]}")
    if prepared != job:
        for src, dst in zip(outputs, frames, strict=True):
            dst.parent.mkdir(parents=True, exist_ok=True)
            partial = dst.with_suffix(".tube.part")
            shutil.copyfile(src, partial)
            partial.replace(dst)
    return len(frames)
