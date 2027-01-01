"""The job manifest (``job.yaml``), validated on load (#18279).

.. code-block:: yaml

    version: 1
    name: example
    inputs:                      # optional; paths are relative to job.yaml
      mesh: {path: mesh.npz, sha256: <64 hex>}
    stages:                      # run in this order
      - name: frames
        full: ["{python}", "{job_dir}/draw.py", "{out}"]
        lightweight: [...]       # optional; without it the stage has no preview
        outputs: [frames/00000.png]

Arguments may use ``{python}``, ``{job_dir}``, ``{out}``, ``{suffix}`` and
``{blender}``. A
``lightweight`` command must add ``{suffix}`` to each output name and stamp
``LIGHTWEIGHT PREVIEW`` on the frames.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

PROFILES = ("full", "lightweight")
SUFFIXES = {"full": "", "lightweight": "_LIGHTWEIGHT_PREVIEW"}


@dataclass(frozen=True)
class Stage:
    """One command per profile and the files it must leave behind."""

    name: str
    argv: dict[str, tuple[str, ...]]
    outputs: tuple[str, ...]

    def output_names(self, profile: str) -> list[str]:
        """Declared outputs, carrying the profile's file-name suffix."""
        paths = [PurePosixPath(p) for p in self.outputs]
        tail = SUFFIXES[profile]
        return [str(p.with_name(f"{p.stem}{tail}{p.suffix}")) for p in paths]


@dataclass(frozen=True)
class Job:
    """A validated manifest."""

    name: str
    folder: Path
    inputs: dict[str, tuple[Path, str]]
    stages: tuple[Stage, ...]

    def commands(self, profile: str, only: str | None = None) -> list[Stage]:
        """Stages to run. Precondition: each one has a command for ``profile``.

        There is no fallback: a missing command raises ``ValueError``.
        """
        if profile not in PROFILES:
            raise ValueError(f"profile must be one of {', '.join(PROFILES)}")
        chosen = [s for s in self.stages if only in (None, s.name)]
        if not chosen:
            raise ValueError(f"no stage named {only}")
        for stage in chosen:
            if profile not in stage.argv:
                raise ValueError(f"stage {stage.name} has no {profile} command")
        return chosen


def _strings(value: Any, what: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{what} must be a non-empty list")
    if not all(isinstance(item, str) for item in value):
        raise ValueError(f"{what} must hold strings only")
    return tuple(value)


def _stage(raw: dict[str, Any]) -> Stage:
    name = raw["name"]
    argv = {p: _strings(raw[p], f"{name}.{p}") for p in PROFILES if p in raw}
    if "full" not in argv:
        raise ValueError(f"stage {name} needs a full command")
    outputs = _strings(raw.get("outputs"), f"{name}.outputs")
    for output in outputs:
        path = PurePosixPath(output)
        if path.is_absolute() or ".." in path.parts or set(output) & {"\\", ":"}:
            raise ValueError(f"output must stay inside the out folder: {output}")
    return Stage(name, argv, outputs)


def load(path: Path) -> Job:
    """Read and validate a manifest; ``ValueError`` says what is wrong."""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if type(raw["version"]) is not int or raw["version"] != 1:
            raise ValueError(f"unknown manifest version {raw['version']!r}")
        folder = path.resolve().parent
        inputs = {
            key: (folder / item["path"], str(item["sha256"]))
            for key, item in (raw.get("inputs") or {}).items()
        }
        stages = tuple(_stage(item) for item in raw["stages"])
        if not stages:
            raise ValueError("a job needs at least one stage")
        return Job(str(raw["name"]), folder, inputs, stages)
    except (KeyError, TypeError, yaml.YAMLError) as error:
        raise ValueError(f"bad manifest {path.name}: {error!r}") from error
