"""Run a manifest's stages from pushed code only and lock what was used (#18279)."""

from __future__ import annotations

from collections.abc import Callable
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from scripts.showcase_render import manifest

LOCK_NAME = "render.lock.json"


class RefusedError(RuntimeError):
    """The working copy or output folder would make the run unrepeatable."""


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    )
    return done.stdout.rstrip()


def pushed_commit(repo: Path) -> str:
    """The HEAD commit. Precondition: clean tree and HEAD on a remote branch."""
    status = _git(repo, "status", "--porcelain", "--untracked-files=all")
    if status:
        kind = "untracked" if status.startswith("??") else "dirty"
        raise RefusedError(f"{kind} working copy:\n{status}")
    if not _git(repo, "branch", "-r", "--contains", "HEAD"):
        raise RefusedError("unpushed commit: push it before rendering")
    return _git(repo, "rev-parse", "HEAD")


def sha256(path: Path) -> str:
    """Hex digest of a file, read in blocks."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _checked_inputs(job: manifest.Job) -> dict[str, str]:
    found = {}
    for key, (path, expected) in job.inputs.items():
        if not path.is_file():
            raise FileNotFoundError(f"input {key} is missing: {path}")
        found[key] = sha256(path)
        if found[key] != expected:
            raise ValueError(f"input {key} does not match its sha256")
    return found


def find_blender(given: str | None = None) -> tuple[str, str]:
    """Blender path and version, from ``given``, ``$BLENDER`` or ``PATH``."""
    found = given or os.environ.get("BLENDER") or shutil.which("blender")
    if not found:
        raise FileNotFoundError("Blender not found; pass --blender")
    # Argument list, no shell: the operator chooses which Blender binary to run.
    done = subprocess.run(
        # nosemgrep: python.lang.security.audit.dangerous-subprocess-use-tainted-env-args.dangerous-subprocess-use-tainted-env-args
        [found, "--version"],
        check=True,
        capture_output=True,
        text=True,
    )
    return found, done.stdout.splitlines()[0]


def run(
    job_path: Path,
    out: Path,
    *,
    repo: Path,
    profile: str = "full",
    stage: str | None = None,
    blender: str | None = None,
    execute: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> Path:
    """Run the job and return the lock file written in ``out``.

    Raises ``RefusedError``, ``ValueError`` or ``FileNotFoundError`` before any
    stage starts, and ``RuntimeError`` if a stage fails or leaves an output
    unwritten. Old outputs are removed first, so a stale file never passes.
    """
    job = manifest.load(job_path)
    stages = job.commands(profile, stage)
    out, repo = out.resolve(), repo.resolve()
    if out.is_relative_to(repo) or not job.folder.is_relative_to(repo):
        raise RefusedError("the job must be in the repo and the out folder outside it")
    commit = pushed_commit(repo)
    inputs = _checked_inputs(job)
    values = {
        "python": sys.executable,
        "job_dir": str(job.folder),
        "out": str(out),
        "suffix": manifest.SUFFIXES[profile],
    }
    version = None
    if any("{blender}" in part for item in stages for part in item.argv[profile]):
        values["blender"], version = find_blender(blender)
    outputs: dict[str, str] = {}
    for item in stages:
        names = item.output_names(profile)
        for name in names:
            (out / name).parent.mkdir(parents=True, exist_ok=True)
            (out / name).unlink(missing_ok=True)
        command = [part.format_map(values) for part in item.argv[profile]]
        code = execute(command, cwd=repo, check=False).returncode
        if code != 0:
            raise RuntimeError(f"stage {item.name} failed with exit code {code}")
        for name in names:
            if not (out / name).is_file() or (out / name).stat().st_size == 0:
                raise RuntimeError(f"stage {item.name}: {name} not written")
            outputs[name] = sha256(out / name)
    lock = {
        "job": job.name,
        "commit": commit,
        "profile": profile,
        "stages": [s.name for s in stages],
        "python": sys.version.split()[0],
        "blender": version,
        "inputs": inputs,
        "outputs": outputs,
    }
    path = out / LOCK_NAME
    path.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    return path
