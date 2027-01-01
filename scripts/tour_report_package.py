"""Build two existing report packages and check fresh-run reproducibility (#18347).

Developer harness; report options and rendering remain in swing_report_package.
Run from a clean checkout, with all inputs and outputs outside the repository::

    python3 -m scripts.tour_report_package --request /local/pair.json \
        --out /local/packages/run1 --verify-reproduction

Local request JSON (paths resolve relative to this file, never the checkout)::

    {"schema_version": 1, "clubs": {
      "driver": {"bundle": "driver.npz", "results": "driver.json",
                 "config": "selection.json"},
      "7iron": {"bundle": "7iron.npz", "results": "7iron.json",
                "config": "selection.json"}}}

Each config uses the existing PackageRequest schema (catalog.py); select videos,
phase sheets, report_charts and swing_summary there. No fitting or appearance
changes are performed here. Prepared bundles must come from kinetic matching.
The fixed report timestamp is intentional. Verification builds twice in fresh
folders and compares every declared artifact byte for byte, including manifests;
diagnostic logs are excluded. Failed/blocked/unavailable jobs fail the harness.
Neither this check nor synthetic tests qualify physics, tour provenance or the
key-frame visual acceptance, which remains pending #18346 and local review.
Capture-derived files, manifests, logs and outputs must never be uploaded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any

REPO = Path(__file__).resolve().parents[1]
CLUBS = {"driver": "Driver", "7iron": "7-Iron"}
TIMESTAMP = "2000-01-01T00:00:00Z"


def content_hash(path: Path) -> str:
    """Stream a local file through the standard-library SHA-256 primitive."""
    with path.open("rb") as stream:
        return "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest()


def _git(*args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO), *args], text=True, timeout=30
    ).strip()


def _provenance() -> dict[str, Any]:
    """Require tracked source without local changes, including untracked files."""
    if _git("status", "--porcelain", "--untracked-files=all"):
        raise ValueError("a clean checkout is required for code provenance")
    _git("ls-files", "--error-unmatch", "scripts/tour_report_package.py")
    return {
        "commit": _git("rev-parse", "HEAD"),
        "submodules": _git("submodule", "status"),
        "python": platform.python_version(),
        "platform": platform.platform(),
    }


def _outside(path: Path) -> Path:
    path = path.resolve()
    if path.is_relative_to(REPO):
        raise ValueError("inputs and outputs must stay outside the checkout")
    return path


def _inputs(request: Path) -> dict[str, dict[str, Path]]:
    request = _outside(request)
    data = json.loads(request.read_text(encoding="utf-8"))
    if (
        not isinstance(data, dict)
        or set(data) != {"schema_version", "clubs"}
        or type(data["schema_version"]) is not int
        or data["schema_version"] != 1
        or not isinstance(data["clubs"], dict)
        or set(data["clubs"]) != set(CLUBS)
    ):
        raise ValueError("expected schema_version 1 and driver/7iron clubs")
    result: dict[str, dict[str, Path]] = {}
    for club, files in data["clubs"].items():
        if not isinstance(files, dict) or set(files) != {"bundle", "results", "config"}:
            raise ValueError("each club needs bundle, results and config inputs")
        result[club] = {}
        for kind, raw in files.items():
            if not isinstance(raw, str) or not raw.strip():
                raise ValueError("input paths must be nonempty strings")
            path = _outside(request.parent / raw)
            if not path.is_file():
                raise ValueError(f"missing input for {club}/{kind}")
            result[club][kind] = path
    return result


def _run_package(args: list[str]) -> None:
    env = {
        **os.environ,
        "QT_QPA_PLATFORM": "offscreen",
        "MPLBACKEND": "Agg",
        "MUJOCO_GL": "egl",
        "SDL_VIDEODRIVER": "dummy",
    }
    root = Path(args[args.index("--out") + 1])
    with root.with_suffix(".log").open("w", encoding="utf-8") as log:
        subprocess.run(
            [sys.executable, "-m", "src.tools.swing_report_package", *args],
            cwd=REPO,
            env=env,
            stdout=log,
            stderr=log,
            timeout=86400,
            check=True,
        )


def _artifacts(root: Path) -> dict[str, str]:
    manifest = root / "manifest.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    jobs = data.get("jobs")
    if not isinstance(jobs, list) or not jobs:
        raise ValueError("incomplete package: no jobs")
    paths = {manifest}
    for job in jobs:
        if (
            not isinstance(job, dict)
            or job.get("status") != "done"
            or not job.get("outputs")
        ):
            raise ValueError("incomplete package: every job must be done with outputs")
        for name in job["outputs"]:
            path = (root / name).resolve()
            if not path.is_relative_to(root.resolve()) or not path.is_file():
                raise ValueError("incomplete package: missing or escaping artifact")
            paths.add(path)
    # Include auxiliary frame schedules and individual phase images as well.
    paths.update(p for p in root.rglob("*") if p.is_file() and p.suffix != ".log")
    for path in paths:
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("artifact must remain inside package")
    return {p.relative_to(root).as_posix(): content_hash(p) for p in sorted(paths)}


def build_pair(request: Path, out: Path, *, verify: bool = False) -> dict[str, Any]:
    """Build prepared driver/7-iron packages; publish a manifest only on success.

    Preconditions: clean tracked code, complete local inputs, fresh external
    output folder. Postcondition: all declared outputs exist and every job is
    done; when verify is true, two independent builds have identical hashes.
    Failure leaves local diagnostic files but no pair_manifest.json.
    """
    out = _outside(out)
    if out.exists():
        raise ValueError("output already exists; choose a fresh directory")
    request = _outside(request)
    request_hash = content_hash(request)
    inputs = _inputs(request)
    code = _provenance()
    stamps = {
        club: {
            kind: {"path": str(path), "sha256": content_hash(path)}
            for kind, path in files.items()
        }
        for club, files in inputs.items()
    }
    out.mkdir(parents=True)
    hashes: list[dict[str, Any]] = []
    for repeat in range(2 if verify else 1):
        built = {}
        for club, files in inputs.items():
            root = out / f"build{repeat + 1}" / club
            root.parent.mkdir(exist_ok=True)
            args = [
                arg for kind, path in files.items() for arg in (f"--{kind}", str(path))
            ]
            args += [
                "--out",
                str(root),
                "--swing",
                club,
                "--club",
                CLUBS[club],
                "--timestamp-utc",
                TIMESTAMP,
            ]
            _run_package(args)
            built[club] = _artifacts(root)
        hashes.append(built)
    if verify and hashes[0] != hashes[1]:
        raise ValueError("reproduction mismatch; compare local build1/build2")
    if (
        request_hash != content_hash(request)
        or code != _provenance()
        or any(
            content_hash(path) != stamps[club][kind]["sha256"]
            for club, files in inputs.items()
            for kind, path in files.items()
        )
    ):
        raise ValueError("code or inputs changed during build")
    result = {
        "schema_version": 1,
        "code": code,
        "request": {"path": str(request), "sha256": request_hash},
        "inputs": stamps,
        "report_timestamp_utc": TIMESTAMP,
        "artifacts": hashes[0],
        "reproduction": "byte_identical" if verify else "not_checked",
        "acceptance": "visual_review_pending",
    }
    (out / "pair_manifest.json").write_text(
        json.dumps(result, sort_keys=True, indent=2), encoding="utf-8"
    )
    return result


def main(argv: list[str] | None = None) -> int:
    """Build both club reports and return a nonzero status on failure."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--verify-reproduction", action="store_true")
    args = parser.parse_args(argv)
    try:
        build_pair(args.request, args.out, verify=args.verify_reproduction)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        sys.stderr.write(f"tour_report_package: {exc}\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
