#!/usr/bin/env python3
"""Run rhysd/actionlint on GitHub workflow files (UD-CI / issue #13572 regression)."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

ACTIONLINT_VERSION = "1.7.7"
DOWNLOAD_SCRIPT_URL = (
    "https://raw.githubusercontent.com/rhysd/actionlint/main/"
    "scripts/download-actionlint.bash"
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _default_config() -> Path:
    return _repo_root() / ".github" / "actionlint.yaml"


DOWNLOAD_SCRIPT_ATTEMPTS = 3


def _fetch_download_script() -> bytes:
    """Download the upstream bootstrap script via curl (fixed HTTPS URL only)."""
    result = subprocess.run(
        [
            "curl",
            "-fsSL",
            "--retry",
            "5",
            "--retry-all-errors",
            "--retry-delay",
            "2",
            "--connect-timeout",
            "15",
            "--max-time",
            "60",
            DOWNLOAD_SCRIPT_URL,
        ],
        check=True,
        capture_output=True,
    )
    return result.stdout


def _cached_binary_path() -> Path:
    """Return the shared cache path for the pinned release (``RUNNER_TEMP`` or tmp)."""
    base = Path(os.environ.get("RUNNER_TEMP", tempfile.gettempdir()))
    return base / f"actionlint-{ACTIONLINT_VERSION}"


def _is_usable_binary(candidate: Path) -> bool:
    return candidate.is_file() and candidate.stat().st_size > 0


def _publish_to_cache(downloaded: Path, dest: Path) -> Path:
    """Atomically publish ``downloaded`` at ``dest`` so readers never see a partial copy.

    The first publisher wins: a caller that loses the race (or cannot replace
    the destination while another process holds it open, which Windows
    reports as ``PermissionError``) reuses the already-published binary.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    staging = dest.with_name(f".{dest.name}.{uuid.uuid4().hex}.tmp")
    try:
        shutil.copy2(downloaded, staging)
        staging.chmod(0o755)
        last_error: PermissionError | None = None
        for attempt in range(5):
            if _is_usable_binary(dest):
                return dest
            try:
                os.replace(staging, dest)
                last_error = None
                break
            except PermissionError as exc:
                last_error = exc
                if _is_usable_binary(dest):
                    return dest
                time.sleep(0.05 * (attempt + 1))
        if last_error is not None:
            raise last_error
    finally:
        staging.unlink(missing_ok=True)
    if not _is_usable_binary(dest):
        raise RuntimeError("actionlint download completed but binary is missing")
    return dest


def resolve_actionlint_binary(root: Path | None = None) -> Path:
    """Return an actionlint executable path, downloading a pinned release if needed.

    Parallel callers (for example pytest-xdist workers sharing one checkout)
    must never download into the same target: concurrent extraction into a
    shared ``root/actionlint`` corrupts the tarball mid-read. Each download
    therefore runs in its own temporary directory, and the finished binary is
    published to the cache with an atomic replace. A previously published
    cache entry is reused without re-downloading.
    """
    root = root or _repo_root()
    env_path = os.environ.get("ACTIONLINT_PATH")
    if env_path:
        candidate = Path(env_path)
        if not candidate.is_file():
            raise FileNotFoundError(f"ACTIONLINT_PATH does not exist: {candidate}")
        return candidate

    cached = _cached_binary_path()
    if _is_usable_binary(cached):
        return cached

    for name in ("actionlint", "./actionlint"):
        found = shutil.which(name)
        if found:
            return Path(found)
        local = root / name.lstrip("./")
        if local.is_file():
            return local

    script_body = _fetch_download_script()
    with tempfile.NamedTemporaryFile(mode="wb", suffix=".bash", delete=False) as tmp:
        tmp.write(script_body)
        script_path = Path(tmp.name)
    try:
        for attempt in range(1, DOWNLOAD_SCRIPT_ATTEMPTS + 1):
            if _is_usable_binary(cached):
                return cached
            try:
                with tempfile.TemporaryDirectory(
                    prefix="actionlint-download-"
                ) as dl_dir:
                    dl_root = Path(dl_dir)
                    subprocess.run(
                        ["bash", str(script_path), ACTIONLINT_VERSION],
                        cwd=dl_root,
                        check=True,
                    )
                    downloaded = dl_root / "actionlint"
                    if not _is_usable_binary(downloaded):
                        raise RuntimeError(
                            "actionlint download completed but binary is missing"
                        )
                    return _publish_to_cache(downloaded, cached)
            except subprocess.CalledProcessError:
                if attempt >= DOWNLOAD_SCRIPT_ATTEMPTS:
                    raise
                time.sleep(float(attempt))
    finally:
        script_path.unlink(missing_ok=True)
    raise RuntimeError("actionlint download did not produce a usable binary")


def run_actionlint(
    paths: list[Path],
    *,
    config: Path | None = None,
    root: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run actionlint on ``paths``; raises ``ValueError`` when ``paths`` is empty."""
    if not paths:
        raise ValueError("paths must not be empty")

    root = root or _repo_root()
    config = config or _default_config()
    if not config.is_file():
        raise FileNotFoundError(f"actionlint config not found: {config}")

    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "workflow file(s) not found: " + ", ".join(str(p) for p in missing)
        )

    binary = resolve_actionlint_binary(root)
    cmd = [str(binary), f"-config-file={config}", *[str(p) for p in paths]]
    return subprocess.run(
        cmd,
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
    )


def main(argv: list[str] | None = None) -> int:
    """Run actionlint over workflow files and return its exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths",
        nargs="+",
        type=Path,
        help="Workflow YAML files to lint",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="actionlint config file (default: .github/actionlint.yaml)",
    )
    args = parser.parse_args(argv)

    try:
        result = run_actionlint(args.paths, config=args.config)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(exc, file=sys.stderr)
        return 2

    if result.stdout:
        sys.stdout.write(result.stdout)
    if result.stderr:
        sys.stderr.write(result.stderr)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
