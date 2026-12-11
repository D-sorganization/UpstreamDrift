"""EULA leak scanners for the NYCU GolfPose dataset (#16431).

The NYCU GolfPose release is accepted under a EULA that forbids
redistribution, so no capture, annotation or derived payload may enter this
repository. Two scanners run over a path list:

* :func:`scan_paths` -- a GolfPose identity token in the path plus a
  protected suffix.
* :func:`scan_payloads` -- magic-byte detection of a protected container even
  when the suffix was renamed.

Identity scoping keeps the gate free of false positives on the repository's
legitimate media and mocap assets (``.mp4``, ``.c3d``, ``.npz``, ...).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

GOLFPOSE_EULA_DATASET: Final = "NYCU GolfPose"
IDENTITY_TOKENS: Final[tuple[str, ...]] = (
    "golfpose",
    "golf_pose",
    "nycu_golf",
    "nycu-golf",
)
PROTECTED_SUFFIXES: Final[frozenset[str]] = frozenset(
    {
        ".avi",
        ".bvh",
        ".c3d",
        ".fbx",
        ".h5",
        ".hdf5",
        ".mat",
        ".m4v",
        ".mkv",
        ".mov",
        ".mp4",
        ".npy",
        ".npz",
        ".pkl",
        ".pickle",
        ".tar",
        ".webm",
        ".zip",
        ".7z",
    }
)
REPO_ROOT: Final = Path(__file__).resolve().parents[4]
_MAGIC_PREFIXES: Final[tuple[tuple[bytes, str], ...]] = (
    (b"\x89HDF\r\n\x1a\n", "HDF5"),
    (b"\x93NUMPY", "NumPy array"),
    (b"MATLAB 5.0 MAT-file", "MATLAB"),
    (b"PK\x03\x04", "ZIP archive"),
    (b"\x1f\x8b", "gzip archive"),
    (b"\x80\x02", "pickle"),
    (b"\x80\x04", "pickle"),
    (b"\x80\x05", "pickle"),
)
_MP4_FTYP_OFFSET: Final = 4
_MP4_FTYP: Final = b"ftyp"
_HEAD_BYTES: Final = max(32, max(len(prefix) for prefix, _ in _MAGIC_PREFIXES))


@dataclass(frozen=True)
class EulaLeak:
    """One EULA-protected GolfPose artifact found in the repository."""

    path: str
    reason: str

    def __str__(self) -> str:
        return f"{self.path}: {self.reason}"


def _normalized(path: str | Path) -> str:
    return str(path).replace("\\", "/").lower()


def _has_identity_token(path: str | Path) -> bool:
    normalized = _normalized(path)
    return any(token in normalized for token in IDENTITY_TOKENS)


def _payload_format(head: bytes) -> str | None:
    if head[_MP4_FTYP_OFFSET : _MP4_FTYP_OFFSET + len(_MP4_FTYP)] == _MP4_FTYP:
        return "MP4 video"
    for prefix, label in _MAGIC_PREFIXES:
        if head.startswith(prefix):
            return label
    return None


def scan_paths(paths: Iterable[str | Path]) -> tuple[EulaLeak, ...]:
    """Return GolfPose-named paths carrying a protected dataset suffix."""
    leaks: list[EulaLeak] = []
    for path in paths:
        if not _has_identity_token(path):
            continue
        suffix = Path(_normalized(path)).suffix
        if suffix in PROTECTED_SUFFIXES:
            leaks.append(EulaLeak(str(path), f"protected GolfPose {suffix} payload"))
    return tuple(leaks)


def scan_payloads(
    paths: Iterable[str | Path], root: Path = REPO_ROOT
) -> tuple[EulaLeak, ...]:
    """Return GolfPose-named files whose magic bytes are a protected container."""
    leaks: list[EulaLeak] = []
    for path in paths:
        if not _has_identity_token(path):
            continue
        target = Path(root) / path
        if not target.is_file():
            continue
        with target.open("rb") as handle:
            head = handle.read(_HEAD_BYTES)
        payload_format = _payload_format(head)
        if payload_format is not None:
            leaks.append(
                EulaLeak(str(path), f"protected GolfPose payload ({payload_format})")
            )
    return tuple(leaks)


def find_eula_leaks(
    paths: Iterable[str | Path], root: Path = REPO_ROOT
) -> tuple[EulaLeak, ...]:
    """Run both scanners and return every leak, path-scan findings first."""
    path_list = tuple(paths)
    return scan_paths(path_list) + scan_payloads(path_list, root)


def _changed_paths() -> list[str]:
    result = subprocess.run(
        ["git", "diff", "--name-only", "--diff-filter=d", "origin/main...HEAD"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(detail or f"git diff failed with {result.returncode}")
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def _emit(message: str, *, error: bool = False) -> None:
    stream = sys.stderr if error else sys.stdout
    stream.write(f"{message}\n")


def main(argv: Sequence[str] | None = None) -> int:
    """Return 1 on a leak, 2 on a scan error, else 0."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", help="Paths to scan (default: changed)")
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)
    try:
        paths = args.paths or _changed_paths()
    except RuntimeError as exc:
        _emit(f"GolfPose EULA scan error: {exc}", error=True)
        return 2
    leaks = find_eula_leaks(paths, args.root)
    if leaks:
        _emit(f"{GOLFPOSE_EULA_DATASET} EULA leak(s):")
        for leak in leaks:
            _emit(f"  {leak}")
        return 1
    _emit(f"{GOLFPOSE_EULA_DATASET} EULA scan clean ({len(paths)} path(s) checked).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
