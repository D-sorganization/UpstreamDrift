"""EULA and private-capture leak scanners (#16431, #17412).

The NYCU GolfPose release is accepted under a EULA that forbids
redistribution, so no capture, annotation or derived payload may enter this
repository. Two scanners run over a path list:

* :func:`scan_paths` -- a GolfPose identity token in the path plus a
  protected suffix anywhere in the file name (compound suffixes included),
  or a raw private-capture suffix (``.rw3``) under any name at all.
* :func:`scan_payloads` -- magic-byte detection of a protected container that
  is either GolfPose-named or disguised behind an extension that does not
  declare its container (for example HDF5 bytes in ``.bin``). Containers
  behind their declared extension (``.npz``/``.slx``/``.docx`` for ZIP,
  ``.h5`` for HDF5, ``.mp4`` for MP4, ...) are the repository's legitimate
  media and are not flagged.

Identity scoping still applies to the path scan, so the repository's
legitimate GolfPose-free media names are not flagged by name alone.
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
        ".gz",
        ".bz2",
        ".xz",
        ".tgz",
        ".tbz2",
        ".txz",
    }
)
# Raw proprietary captures: private under every name, so no identity token is
# needed. Tests must synthesize fixtures at run time instead of committing one.
PRIVATE_CAPTURE_SUFFIXES: Final[frozenset[str]] = frozenset({".rw3"})
REPO_ROOT: Final = Path(__file__).resolve().parents[4]
_MAGIC_PREFIXES: Final[tuple[tuple[bytes, str], ...]] = (
    (b"\x89HDF\r\n\x1a\n", "HDF5"),
    (b"\x93NUMPY", "NumPy array"),
    (b"MATLAB 5.0 MAT-file", "MATLAB"),
    (b"PK\x03\x04", "ZIP archive"),
    (b"\x1f\x8b", "gzip archive"),
    (b"BZh", "bzip2 archive"),
    (b"\xfd7zXZ\x00", "xz archive"),
    (b"7z\xbc\xaf'\x1c", "7z archive"),
    (b"\x1a\x45\xdf\xa3", "Matroska (MKV/WebM) video"),
    (b"version https://git-lfs.github.com/spec/v1", "Git LFS pointer"),
    (b"\x80\x02", "pickle"),
    (b"\x80\x03", "pickle"),
    (b"\x80\x04", "pickle"),
    (b"\x80\x05", "pickle"),
)
# Extensions that legitimately declare each detected container. A container
# behind one of these is repository media, not a renamed EULA payload.
_DECLARED_EXTENSIONS: Final[dict[str, frozenset[str]]] = {
    "HDF5": frozenset({".h5", ".hdf5", ".he5", ".hdf", ".nc", ".nc4", ".mat"}),
    "NumPy array": frozenset({".npy"}),
    "MATLAB": frozenset({".mat", ".fig"}),
    "ZIP archive": frozenset(
        {
            ".zip",
            ".npz",
            ".slx",
            ".docx",
            ".pptx",
            ".xlsx",
            ".whl",
            ".jar",
            ".egg",
            ".apk",
            ".epub",
            ".kmz",
            ".odt",
            ".ods",
            ".odp",
            ".vsix",
            ".nupkg",
            ".pt",
            ".pth",
        }
    ),
    "gzip archive": frozenset({".gz", ".tgz", ".svgz"}),
    "bzip2 archive": frozenset({".bz2", ".tbz2", ".tbz"}),
    "xz archive": frozenset({".xz", ".txz"}),
    "7z archive": frozenset({".7z"}),
    "Matroska (MKV/WebM) video": frozenset({".mkv", ".webm"}),
    # A Git LFS pointer stands in for the real file and keeps its name, so its
    # extension cannot be "disguised"; only a GolfPose identity token flags it.
    "Git LFS pointer": frozenset(),
    "pickle": frozenset({".pkl", ".pickle", ".pt", ".pth", ".joblib", ".sav"}),
    "MP4 video": frozenset(
        {".mp4", ".m4v", ".m4a", ".mov", ".3gp", ".3g2", ".heic", ".heif", ".avif"}
    ),
    "AVI video": frozenset({".avi"}),
    "tar archive": frozenset({".tar"}),
}
_MP4_FTYP_OFFSET: Final = 4
_MP4_FTYP: Final = b"ftyp"
_RIFF: Final = b"RIFF"
_AVI: Final = b"AVI "
_AVI_OFFSET: Final = 8
_TAR_MAGIC: Final = b"ustar"
_TAR_MAGIC_OFFSET: Final = 257
_TAR_MAGIC_END: Final = _TAR_MAGIC_OFFSET + len(_TAR_MAGIC)
_HEAD_BYTES: Final = max(
    _TAR_MAGIC_END, 32, max(len(prefix) for prefix, _ in _MAGIC_PREFIXES)
)


@dataclass(frozen=True)
class EulaLeak:
    """One EULA-protected or private-capture artifact found in the repository."""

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
    if (
        head[: len(_RIFF)] == _RIFF
        and head[_AVI_OFFSET : _AVI_OFFSET + len(_AVI)] == _AVI
    ):
        return "AVI video"
    if head[_TAR_MAGIC_OFFSET:_TAR_MAGIC_END] == _TAR_MAGIC:
        return "tar archive"
    for prefix, label in _MAGIC_PREFIXES:
        if head.startswith(prefix):
            return label
    return None


def _payload_is_disguised(path: str | Path, payload_format: str) -> bool:
    """Return True when the extension does not declare the detected container.

    Fail-closed: a container missing from :data:`_DECLARED_EXTENSIONS` counts
    as disguised. An empty declared set is extension-agnostic (Git LFS
    pointer) and is never disguised.
    """
    declared = _DECLARED_EXTENSIONS.get(payload_format)
    if declared is None:
        return True
    if not declared:
        return False
    return Path(_normalized(path)).suffix not in declared


def _suffixes_in_name(path: str | Path, suffixes: frozenset[str]) -> tuple[str, ...]:
    """Return every component of the file name found in ``suffixes``, in order."""
    name = Path(_normalized(path)).name
    parts = name.split(".")
    return tuple(f".{part}" for part in parts[1:] if f".{part}" in suffixes)


def scan_paths(paths: Iterable[str | Path]) -> tuple[EulaLeak, ...]:
    """Return private captures and GolfPose-named protected dataset paths."""
    leaks: list[EulaLeak] = []
    for path in paths:
        private = _suffixes_in_name(path, PRIVATE_CAPTURE_SUFFIXES)
        if private:
            leaks.append(EulaLeak(str(path), f"private {private[0]} raw capture"))
            continue
        if not _has_identity_token(path):
            continue
        suffixes = _suffixes_in_name(path, PROTECTED_SUFFIXES)
        if suffixes:
            leaks.append(
                EulaLeak(str(path), f"protected GolfPose {'/'.join(suffixes)} payload")
            )
    return tuple(leaks)


def scan_payloads(
    paths: Iterable[str | Path], root: Path = REPO_ROOT
) -> tuple[EulaLeak, ...]:
    """Return files whose magic bytes are a protected container.

    A payload is a leak when its path carries a GolfPose identity token or
    when its extension does not declare the detected container, so a renamed
    payload that shed every GolfPose name is still caught.
    """
    leaks: list[EulaLeak] = []
    for path in paths:
        target = Path(root) / path
        if not target.is_file():
            continue
        with target.open("rb") as handle:
            head = handle.read(_HEAD_BYTES)
        payload_format = _payload_format(head)
        if payload_format is None:
            continue
        if _has_identity_token(path) or _payload_is_disguised(path, payload_format):
            leaks.append(EulaLeak(str(path), f"protected payload ({payload_format})"))
    return tuple(leaks)


def find_eula_leaks(
    paths: Iterable[str | Path], root: Path = REPO_ROOT
) -> tuple[EulaLeak, ...]:
    """Run both scanners and return every leak, path-scan findings first."""
    path_list = tuple(paths)
    return scan_paths(path_list) + scan_payloads(path_list, root)


def _git_text(args: Sequence[str]) -> str:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        raise RuntimeError(f"git {' '.join(args)} could not run: {exc}") from exc
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(detail or f"git {' '.join(args)} failed")
    return result.stdout


def _changed_paths(base_ref: str = "origin/main") -> list[str]:
    """Return paths changed between the merge base of ``base_ref`` and HEAD.

    Fail-closed: a blank or unresolvable base ref, a missing merge base, or
    any git failure raises :class:`RuntimeError` instead of returning an
    empty (vacuously clean) path list.
    """
    base = base_ref.strip()
    if not base:
        raise RuntimeError("base ref must be a non-empty ref (fail-closed)")
    try:
        base_sha = _git_text(
            ["rev-parse", "--verify", "--quiet", f"{base}^{{commit}}"]
        ).strip()
    except RuntimeError as exc:
        raise RuntimeError(
            f"base ref {base!r} is not resolvable; refusing to scan an "
            f"unknown diff (fail-closed): {exc}"
        ) from exc
    if not base_sha:
        raise RuntimeError(f"base ref {base!r} is not resolvable (fail-closed)")
    try:
        merge_base = _git_text(["merge-base", base_sha, "HEAD"]).strip()
    except RuntimeError as exc:
        raise RuntimeError(
            f"no merge base between base ref {base!r} and HEAD (fail-closed): {exc}"
        ) from exc
    if not merge_base:
        raise RuntimeError(
            f"no merge base between base ref {base!r} and HEAD (fail-closed)"
        )
    stdout = _git_text(["diff", "--name-only", "--diff-filter=d", merge_base, "HEAD"])
    return [line.strip() for line in stdout.splitlines() if line.strip()]


def _emit(message: str, *, error: bool = False) -> None:
    stream = sys.stderr if error else sys.stdout
    stream.write(f"{message}\n")


def main(argv: Sequence[str] | None = None) -> int:
    """Return 1 on a leak, 2 on a scan error, else 0."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", help="Paths to scan (default: changed)")
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    parser.add_argument(
        "--base",
        default="origin/main",
        help="Base ref for the changed-paths diff (default: origin/main)",
    )
    args = parser.parse_args(argv)
    try:
        paths = args.paths or _changed_paths(args.base)
    except RuntimeError as exc:
        _emit(f"GolfPose EULA scan error: {exc}", error=True)
        return 2
    leaks = find_eula_leaks(paths, args.root)
    if leaks:
        _emit(f"{GOLFPOSE_EULA_DATASET} EULA leak(s) or private capture(s):")
        for leak in leaks:
            _emit(f"  {leak}")
        return 1
    _emit(f"{GOLFPOSE_EULA_DATASET} EULA scan clean ({len(paths)} path(s) checked).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
