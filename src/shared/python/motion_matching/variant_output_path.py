"""Output-path confinement and base identity for canonical-anchor variants (#18181).

Resolves variant output paths, refuses anchor overlap and root escapes, and names
the base that a sealed relative ``output_path`` is measured from.
"""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path, PurePosixPath

CANONICAL_ANCHOR_RELPATH = Path(
    "docs/development/full_body_models/evidence/trunk_visuals/driver_v2_bundle.npz"
)
_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")
_DRIVE_ABS_RE = re.compile(r"^[A-Za-z]:[/\\]")
_WINDOWS_RESERVED_RE = re.compile(
    r"^(?:CON|PRN|AUX|NUL|COM[0-9\u00b9\u00b2\u00b3]|LPT[0-9\u00b9\u00b2\u00b3])$",
    re.IGNORECASE,
)
REPO_ROOT = Path(__file__).resolve().parents[4]


class CanonicalAnchorError(ValueError):
    """Fail-closed error for anchor, swing-event, or tolerance violations."""


class AnchorOverwriteError(CanonicalAnchorError):
    """Raised when a variant path targets or aliases the canonical anchor."""


def require(
    cond: bool, msg: str, err: type[CanonicalAnchorError] = CanonicalAnchorError
) -> None:
    """Raise ``err`` with ``msg`` unless the precondition holds."""
    if not bool(cond):
        raise err(msg)


def resolve_anchor_path(path: Path | str | None = None) -> Path:
    """Return the given anchor bundle path, or the tracked canonical one."""
    if path is None:
        return REPO_ROOT / CANONICAL_ANCHOR_RELPATH
    require(isinstance(path, (Path, str)), "anchor_path must be Path or str")
    raw = str(path)
    require(bool(raw.strip()) and "\x00" not in raw, "anchor_path invalid")
    return Path(raw)


def resolve_output_base(allowed_root: Path | str | None) -> Path:
    """Return the absolute base for relative output paths (default: repo root)."""
    if allowed_root is None:
        return REPO_ROOT.resolve()
    require(isinstance(allowed_root, (Path, str)), "allowed_root must be Path or str")
    raw = str(allowed_root)
    require(bool(raw.strip()) and "\x00" not in raw, "allowed_root invalid")
    try:
        return Path(raw).resolve()
    except (OSError, ValueError, RuntimeError) as exc:
        raise CanonicalAnchorError(f"invalid allowed_root: {exc}") from exc


def output_base_id(allowed_root: Path | str | None) -> str:
    """Name the active output base without disclosing an absolute host path.

    A base inside the repository is ``repo:<posix relative path>`` (``repo:.`` for
    the root) and is identical on every checkout. A base outside it has no shared
    name, so it is ``external-sha256:<digest of the resolved path>``: such a receipt
    verifies only against the same directory path.
    """
    base = resolve_output_base(allowed_root)
    repo_root = resolve_output_base(None)
    if base.is_relative_to(repo_root):
        return f"repo:{base.relative_to(repo_root).as_posix()}"
    digest = hashlib.sha256(os.fsencode(base.as_posix())).hexdigest()
    return f"external-sha256:{digest}"


def seal_output_path(resolved_path: Path, allowed_root: Path | str | None) -> str:
    """Return the path relative to its base, or absolute when it lies outside."""
    base = resolve_output_base(allowed_root)
    if resolved_path.is_relative_to(base):
        return resolved_path.relative_to(base).as_posix()
    return str(resolved_path)


def _check_raw_output_path_syntax(raw: str) -> None:
    """Reject NUL bytes, UNC/device prefixes, traversal, ADS, and reserved device names."""
    require(bool(raw.strip()), "output_path required")
    require("\x00" not in raw, "output_path must not contain NUL bytes")
    require(
        not raw.startswith(("\\\\", "//")),
        "output_path must not use UNC or Windows device prefixes",
    )
    if _DRIVE_PREFIX_RE.match(raw):
        require(
            os.name == "nt" and bool(_DRIVE_ABS_RE.match(raw)),
            "output_path drive prefix rejected",
        )
        rest = raw[2:]
    else:
        rest = raw
    require(":" not in rest, "output_path must not contain colons or NTFS ADS")
    posix_parts = PurePosixPath(rest.replace("\\", "/")).parts
    require(".." not in posix_parts, "output_path must not contain '..' traversal")
    for part in posix_parts:
        if part in ("", "/"):
            continue
        stem = part.rstrip(" .").split(".", 1)[0]
        require(
            not _WINDOWS_RESERVED_RE.match(stem),
            f"output_path contains reserved Windows device name: {part!r}",
        )


def _check_no_symlink_escape(candidate: Path, boundary: Path | None) -> None:
    """Reject symlinks that escape the boundary or their containing parent."""
    try:
        resolved_candidate = candidate.resolve()
        if boundary is not None:
            resolved_boundary = boundary.resolve()
            require(
                resolved_candidate.is_relative_to(resolved_boundary)
                and resolved_candidate != resolved_boundary,
                f"output_path escapes allowed root: {resolved_boundary}",
            )
            return
        probe = candidate
        while True:
            if probe.is_symlink():
                target = probe.resolve()
                parent_resolved = probe.parent.resolve()
                require(
                    target.is_relative_to(parent_resolved),
                    f"output_path symlink escapes directory: {probe}",
                )
            if probe.parent == probe:
                break
            probe = probe.parent
    except CanonicalAnchorError:
        raise
    except (OSError, ValueError) as exc:
        raise CanonicalAnchorError(f"invalid output_path: {exc}") from exc


def validate_variant_output_path(
    output_path: Path | str,
    anchor_path: Path | str | None = None,
    *,
    allowed_root: Path | str | None = None,
) -> Path:
    """Resolve and confine a variant output path, refusing anchor overlap or escapes."""
    require(isinstance(output_path, (Path, str)), "output_path must be Path or str")
    raw = str(output_path)
    _check_raw_output_path_syntax(raw)
    try:
        raw_path = Path(raw)
        anchor = resolve_anchor_path(anchor_path).resolve()
        boundary: Path | None = None
        if allowed_root is not None:
            boundary = resolve_output_base(allowed_root)
            candidate = raw_path if raw_path.is_absolute() else boundary / raw_path
        elif not raw_path.is_absolute():
            boundary = resolve_output_base(None)
            candidate = boundary / raw_path
        else:
            candidate = raw_path
            repo_root = resolve_output_base(None)
            if raw_path.is_relative_to(repo_root):
                boundary = repo_root
        out = candidate.resolve()
    except CanonicalAnchorError:
        raise
    except (OSError, ValueError) as exc:
        raise CanonicalAnchorError(f"invalid output_path: {exc}") from exc

    if out == anchor or out.is_relative_to(anchor) or anchor.is_relative_to(out):
        raise AnchorOverwriteError(
            f"variant output path overlaps or aliases canonical anchor: {anchor}"
        )
    _check_no_symlink_escape(candidate, boundary)
    return out
