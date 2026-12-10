"""SHA-256-pinned asset manifest for reproducible showcase runs (#16466)."""

from __future__ import annotations

import hashlib
from pathlib import Path


class ManifestPinError(RuntimeError):
    """A pinned asset is missing or its bytes no longer match the pin."""


def _pinned_digest(root: Path, relpath: str) -> str:
    rel = Path(relpath)
    if rel.is_absolute() or ".." in rel.parts:
        raise ManifestPinError(f"manifest path must stay inside root: {relpath!r}")
    target = root / rel
    if not target.is_file():
        raise ManifestPinError(f"pinned asset missing: {relpath}")
    return hashlib.sha256(target.read_bytes()).hexdigest()


def build_manifest(root: Path, relpaths: tuple[str, ...]) -> dict[str, str]:
    """Pin each asset under ``root`` to its SHA-256; missing files hard-fail."""
    if not relpaths or len(set(relpaths)) != len(relpaths):
        raise ManifestPinError("manifest needs at least one asset, without repeats")
    return {Path(r).as_posix(): _pinned_digest(root, r) for r in relpaths}


def verify_manifest(root: Path, manifest: dict[str, str]) -> None:
    """Fail closed unless every pin matches the bytes on disk right now."""
    if not manifest:
        raise ManifestPinError("manifest must pin at least one asset")
    for relpath, digest in manifest.items():
        actual = _pinned_digest(root, relpath)
        if actual != digest:
            raise ManifestPinError(
                f"SHA-256 mismatch for {relpath}: pinned {digest}, on disk {actual}"
            )
