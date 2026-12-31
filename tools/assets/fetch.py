"""WP-3 asset governance for the AAA graphics pipeline (#15829).

Assets under ``ui/assets/`` are governed by ``ui/assets/manifest.json``:
CC0/MIT-only licensing, an HTTPS source URL, and a pinned SHA-256 for every
entry. Heavy assets (glTF, HDRI, ``.blend``, KTX2) live in hash-pinned
release artifacts outside Git; only small light files may use ``git``
storage, capped at 512 KB by :func:`find_size_violations`.

Blender (``bpy``) is never imported here; cinematic export stays isolated
under ``tools/blender/`` (WP-11).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
MAX_ASSET_BYTES = 512 * 1024
ALLOWED_LICENSES = frozenset({"CC0-1.0", "MIT"})
ALLOWED_STORAGE = frozenset({"git", "external"})
HEAVY_SUFFIXES = frozenset({".glb", ".gltf", ".hdr", ".hdri", ".blend", ".ktx2"})
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")

# Served files that predate the manifest, relative to ``ui/public``. This list
# is closed: new heavy assets must be manifest entries with external storage.
# Provenance and CC0 receipt: docs/installation/offline-scene-environment.md.
LEGACY_PUBLIC_ASSETS = {
    "hdr/studio_small_03_1k.hdr": (
        1_686_299,
        "30933d55e45f0795daf49f3cbefbe0e5ebcb821ee04fb0a2818c02ffc3938817",
    ),
}

Fetcher = Callable[[str], bytes]


@dataclass(frozen=True)
class AssetEntry:
    """One manifest row; construction is via :func:`load_manifest` checks."""

    id: str
    path: str
    license: str
    source_url: str
    sha256: str
    size_bytes: int
    storage: str

    @property
    def is_heavy(self) -> bool:
        """Heavy formats ship as release artifacts, never in Git."""
        return Path(self.path).suffix.lower() in HEAVY_SUFFIXES


def sha256_file(path: Path) -> str:
    """Return the SHA-256 hex digest of *path* (must be an existing file)."""
    assert path.is_file(), f"sha256_file needs a file, got {path}"
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _require_str(raw: dict[str, object], key: str, asset: str) -> str:
    value = raw.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"asset {asset}: {key} must be a non-empty string")
    return value


def _parse_entry(raw: object, index: int) -> AssetEntry:
    if not isinstance(raw, dict):
        raise ValueError(f"asset entry {index}: must be an object")
    raw_id = raw.get("id")
    asset: str = raw_id if isinstance(raw_id, str) and raw_id else f"#{index}"
    entry = AssetEntry(
        id=_require_str(raw, "id", asset),
        path=_require_str(raw, "path", asset),
        license=_require_str(raw, "license", asset),
        source_url=_require_str(raw, "source_url", asset),
        sha256=_require_str(raw, "sha256", asset),
        size_bytes=_require_int(raw, "size_bytes", asset),
        storage=_require_str(raw, "storage", asset),
    )
    _validate_entry(entry)
    return entry


def _require_int(raw: dict[str, object], key: str, asset: str) -> int:
    value = raw.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"asset {asset}: {key} must be an integer")
    return value


def _validate_entry(entry: AssetEntry) -> None:
    label = entry.id or "<empty>"
    if not _ID_RE.match(entry.id):
        raise ValueError(f"asset {label}: id must be a slug of [A-Za-z0-9._-]")
    if entry.license not in ALLOWED_LICENSES:
        raise ValueError(f"asset {label}: license {entry.license!r} is not CC0/MIT")
    parsed = urlparse(entry.source_url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError(f"asset {label}: source_url must be an https URL")
    if not _SHA256_RE.match(entry.sha256):
        raise ValueError(f"asset {label}: sha256 must be 64 lowercase hex chars")
    if entry.size_bytes <= 0:
        raise ValueError(f"asset {label}: size_bytes must be positive")
    path = Path(entry.path)
    if (
        not path.parts
        or PurePosixPath(entry.path).as_posix() != entry.path
        or "\\" in entry.path
        or PureWindowsPath(entry.path).drive
        or ":" in entry.path
    ):
        raise ValueError(f"asset {label}: path must be canonical and relative")
    rooted = entry.path[:1] in {"/", "\\"}
    if rooted or path.is_absolute() or ".." in path.parts or path.drive:
        raise ValueError(f"asset {label}: path must stay inside ui/assets")
    if entry.storage not in ALLOWED_STORAGE:
        raise ValueError(
            f"asset {label}: storage must be one of {sorted(ALLOWED_STORAGE)}"
        )
    if entry.is_heavy and entry.storage != "external":
        raise ValueError(f"asset {label}: heavy assets must use external storage")
    if entry.storage == "git" and entry.size_bytes > MAX_ASSET_BYTES:
        raise ValueError(
            f"asset {label}: git-stored assets are capped at 512 KB "
            f"({MAX_ASSET_BYTES} bytes), got {entry.size_bytes}"
        )


def load_manifest(path: Path) -> list[AssetEntry]:
    """Load and validate a manifest; any bad row fails the whole load."""
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"missing or symlinked manifest: {path}")
    data: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("asset manifest: top level must be an object")
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"asset manifest: unsupported schema_version "
            f"{data.get('schema_version')!r}, expected {SCHEMA_VERSION}"
        )
    raw_assets = data.get("assets")
    if not isinstance(raw_assets, list):
        raise ValueError("asset manifest: assets must be a list")
    entries = [_parse_entry(raw, i) for i, raw in enumerate(raw_assets)]
    seen: set[str] = set()
    paths = {"readme.md", "manifest.json"}
    for entry in entries:
        if entry.id in seen:
            raise ValueError(f"asset manifest: duplicate id {entry.id!r}")
        seen.add(entry.id)
        if entry.path.casefold() in paths:
            raise ValueError(f"duplicate or reserved asset path: {entry.path}")
        paths.add(entry.path.casefold())
    return entries


def verify_file(path: Path, entry: AssetEntry) -> bool:
    """True when *path* exists with the pinned size and SHA-256."""
    if not path.is_file() or path.stat().st_size != entry.size_bytes:
        return False
    return sha256_file(path) == entry.sha256


def find_size_violations(root: Path) -> list[Path]:
    """Files under *root* (recursively) over the 512 KB Git limit, sorted."""
    assert root.is_dir(), f"find_size_violations needs a directory, got {root}"
    return sorted(
        p for p in root.rglob("*") if p.is_file() and p.stat().st_size > MAX_ASSET_BYTES
    )


def _default_fetch(url: str) -> bytes:
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError(f"refusing to fetch non-https URL: {url!r}")
    # Bandit B310 is suppressed because the scheme is enforced just above.
    with urllib.request.urlopen(url, timeout=60) as response:  # noqa: S310  # nosec B310
        return response.read()


def fetch_entry(
    entry: AssetEntry,
    dest_dir: Path,
    fetcher: Fetcher | None = None,
) -> Path:
    """Fetch *entry* and write it only after size/SHA-256 verification.

    A mismatch raises before anything is written, so a previously fetched
    good file at the destination is never clobbered by bad bytes.
    """
    _validate_entry(entry)
    dest_dir.mkdir(parents=True, exist_ok=True)
    root = dest_dir.resolve()
    target = dest_dir / entry.path
    # Lexical checks miss symlinks: an existing link at the target or any
    # parent would write outside dest_dir, so validate the resolved path.
    if not target.resolve().is_relative_to(root):
        raise ValueError(f"asset {entry.id}: resolved path escapes {dest_dir}")
    payload = (fetcher or _default_fetch)(entry.source_url)
    if len(payload) != entry.size_bytes:
        raise ValueError(
            f"asset {entry.id}: size mismatch, expected {entry.size_bytes} "
            f"bytes, got {len(payload)}"
        )
    if hashlib.sha256(payload).hexdigest() != entry.sha256:
        raise ValueError(f"asset {entry.id}: sha256 mismatch after fetch")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)
    assert verify_file(target, entry)
    return target


def verify_tree(manifest: Path) -> int:
    """Check both directions so deletions and undeclared additions fail."""
    root = manifest.parent
    entries = load_manifest(manifest)
    expected = {e.path: e for e in entries if e.storage == "git"}
    if root.is_symlink():
        raise ValueError(f"symlinked asset directory: {root}")
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"symlinked asset: {path}")
        if path.is_dir() or path in (manifest, root / "README.md"):
            continue
        entry = expected.pop(path.relative_to(root).as_posix(), None)
        if entry is None:
            raise ValueError(f"unlisted or external asset: {path}")
        if not verify_file(path, entry):
            raise ValueError(f"asset {entry.id}: size or sha256 mismatch")
    if expected:
        raise ValueError(f"missing assets: {sorted(expected)}")
    return len(entries)


def _validate_pins(pins: object) -> dict[str, tuple[int, str]]:
    if not isinstance(pins, dict):
        raise ValueError("invalid legacy pin: pins must be a dict")
    validated: dict[str, tuple[int, str]] = {}
    for name, pin in pins.items():
        if (
            not isinstance(name, str)
            or not name
            or "\\" in name
            or ":" in name
            or PureWindowsPath(name).drive
            or PurePosixPath(name).is_absolute()
            or PurePosixPath(name).as_posix() != name
            or ".." in PurePosixPath(name).parts
            or "." in PurePosixPath(name).parts
        ):
            raise ValueError(f"invalid legacy pin: bad path {name!r}")
        if not isinstance(pin, tuple) or len(pin) != 2:
            raise ValueError(f"invalid legacy pin: bad entry for {name!r}")
        size, digest = pin
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            raise ValueError(f"invalid legacy pin: bad size for {name!r}")
        if not isinstance(digest, str) or not _SHA256_RE.match(digest):
            raise ValueError(f"invalid legacy pin: bad sha256 for {name!r}")
        validated[name] = (size, digest)
    return validated


def verify_public(
    root: Path,
    pins: dict[str, tuple[int, str]] = LEGACY_PUBLIC_ASSETS,
) -> None:
    """Pin legacy served assets and reject any other heavy or oversize file."""
    pins = _validate_pins(pins)
    if not root.is_dir() or root.is_symlink():
        raise ValueError(f"missing or symlinked public directory: {root}")
    missing = set(pins)
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"symlinked public asset: {path}")
        if path.is_dir():
            continue
        name = path.relative_to(root).as_posix()
        if name in pins:
            size, digest = pins[name]
            if path.stat().st_size != size or sha256_file(path) != digest:
                raise ValueError(f"legacy asset {name}: size or sha256 mismatch")
            missing.discard(name)
        elif (
            path.suffix.lower() in HEAVY_SUFFIXES
            or path.stat().st_size > MAX_ASSET_BYTES
        ):
            raise ValueError(f"unregistered heavy public asset: {path}")
    if missing:
        raise ValueError(f"missing legacy assets: {sorted(missing)}")


def _cmd_verify(args: argparse.Namespace) -> int:
    try:
        count = verify_tree(Path(args.manifest))
        if args.public_root:
            verify_public(Path(args.public_root))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        logger.error("manifest invalid: %s", exc)
        return 1
    logger.info("manifest ok: %d asset(s)", count)
    return 0


def _cmd_check_size(args: argparse.Namespace) -> int:
    violations = find_size_violations(Path(args.root))
    for path in violations:
        logger.error("over 512 KB limit: %s (%d bytes)", path, path.stat().st_size)
    return 1 if violations else 0


def _cmd_fetch(args: argparse.Namespace) -> int:
    entries = load_manifest(Path(args.manifest))
    match = [e for e in entries if e.id == args.asset_id]
    if not match:
        logger.error("no asset with id %r in manifest", args.asset_id)
        return 1
    fetch_entry(match[0], Path(args.dest))
    logger.info("fetched %s", args.asset_id)
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry: ``verify``, ``check-size``, and ``fetch`` subcommands."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description="WP-3 asset governance (#15829)")
    sub = parser.add_subparsers(dest="command", required=True)
    verify = sub.add_parser("verify", help="validate a manifest")
    verify.add_argument("--manifest", required=True)
    verify.add_argument("--public-root", help="also check served public files")
    verify.set_defaults(func=_cmd_verify)
    check = sub.add_parser("check-size", help="enforce the 512 KB guard")
    check.add_argument("--root", required=True)
    check.set_defaults(func=_cmd_check_size)
    fetch = sub.add_parser("fetch", help="fetch one pinned asset")
    fetch.add_argument("--manifest", required=True)
    fetch.add_argument("--id", required=True, dest="asset_id")
    fetch.add_argument("--dest", required=True)
    fetch.set_defaults(func=_cmd_fetch)
    args = parser.parse_args(argv)
    func: Callable[[argparse.Namespace], int] = args.func
    return func(args)


if __name__ == "__main__":
    raise SystemExit(main())
