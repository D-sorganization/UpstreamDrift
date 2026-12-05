#!/usr/bin/env python3
"""Publish reviewed bundles from a clean checkout at exact fetched origin/main."""

from __future__ import annotations

import argparse
import ctypes
import errno
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile
from typing import Any

PLAYERS: tuple[str, ...] = ()
EXPECTED_PLAYERS = (
    "mac_ogrady",
    "rory_mcilroy",
    "jon_rahm",
    "dustin_johnson",
    "sergio_garcia",
    "tom_watson",
    "greg_norman_1986",
    "moe_norman",
    "george_knudson",
    "john_schlee",
    "johnny_miller",
    "lee_trevino",
)
MODES = ("sized_candidate", "appearance_only")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_COMMIT = re.compile(r"^[0-9a-f]{40}$")


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()


def require_exact_main(repo: Path) -> str:
    """Fetch main, require a clean worktree and return its exact commit."""
    repo = Path(repo).resolve(strict=True)
    _git(repo, "fetch", "origin", "main")
    if _git(repo, "status", "--porcelain", "--untracked-files=all"):
        raise ValueError("Final delivery requires a clean working tree")
    head = _git(repo, "rev-parse", "HEAD")
    remote = _git(repo, "rev-parse", "origin/main")
    if not _COMMIT.fullmatch(head) or head != remote:
        raise ValueError("HEAD does not match freshly fetched origin/main")
    return head


def catalog_profiles(repo: Path) -> dict[str, dict[str, Any]]:
    """Load all twelve delivery profiles from this checkout's catalog."""
    repo = _prepare_checkout(repo)
    from src.shared.python.model_appearance.player_models import (
        player_ids,
        player_profile,
    )

    if not set(EXPECTED_PLAYERS).issubset(set(player_ids())):
        raise ValueError("Catalog is missing a required delivery profile")
    return {player: player_profile(player) for player in PLAYERS}


def _recorded_module_paths(module: object) -> tuple[object, ...]:
    """Return the file and package paths recorded on ``module``.

    A namespace ``__path__`` recomputes itself from ``sys.modules[parent]``
    on every iteration. After that parent has been removed, iteration raises
    ``KeyError`` (#16268). The path stored at import time is what the checkout
    gate must judge.

    Postcondition: the result does not require the parent module to still be
    cached.
    """
    file_path = getattr(module, "__file__", None)
    search_path = getattr(module, "__path__", None)
    if search_path is None:
        return (file_path,)
    if type(search_path).__name__ == "_NamespacePath":
        return (file_path, *search_path._path)
    return (file_path, *search_path)


def _module_outside_checkout(module: object, repo: Path) -> bool:
    """True when any recorded path for ``module`` resolves outside ``repo``.

    Precondition: ``repo`` is an absolute path.
    """
    return any(
        path and not Path(path).resolve().is_relative_to(repo)
        for path in _recorded_module_paths(module)
    )


def _prepare_checkout(repo: Path) -> Path:
    repo = Path(repo).resolve(strict=True)
    if not Path(__file__).resolve().is_relative_to(repo):
        raise ValueError("Gate script is outside the verified checkout")
    for name, module in sys.modules.items():
        if name.partition(".")[0] in {"src", "scripts"} and _module_outside_checkout(
            module, repo
        ):
            raise ValueError(f"Cached project module is outside checkout: {name}")
    sys.path[:0] = [str(repo), str(repo / "src"), str(repo / "vendor/ud-tools/src")]
    return repo


def _load_runner(repo: Path):
    repo = _prepare_checkout(repo)
    from scripts import prepare_golfer_delivery as runner

    _prepare_checkout(repo)
    global PLAYERS
    PLAYERS = tuple(runner.PLAYERS)
    if PLAYERS != EXPECTED_PLAYERS:
        raise ValueError("Exporter roster differs from the required twelve golfers")
    return runner


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def _require_digest_roster(roster: tuple[str, ...]) -> tuple[str, ...]:
    """Require the runner-loaded, exact, nonempty twelve-player roster."""
    if not PLAYERS or PLAYERS != EXPECTED_PLAYERS or tuple(roster) != EXPECTED_PLAYERS:
        raise ValueError("Digest requires the complete twelve-player roster")
    return roster


def reviewed_bundle_digest(
    root: Path,
    profiles: dict[str, dict[str, Any]],
    source_commit: str,
    roster: tuple[str, ...],
    catalog_bytes: bytes,
    manifest_bytes: bytes,
) -> str:
    """Hash exact catalog, profile and bundle bytes for every roster mode."""
    roster = _require_digest_roster(roster)
    if set(profiles) != set(roster) or not _COMMIT.fullmatch(source_commit):
        raise ValueError(
            "Reviewed digest requires all twelve profiles and a full commit"
        )
    if not catalog_bytes:
        raise ValueError("Reviewed digest requires exact catalog bytes")
    rows = [_digest_row(root, p, m, profiles[p]) for p in roster for m in MODES]
    inventory = _verified_inventory(root, manifest_bytes)
    return hashlib.sha256(
        _canonical(
            {
                "source_commit": source_commit,
                "roster": roster,
                "catalog_sha256": hashlib.sha256(catalog_bytes).hexdigest(),
                "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                "rows": rows,
                "inventory": inventory,
            }
        )
    ).hexdigest()


def _digest_row(root: Path, player: str, mode: str, profile: dict[str, Any]):
    root = Path(root).resolve(strict=True)
    folder = root / "models" / mode / player
    names = ("model.appearance.json", "model.visual.json", "receipt.json", "model.xml")
    paths = {n: folder / n for n in names}
    parents = (root / "models", root / "models" / mode, folder)
    if any(p.is_symlink() for p in (*parents, *paths.values())) or any(
        not p.is_file() for p in paths.values()
    ):
        raise ValueError(f"missing reviewed bundle member: {folder}")
    receipt = json.loads(paths["receipt.json"].read_text(encoding="utf-8"))
    if receipt.get("player") != player or receipt.get("mode") != mode:
        raise ValueError(f"source receipt identity mismatch: {player}/{mode}")
    return {
        "player_id": player,
        "mode": mode,
        "catalog_profile_sha256": hashlib.sha256(_canonical(profile)).hexdigest(),
        "files": {
            n: hashlib.sha256(_read_regular(p)).hexdigest() for n, p in paths.items()
        },
    }


def _read_regular(path: Path) -> bytes:
    """Read one regular file without following a final-component symlink."""
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode):
        raise ValueError(f"not a regular bundle file: {path}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags)
    try:
        opened = os.fstat(descriptor)
        if not stat.S_ISREG(opened.st_mode) or (opened.st_dev, opened.st_ino) != (
            before.st_dev,
            before.st_ino,
        ):
            raise ValueError(f"not a regular bundle file: {path}")
        with os.fdopen(descriptor, "rb", closefd=False) as source:
            return source.read()
    finally:
        os.close(descriptor)


def _current_uid() -> int | None:
    """Return the active uid, or None where the platform models no ownership."""
    getuid = getattr(os, "getuid", None)
    return None if getuid is None else getuid()


def _require_private_scratch_root(mode: int, uid: int, current_uid: int | None) -> None:
    """Reject a scratch tree another local principal could rewrite.

    Applied only where the mode bits gate access. ``current_uid`` is None on a
    platform with no POSIX ownership, where ``st_mode`` is synthesised from the
    DOS read-only attribute: every directory reports ``0o777`` and
    ``Path.chmod`` cannot clear the group/world write bits, so testing them
    would reject every such export while protecting nothing. The regular-file
    checks and inventory hashes still bind the exact reviewed bytes.
    """
    if current_uid is None:
        return
    if uid != current_uid or mode & 0o022:
        raise ValueError("Scratch directory must be owned and not group/world writable")


def _verified_inventory(root: Path, manifest_bytes: bytes) -> list[tuple[str, str]]:
    """Hash the exact scratch tree, including its manifest and receipt indexes."""
    root = Path(root).resolve(strict=True)
    root_stat = root.stat()
    _require_private_scratch_root(root_stat.st_mode, root_stat.st_uid, _current_uid())
    if (root / "models").is_symlink() or not (root / "models").is_dir():
        raise ValueError("Scratch bundle has no regular models directory")
    inventory: list[tuple[str, str]] = []
    for current, directories, files in os.walk(root, followlinks=False):
        current_path = Path(current)
        if any((current_path / name).is_symlink() for name in directories):
            raise ValueError("Scratch bundle contains a symlinked directory")
        for name in files:
            path = current_path / name
            relative = path.relative_to(root).as_posix()
            data = _read_regular(path)
            inventory.append((relative, hashlib.sha256(data).hexdigest()))
    inventory.sort()
    manifest_path = root / "delivery-manifest.json"
    if _read_regular(manifest_path) != manifest_bytes:
        raise ValueError("Scratch manifest changed while computing digest")
    if (
        "delivery-manifest.json",
        hashlib.sha256(manifest_bytes).hexdigest(),
    ) not in inventory:
        raise ValueError("Scratch manifest is absent from its hashed inventory")
    return inventory


def _overlaps(left: Path, right: Path) -> bool:
    return left == right or left in right.parents or right in left.parents


def configured_library_root() -> Path:
    """Resolve the configured library path without opening or creating it."""
    configured = os.environ.get("NECROMATCHER_LIBRARY_ROOT")
    if configured:
        return Path(configured).expanduser().absolute()
    from src.shared.python.data_io.user_config_root import user_config_path

    return user_config_path("necromatcher").expanduser().absolute()


def safe_output_target(repo: Path, output: Path) -> Path:
    """Validate a fresh persistent output path with no symlink traversal."""
    repo = Path(repo).resolve(strict=True)
    raw = Path(os.path.abspath(Path(output).expanduser()))
    parent = raw.parent
    resolved_parent = parent.resolve(strict=True)
    if parent != resolved_parent:
        raise ValueError("Output path must not traverse symlinked directories")
    target = resolved_parent / raw.name
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"Refusing to reuse output path: {target}")
    temp_root = Path(tempfile.gettempdir()).resolve()
    library = configured_library_root().resolve(strict=False)
    if _overlaps(target, library):
        raise ValueError("Output path overlaps configured Necromatcher library")
    if _overlaps(target, repo) or _overlaps(target, temp_root):
        raise ValueError("Output path overlaps checkout or system temp root")
    return target


def _verify_manifest(
    manifest: dict[str, Any], profiles: dict[str, dict[str, Any]], source_commit: str
) -> None:
    roster = _require_digest_roster(PLAYERS)
    if (
        manifest.get("source_commit") != source_commit
        or manifest.get("library_import") != "verified"
    ):
        raise ValueError("Scratch commit or temporary-library verification is invalid")
    rows = manifest.get("models")
    if (
        not isinstance(rows, list)
        or len(rows) != len(roster)
        or not isinstance(manifest.get("warnings"), list)
        or not manifest["warnings"]
        or manifest.get("players") != list(roster)
    ):
        raise ValueError("Final delivery must include all twelve profiles")
    by_player = {row.get("player_id"): row for row in rows}
    if set(by_player) != set(roster):
        raise ValueError("Final delivery profile roster differs from catalog")
    for player, profile in profiles.items():
        row = by_player[player]
        if row.get("sources") != profile.get("sources", []) or row.get(
            "uncertainties"
        ) != profile.get("limitations", []):
            raise ValueError(f"Source provenance or uncertainties changed for {player}")
        variants = row.get("variants", [])
        if (
            len(variants) != len(MODES)
            or {v.get("mode") for v in variants} != set(MODES)
            or not all(
                isinstance(v.get("import"), dict)
                and v["import"].get("native_binding_verified") is True
                for v in variants
            )
        ):
            raise ValueError(f"Both model modes are required for {player}")


def _write_final_receipts(root: Path, manifest: dict[str, Any]) -> None:
    manifest_path = root / "delivery-manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    excluded = {"SHA256SUMS", "delivery-manifest.sha256"}
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.name not in excluded)
    sums = "".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(root)}\n"
        for p in files
    )
    (root / "SHA256SUMS").write_text(sums, encoding="utf-8")
    (root / "delivery-manifest.sha256").write_text(
        f"{hashlib.sha256(manifest_path.read_bytes()).hexdigest()}  delivery-manifest.json\n",
        encoding="utf-8",
    )


def publish_no_replace(staging: Path, target: Path) -> None:
    """Atomically publish without replacing an existing destination."""
    if os.name == "nt":
        os.rename(staging, target)
        return
    if sys.platform != "linux":
        raise RuntimeError(
            "No-replace directory publication is unsupported on this platform"
        )
    libc = ctypes.CDLL(None, use_errno=True)
    renameat2 = getattr(libc, "renameat2", None)
    if renameat2 is None:
        raise RuntimeError("renameat2 is unavailable; refusing non-atomic publication")
    renameat2.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    renameat2.restype = ctypes.c_int
    result = renameat2(-100, os.fsencode(staging), -100, os.fsencode(target), 1)
    if result:
        code = ctypes.get_errno()
        if code == errno.EEXIST:
            raise FileExistsError(code, os.strerror(code), target)
        raise OSError(code, os.strerror(code), target)


def finalize(repo: Path, output: Path, expected_digest: str) -> dict[str, Any]:
    """Validate all models and temporary bindings before publishing final output."""
    if not _SHA256.fullmatch(expected_digest):
        raise ValueError("A full operator-reviewed SHA-256 digest is required")
    source_commit = require_exact_main(repo)
    repo = _prepare_checkout(repo)
    target = safe_output_target(repo, output)
    runner = _load_runner(repo)
    profiles = catalog_profiles(repo)
    importer = runner._import_api(required=True)
    if importer is None:
        raise RuntimeError("Final delivery requires the merged catalog importer")
    os.environ.setdefault("MUJOCO_GL", "egl")
    with tempfile.TemporaryDirectory(
        prefix=".golfer-final-", dir=target.parent
    ) as temporary:
        staging = Path(temporary) / "delivery"
        staging.mkdir()
        manifest = runner.run(repo, staging, PLAYERS, importer)
        _verify_manifest(manifest, profiles, source_commit)
        catalog_bytes = (
            repo / "src/config/player_appearance_presets.json"
        ).read_bytes()
        digest = reviewed_bundle_digest(
            staging,
            profiles,
            source_commit,
            PLAYERS,
            catalog_bytes,
            (staging / "delivery-manifest.json").read_bytes(),
        )
        if not hmac.compare_digest(digest, expected_digest):
            raise ValueError("Operator-reviewed catalog/receipt digest mismatch")
        manifest.update(
            status="final_candidate",
            exact_origin_main=source_commit,
            reviewed_catalog_receipt_sha256=digest,
        )
        manifest["warnings"].append(
            "A reviewed byte digest does not establish historical likeness."
        )
        _write_final_receipts(staging, manifest)
        if require_exact_main(repo) != source_commit:
            raise ValueError("origin/main changed during final delivery validation")
        publish_no_replace(staging, target)
    return {
        "output": str(target),
        "status": "final_candidate",
        "source_commit": source_commit,
        "reviewed_catalog_receipt_sha256": digest,
    }


def main() -> int:
    """Run the guarded final publisher."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reviewed-digest", required=True)
    args = parser.parse_args()
    result = finalize(args.repo, args.output, args.reviewed_digest)
    print(
        f"Published {result['output']} ({result['status']}, {result['source_commit']})"
    )
    print(
        f"Reviewed profile/receipt digest: {result['reviewed_catalog_receipt_sha256']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
