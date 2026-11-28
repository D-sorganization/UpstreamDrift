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
import subprocess
import sys
import tempfile
from typing import Any

from scripts.prepare_golfer_delivery import PLAYERS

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
    sys.path[:0] = [str(repo), str(repo / "src"), str(repo / "vendor/ud-tools/src")]
    from src.shared.python.model_appearance.player_models import player_profile

    return {player: player_profile(player) for player in PLAYERS}


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def reviewed_bundle_digest(
    root: Path, profiles: dict[str, dict[str, Any]], source_commit: str
) -> str:
    """Hash catalog profiles and source bundle bytes for both modes."""
    if set(profiles) != set(PLAYERS) or not _COMMIT.fullmatch(source_commit):
        raise ValueError(
            "Reviewed digest requires all twelve profiles and a full commit"
        )
    rows = []
    for player in PLAYERS:
        for mode in MODES:
            folder = root / "models" / mode / player
            files = (
                "model.appearance.json",
                "model.visual.json",
                "receipt.json",
                "model.xml",
            )
            hashes = {}
            for name in files:
                path = folder / name
                if not path.is_file() or path.is_symlink():
                    raise ValueError(f"missing reviewed bundle member: {path}")
                hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
            receipt = json.loads((folder / "receipt.json").read_text(encoding="utf-8"))
            if receipt.get("player") != player or receipt.get("mode") != mode:
                raise ValueError(f"source receipt identity mismatch: {player}/{mode}")
            rows.append(
                {
                    "player_id": player,
                    "mode": mode,
                    "catalog_profile_sha256": hashlib.sha256(
                        _canonical(profiles[player])
                    ).hexdigest(),
                    "files": hashes,
                }
            )
    return hashlib.sha256(
        _canonical({"source_commit": source_commit, "rows": rows})
    ).hexdigest()


def reviewed_digest_from_scratch(repo: Path, root: Path) -> str:
    """Return a digest for a complete preliminary scratch bundle."""
    manifest = json.loads((root / "delivery-manifest.json").read_text(encoding="utf-8"))
    rows = manifest.get("models", [])
    if manifest.get("status") != "scratch_preliminary_not_final" or manifest.get(
        "players"
    ) != list(PLAYERS):
        raise ValueError("Review tokens require a complete preliminary scratch bundle")
    if (
        not isinstance(rows, list)
        or len(rows) != len(PLAYERS)
        or {row.get("player_id") for row in rows} != set(PLAYERS)
        or any(
            {v.get("mode") for v in row.get("variants", [])} != set(MODES)
            for row in rows
        )
    ):
        raise ValueError("Scratch manifest roster or modes are incomplete")
    return reviewed_bundle_digest(
        root, catalog_profiles(repo), manifest["source_commit"]
    )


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
    if (
        manifest.get("source_commit") != source_commit
        or manifest.get("library_import") != "verified"
    ):
        raise ValueError("Scratch commit or temporary-library verification is invalid")
    rows = manifest.get("models")
    if (
        not isinstance(rows, list)
        or len(rows) != len(PLAYERS)
        or not isinstance(manifest.get("warnings"), list)
        or not manifest["warnings"]
    ):
        raise ValueError("Final delivery must include all twelve profiles")
    by_player = {row.get("player_id"): row for row in rows}
    if set(by_player) != set(PLAYERS):
        raise ValueError("Final delivery profile roster differs from catalog")
    for player, profile in profiles.items():
        row = by_player[player]
        if row.get("sources") != profile.get("sources", []) or row.get(
            "uncertainties"
        ) != profile.get("limitations", []):
            raise ValueError(f"Source provenance or uncertainties changed for {player}")
        variants = row.get("variants", [])
        valid = len(variants) == len(MODES) and {
            v.get("mode") for v in variants
        } == set(MODES)
        valid = valid and all(
            isinstance(v.get("import"), dict)
            and v["import"].get("native_binding_verified") is True
            for v in variants
        )
        if not valid:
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
    target = safe_output_target(repo, output)
    profiles = catalog_profiles(repo)
    sys.path[:0] = [str(repo), str(repo / "src"), str(repo / "vendor/ud-tools/src")]
    from scripts import prepare_golfer_delivery as runner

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
        digest = reviewed_bundle_digest(staging, profiles, source_commit)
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
