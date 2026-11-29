#!/usr/bin/env python3
"""Print the reviewed digest for a complete scratch export.

Run from any directory with ``python scripts/golfer_reviewed_digest.py
--repo CHECKOUT --scratch-export OUTPUT``. The checkout must be a clean,
freshly fetched ``origin/main`` and the export must contain all twelve players
in both modes with verified temporary-library bindings.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
from typing import Any


def _final_module(repo: Path):
    """Load final-gate code only from the verified script checkout."""
    if not Path(__file__).resolve().is_relative_to(repo):
        raise ValueError("Digest CLI must be invoked from the selected checkout")
    sys.path[:0] = [
        str(repo),
        str(repo / "src"),
        str(repo / "vendor/ud-tools/src"),
    ]
    from scripts import finalize_golfer_delivery as final

    final._prepare_checkout(repo)
    return final


def compute_reviewed_digest(repo: Path, scratch_export: Path) -> str:
    """Validate a full scratch manifest and hash exact catalog and bundle bytes."""
    repo = Path(repo).resolve(strict=True)
    final = _final_module(repo)
    source_commit = final.require_exact_main(repo)
    runner = final._load_runner(repo)
    roster = final._require_digest_roster(tuple(runner.PLAYERS))
    profiles = final.catalog_profiles(repo)

    requested = Path(scratch_export).expanduser().absolute()
    scratch = requested.resolve(strict=True)
    temp_root = Path(tempfile.gettempdir()).resolve()
    if (
        requested != scratch
        or not scratch.is_dir()
        or not scratch.is_relative_to(temp_root)
    ):
        raise ValueError(
            "Scratch export must be a real directory under the system temp root"
        )
    manifest_path = scratch / "delivery-manifest.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise ValueError("Scratch export has no regular delivery manifest")
    manifest_bytes = final._read_regular(manifest_path)
    manifest: Any = json.loads(manifest_bytes.decode("utf-8"))
    if not isinstance(manifest, dict) or manifest.get("status") != (
        "scratch_preliminary_not_final"
    ):
        raise ValueError("Digest input must be a preliminary scratch export")
    if manifest.get("players") != list(roster):
        raise ValueError(
            "Scratch manifest does not contain the exact twelve-player roster"
        )
    final._verify_manifest(manifest, profiles, source_commit)
    catalog_bytes = final._read_regular(
        repo / "src/config/player_appearance_presets.json"
    )
    digest = final.reviewed_bundle_digest(
        scratch, profiles, source_commit, roster, catalog_bytes, manifest_bytes
    )
    if final.require_exact_main(repo) != source_commit:
        raise ValueError("origin/main changed while computing the reviewed digest")
    return digest


def main() -> int:
    """Print a digest without prompts or persistent writes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--scratch-export", type=Path, required=True)
    args = parser.parse_args()
    repo = args.repo.resolve(strict=True)
    digest = compute_reviewed_digest(repo, args.scratch_export)
    print(f"Reviewed catalog/receipt SHA-256: {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
