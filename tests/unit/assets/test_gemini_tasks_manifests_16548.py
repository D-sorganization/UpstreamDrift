"""Offline CI asset-integrity validator for the rev2_hm08 golfer drops (#16548).

Part of #16548
Panel: th_5bd525af6bbb
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path, PurePosixPath

import pytest

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
GEMINI_TASKS_DIR = REPO_ROOT / "assets" / "player_models" / "gemini_tasks"

REV2_HM08_GOLFERS: dict[str, str] = {
    "bobby_jones": "Bobby Jones",
    "byron_nelson": "Byron Nelson",
    "jack_nicklaus": "Jack Nicklaus",
    "tiger_woods": "Tiger Woods",
}

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _assert_posix_relpath(raw_path: str, *, context: str) -> PurePosixPath:
    assert isinstance(raw_path, str) and raw_path.strip(), f"{context}: empty path"
    assert "\\" not in raw_path, f"{context}: Windows backslash in path {raw_path!r}"
    assert not raw_path.startswith("/"), (
        f"{context}: absolute path forbidden {raw_path!r}"
    )
    posix = PurePosixPath(raw_path)
    assert ".." not in posix.parts, f"{context}: path traversal forbidden {raw_path!r}"
    return posix


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("slug", sorted(REV2_HM08_GOLFERS))
def test_rev2_hm08_manifest_paths_are_posix_and_exist(slug: str) -> None:
    drop_dir = GEMINI_TASKS_DIR / slug / "rev2_hm08"
    manifest_path = drop_dir / "MANIFEST.json"
    assert manifest_path.is_file(), f"Missing {manifest_path}"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    files = manifest.get("files", [])
    assert files, f"{manifest_path}: files list is empty"

    for entry in files:
        raw_path = entry["path"]
        posix = _assert_posix_relpath(raw_path, context=f"{slug}/MANIFEST.json")

        target = (drop_dir / posix).resolve()
        assert target.is_relative_to(drop_dir.resolve()), (
            f"{slug}: {raw_path} escapes drop dir"
        )
        assert target.is_file(), f"{slug}: declared file missing on disk: {raw_path}"

        expected_sha = entry.get("sha256", "")
        assert SHA256_RE.match(expected_sha), (
            f"{slug}:{raw_path} invalid sha256 {expected_sha!r}"
        )
        assert _sha256_file(target) == expected_sha, (
            f"{slug}:{raw_path} SHA-256 mismatch"
        )

        expected_bytes = entry.get("bytes")
        assert isinstance(expected_bytes, int) and expected_bytes > 0, (
            f"{slug}:{raw_path} invalid bytes {expected_bytes!r}"
        )
        assert target.stat().st_size == expected_bytes, (
            f"{slug}:{raw_path} byte-size mismatch"
        )

    # Cross-check appearance.json paths use POSIX.
    appearance_path = drop_dir / "appearance.json"
    if appearance_path.is_file():
        appearance_text = appearance_path.read_text(encoding="utf-8")
        assert "\\" not in appearance_text, (
            f"{slug}/appearance.json contains Windows backslashes"
        )


@pytest.mark.parametrize(("slug", "display_name"), sorted(REV2_HM08_GOLFERS.items()))
def test_rev2_hm08_mtl_headers_match_golfer_and_no_ben_hogan_leak(
    slug: str, display_name: str
) -> None:
    meshes_dir = GEMINI_TASKS_DIR / slug / "rev2_hm08" / "meshes"
    mtl_files = [
        meshes_dir / f"{slug}_head.mtl",
        meshes_dir / f"{slug}_head_cap_off.mtl",
    ]
    for mtl_path in mtl_files:
        assert mtl_path.is_file(), f"Missing MTL file: {mtl_path}"
        content = mtl_path.read_text(encoding="utf-8")
        first_line = content.splitlines()[0].strip() if content.splitlines() else ""
        assert first_line.startswith("#"), f"{mtl_path}: missing comment header"

        lower_content = content.lower()
        assert "ben hogan" not in lower_content and "ben_hogan" not in lower_content, (
            f"{mtl_path}: stale Ben Hogan v2 header/reference leaked into {slug}"
        )
        header_lower = first_line.lower()
        assert (display_name.lower() in header_lower) or (slug in header_lower), (
            f"{mtl_path}: header {first_line!r} does not identify {display_name!r} / {slug!r}"
        )
        assert "hm08" in header_lower, (
            f"{mtl_path}: header {first_line!r} missing 'hm08' version"
        )
        assert "map_kd" not in lower_content, (
            f"{mtl_path}: external image texture forbidden"
        )
