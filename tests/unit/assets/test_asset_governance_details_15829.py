"""WP-3 asset governance detail coverage for the AAA graphics epic (#15829).

Companion to ``test_asset_governance_15829.py``: manifest-level failures,
digest verification, the size scan, the default HTTPS fetcher and the CLI.
Skips until the WP-3 fetch tool lands from #16573; then it runs for real.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock

import pytest

REPO = Path(__file__).resolve().parents[3]
FETCH = REPO / "tools" / "assets" / "fetch.py"
PAYLOAD = b"pinned-bytes"

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(
        not FETCH.is_file(),
        reason="WP-3 fetch tool not on this branch yet (#16573); activates after it merges",
    ),
]


def _load() -> ModuleType:
    assert FETCH.is_file(), f"missing WP-3 fetcher: {FETCH}"
    spec = importlib.util.spec_from_file_location("ud_asset_fetch_details", FETCH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _entry(**overrides: object) -> dict[str, object]:
    entry: dict[str, object] = {
        "id": "golfer-glove",
        "path": "golfer-glove.glb",
        "license": "CC0-1.0",
        "source_url": "https://example.invalid/golfer-glove.glb",
        "sha256": hashlib.sha256(PAYLOAD).hexdigest(),
        "size_bytes": len(PAYLOAD),
        "storage": "external",
    }
    entry.update(overrides)
    return entry


def _write_manifest(tmp_path: Path, entries: list[dict[str, object]]) -> Path:
    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps({"schema_version": 1, "assets": entries}), encoding="utf-8"
    )
    return path


def test_manifest_level_failures(tmp_path: Path) -> None:
    fetch = _load()
    with pytest.raises(ValueError, match="duplicate"):
        fetch.load_manifest(_write_manifest(tmp_path, [_entry(), _entry()]))
    path = tmp_path / "schema.json"
    path.write_text(json.dumps({"schema_version": 99, "assets": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        fetch.load_manifest(path)


def test_sha256_and_verify_file(tmp_path: Path) -> None:
    fetch = _load()
    entry = fetch.load_manifest(_write_manifest(tmp_path, [_entry()]))[0]
    target = tmp_path / "golfer-glove.glb"
    target.write_bytes(PAYLOAD)
    assert fetch.sha256_file(target) == entry.sha256
    assert fetch.verify_file(target, entry) is True
    target.write_bytes(b"tampered")
    assert fetch.verify_file(target, entry) is False


def test_size_guard_flags_only_oversized_files(tmp_path: Path) -> None:
    root = tmp_path / "assets"
    root.mkdir()
    (root / "ok.txt").write_bytes(b"x" * 10)
    (root / "big.bin").write_bytes(b"x" * (512 * 1024 + 1))
    assert [v.name for v in _load().find_size_violations(root)] == ["big.bin"]


def test_default_fetch_rejects_non_https(tmp_path: Path) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_bytes(b"top-secret")
    with pytest.raises(ValueError, match="https"):
        _load()._default_fetch(secret.as_uri())


def test_default_fetch_opens_https_with_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fetch = _load()
    seen: dict[str, object] = {}
    response = MagicMock()
    response.__enter__.return_value.read.return_value = b"payload"

    def fake_urlopen(url: str, timeout: int = 0) -> MagicMock:
        seen.update(url=url, timeout=timeout)
        return response

    monkeypatch.setattr(fetch.urllib.request, "urlopen", fake_urlopen)
    assert fetch._default_fetch("https://example.invalid/a.glb") == b"payload"
    assert seen == {"url": "https://example.invalid/a.glb", "timeout": 60}


def test_cli_verify_and_check_size(tmp_path: Path) -> None:
    fetch = _load()
    manifest = _write_manifest(tmp_path, [_entry()])
    assert fetch.main(["verify", "--manifest", str(manifest)]) == 0
    bad = _write_manifest(tmp_path, [_entry(license="GPL-3.0-only")])
    assert fetch.main(["verify", "--manifest", str(bad)]) == 1
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "big.bin").write_bytes(b"x" * (512 * 1024 + 1))
    assert fetch.main(["check-size", "--root", str(assets)]) == 1
    empty = tmp_path / "empty"
    empty.mkdir()
    assert fetch.main(["check-size", "--root", str(empty)]) == 0
