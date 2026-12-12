"""WP-3 asset governance for the AAA graphics epic (#15829).

Licensing (CC0/MIT only), SHA-256 pinned sources, heavy assets kept out of
Git, and the 512 KB pre-commit size guard under ``ui/assets/``.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest
import yaml

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[3]
FETCH = REPO / "tools" / "assets" / "fetch.py"
MANIFEST = REPO / "ui" / "assets" / "manifest.json"
PRECOMMIT = REPO / ".pre-commit-config.yaml"


def _load() -> ModuleType:
    assert FETCH.is_file(), f"missing WP-3 fetcher: {FETCH}"
    spec = importlib.util.spec_from_file_location("ud_asset_fetch", FETCH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _entry(**overrides: object) -> dict[str, object]:
    payload = b"pinned-bytes"
    entry: dict[str, object] = {
        "id": "golfer-glove",
        "path": "golfer-glove.glb",
        "license": "CC0-1.0",
        "source_url": "https://example.invalid/golfer-glove.glb",
        "sha256": hashlib.sha256(payload).hexdigest(),
        "size_bytes": len(payload),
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


def test_shipped_manifest_is_valid_and_empty() -> None:
    fetch = _load()
    entries = fetch.load_manifest(MANIFEST)
    assert entries == []
    assert fetch.find_size_violations(REPO / "ui" / "assets") == []


def test_valid_external_entry_loads(tmp_path: Path) -> None:
    fetch = _load()
    (entry,) = fetch.load_manifest(_write_manifest(tmp_path, [_entry()]))
    assert entry.id == "golfer-glove"
    assert entry.license == "CC0-1.0"
    assert entry.is_heavy


@pytest.mark.parametrize(
    "override",
    [
        {"license": "GPL-3.0-only"},
        {"license": "Apache-2.0"},
        {"source_url": "http://example.invalid/x.glb"},
        {"source_url": "not-a-url"},
        {"sha256": "ABC123"},
        {"sha256": "z" * 64},
        {"size_bytes": 0},
        {"size_bytes": -1},
        {"storage": "git"},  # heavy .glb must stay out of Git
        {"path": "../escape.glb"},
        {"path": "/absolute.glb"},
        {"id": ""},
    ],
)
def test_invalid_entries_fail_closed(
    tmp_path: Path, override: dict[str, object]
) -> None:
    fetch = _load()
    with pytest.raises(ValueError, match="asset"):
        fetch.load_manifest(_write_manifest(tmp_path, [_entry(**override)]))


def test_duplicate_ids_fail_closed(tmp_path: Path) -> None:
    fetch = _load()
    with pytest.raises(ValueError, match="duplicate"):
        fetch.load_manifest(_write_manifest(tmp_path, [_entry(), _entry()]))


def test_unknown_schema_version_fails_closed(tmp_path: Path) -> None:
    fetch = _load()
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"schema_version": 99, "assets": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        fetch.load_manifest(path)


def test_git_storage_allowed_only_for_small_light_asset(tmp_path: Path) -> None:
    fetch = _load()
    small = _entry(path="note.txt", storage="git", size_bytes=512 * 1024)
    (entry,) = fetch.load_manifest(_write_manifest(tmp_path, [small]))
    assert not entry.is_heavy
    too_big = _entry(path="note.txt", storage="git", size_bytes=512 * 1024 + 1)
    with pytest.raises(ValueError, match="512"):
        fetch.load_manifest(_write_manifest(tmp_path, [too_big]))


def test_sha256_and_verify_file(tmp_path: Path) -> None:
    fetch = _load()
    target = tmp_path / "golfer-glove.glb"
    target.write_bytes(b"pinned-bytes")
    entry = fetch.load_manifest(_write_manifest(tmp_path, [_entry()]))[0]
    assert fetch.sha256_file(target) == entry.sha256
    assert fetch.verify_file(target, entry) is True
    target.write_bytes(b"tampered")
    assert fetch.verify_file(target, entry) is False


def test_size_guard_flags_only_oversized_files(tmp_path: Path) -> None:
    fetch = _load()
    root = tmp_path / "assets"
    root.mkdir()
    (root / "ok.txt").write_bytes(b"x" * 10)
    (root / "big.bin").write_bytes(b"x" * (512 * 1024 + 1))
    violations = fetch.find_size_violations(root)
    assert [v.name for v in violations] == ["big.bin"]


def test_fetch_writes_only_after_hash_match(tmp_path: Path) -> None:
    fetch = _load()
    entry = fetch.load_manifest(_write_manifest(tmp_path, [_entry()]))[0]
    dest = tmp_path / "out"
    written = fetch.fetch_entry(entry, dest, fetcher=lambda _url: b"pinned-bytes")
    assert written == dest / "golfer-glove.glb"
    assert written.read_bytes() == b"pinned-bytes"
    with pytest.raises(ValueError, match="sha256"):
        fetch.fetch_entry(entry, dest, fetcher=lambda _url: b"wrong-bytes!")
    assert written.read_bytes() == b"pinned-bytes"  # prior good file untouched


def test_fetch_rejects_symlink_escape(tmp_path: Path) -> None:
    fetch = _load()
    entry = fetch.load_manifest(_write_manifest(tmp_path, [_entry()]))[0]
    dest = tmp_path / "out"
    dest.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    try:
        (dest / "golfer-glove.glb").symlink_to(outside / "victim.glb")
        (dest / "linked-dir").symlink_to(outside, target_is_directory=True)
    except OSError as exc:  # pragma: no cover - platform without symlinks
        pytest.skip(f"symlinks unavailable: {exc}")
    with pytest.raises(ValueError, match="escapes"):
        fetch.fetch_entry(entry, dest, fetcher=lambda _url: b"pinned-bytes")
    assert not (outside / "victim.glb").exists()
    nested = _entry(path="linked-dir/note.txt", storage="git")
    nested_entry = fetch.load_manifest(_write_manifest(tmp_path, [nested]))[0]
    with pytest.raises(ValueError, match="escapes"):
        fetch.fetch_entry(nested_entry, dest, fetcher=lambda _url: b"pinned-bytes")
    assert not (outside / "note.txt").exists()


def test_default_fetch_rejects_non_https(tmp_path: Path) -> None:
    fetch = _load()
    secret = tmp_path / "secret.txt"
    secret.write_bytes(b"top-secret")
    with pytest.raises(ValueError, match="https"):
        fetch._default_fetch(secret.as_uri())


def test_default_fetch_opens_https_with_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fetch = _load()
    seen: dict[str, object] = {}

    class Response:
        def __enter__(self) -> Response:
            return self

        def __exit__(self, *exc: object) -> None:
            return None

        def read(self) -> bytes:
            return b"payload"

    def fake_urlopen(url: str, timeout: int = 0) -> Response:
        seen["url"] = url
        seen["timeout"] = timeout
        return Response()

    monkeypatch.setattr(fetch.urllib.request, "urlopen", fake_urlopen)
    assert fetch._default_fetch("https://example.invalid/a.glb") == b"payload"
    assert seen == {"url": "https://example.invalid/a.glb", "timeout": 60}


def test_precommit_enforces_size_guard(tmp_path: Path) -> None:
    config = yaml.safe_load(PRECOMMIT.read_text(encoding="utf-8"))
    hooks = [
        hook
        for repo in config["repos"]
        for hook in repo.get("hooks", [])
        if "fetch.py" in str(hook.get("entry", ""))
        and "check-size" in str(hook.get("entry", ""))
    ]
    assert len(hooks) == 1, "expected exactly one check-size pre-commit hook"
    hook = hooks[0]
    assert "pre-commit" in hook.get("stages", ["pre-commit"])
    tool = tmp_path / "tools" / "assets"
    tool.mkdir(parents=True)
    shutil.copy2(FETCH, tool / "fetch.py")
    assets = tmp_path / "ui" / "assets"
    assets.mkdir(parents=True)
    (assets / "ok.txt").write_bytes(b"x" * 10)
    command = shlex.split(str(hook["entry"])) + [str(a) for a in hook.get("args", [])]
    command[0] = sys.executable

    def run() -> int:
        return subprocess.run(
            command, cwd=tmp_path, check=False, capture_output=True
        ).returncode

    assert run() == 0
    (assets / "big.bin").write_bytes(b"x" * (512 * 1024 + 1))
    assert run() == 1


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
