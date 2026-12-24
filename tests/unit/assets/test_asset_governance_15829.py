"""WP-3 asset governance for the AAA graphics epic (#15829).

CC0/MIT licensing, SHA-256 pinned sources, heavy assets kept out of Git, and
the 512 KB pre-commit size guard under ``ui/assets/``.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shlex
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
PAYLOAD = b"pinned-bytes"


def _load() -> ModuleType:
    assert FETCH.is_file(), f"missing WP-3 fetcher: {FETCH}"
    spec = importlib.util.spec_from_file_location("ud_asset_fetch", FETCH)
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


def _load_one(tmp_path: Path, **overrides: object):
    return _load().load_manifest(_write_manifest(tmp_path, [_entry(**overrides)]))[0]


def test_shipped_manifest_is_valid_and_empty() -> None:
    fetch = _load()
    assert fetch.load_manifest(MANIFEST) == []
    assert fetch.verify_tree(MANIFEST) == 0
    fetch.verify_public(REPO / "ui" / "public")
    assert fetch.find_size_violations(REPO / "ui" / "assets") == []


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
    with pytest.raises(ValueError, match="asset"):
        _load().load_manifest(_write_manifest(tmp_path, [_entry(**override)]))


def test_git_storage_allowed_only_for_small_light_asset(tmp_path: Path) -> None:
    small = _load_one(tmp_path, path="note.txt", storage="git", size_bytes=512 * 1024)
    assert not small.is_heavy
    with pytest.raises(ValueError, match="512"):
        _load_one(tmp_path, path="note.txt", storage="git", size_bytes=512 * 1024 + 1)


def test_fetch_writes_only_after_hash_match(tmp_path: Path) -> None:
    fetch = _load()
    entry = _load_one(tmp_path)
    assert entry.is_heavy
    dest = tmp_path / "out"
    written = fetch.fetch_entry(entry, dest, fetcher=lambda _url: PAYLOAD)
    assert written == dest / "golfer-glove.glb"
    assert written.read_bytes() == PAYLOAD
    with pytest.raises(ValueError, match="sha256"):
        fetch.fetch_entry(entry, dest, fetcher=lambda _url: b"wrong-bytes!")
    assert written.read_bytes() == PAYLOAD  # prior good file untouched


def test_fetch_rejects_symlink_escape(tmp_path: Path) -> None:
    fetch = _load()
    dest, outside = tmp_path / "out", tmp_path / "outside"
    dest.mkdir()
    outside.mkdir()
    try:
        (dest / "golfer-glove.glb").symlink_to(outside / "victim.glb")
        (dest / "linked-dir").symlink_to(outside, target_is_directory=True)
    except OSError as exc:  # pragma: no cover - platform without symlinks
        pytest.skip(f"symlinks unavailable: {exc}")
    with pytest.raises(ValueError, match="escapes"):
        fetch.fetch_entry(_load_one(tmp_path), dest, fetcher=lambda _url: PAYLOAD)
    assert not (outside / "victim.glb").exists()
    nested = _load_one(tmp_path, path="linked-dir/note.txt", storage="git")
    with pytest.raises(ValueError, match="escapes"):
        fetch.fetch_entry(nested, dest, fetcher=lambda _url: PAYLOAD)
    assert not (outside / "note.txt").exists()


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
    command = shlex.split(str(hook["entry"]))[2:-1]  # subcommand + --root flag
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "ok.txt").write_bytes(b"x" * 10)

    def run() -> int:
        cmd = [sys.executable, str(FETCH), *command, str(assets)]
        return subprocess.run(cmd, check=False, capture_output=True).returncode

    assert run() == 0
    (assets / "big.bin").write_bytes(b"x" * (512 * 1024 + 1))
    assert run() == 1


def test_verify_checks_actual_tree_and_hash(tmp_path: Path) -> None:
    fetch = _load()
    manifest = _write_manifest(tmp_path, [_entry(path="test.bin", storage="git")])
    cmd = ["verify", "--manifest", str(manifest)]
    assert fetch.main(cmd) == 1
    path = tmp_path / "test.bin"
    path.write_bytes(PAYLOAD)
    assert fetch.main(cmd) == 0
    path.write_bytes(PAYLOAD[::-1])
    assert fetch.main(cmd) == 1
    path.write_bytes(PAYLOAD)
    (tmp_path / "unlisted.hdr").write_bytes(b"tiny")
    assert fetch.main(cmd) == 1


@pytest.mark.parametrize("path", [r"..\evil.bin", "C:/evil.bin", ".", "a//b", "a/./b"])
def test_portable_paths(tmp_path: Path, path: str) -> None:
    with pytest.raises(ValueError, match="path"):
        _load_one(tmp_path, path=path)


def test_path_collision(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="path"):
        _load().load_manifest(
            _write_manifest(
                tmp_path, [_entry(), _entry(id="alias", path="GOLFER-GLOVE.glb")]
            )
        )


def test_manifest_checked_on_every_asset_commit() -> None:
    config = yaml.safe_load(PRECOMMIT.read_text(encoding="utf-8"))
    assert any(
        "fetch.py verify" in hook.get("entry", "")
        and "--public-root ui/public" in hook.get("entry", "")
        and hook.get("always_run")
        and not hook.get("pass_filenames", True)
        for repo in config["repos"]
        for hook in repo["hooks"]
    )


def test_public_tree_pins_legacy_and_rejects_new_heavy_files(tmp_path: Path) -> None:
    fetch = _load()
    pins = {"a.hdr": (len(PAYLOAD), hashlib.sha256(PAYLOAD).hexdigest())}
    with pytest.raises(ValueError, match="missing legacy"):
        fetch.verify_public(tmp_path, pins)
    legacy = tmp_path / "a.hdr"
    legacy.write_bytes(PAYLOAD)
    fetch.verify_public(tmp_path, pins)
    legacy.write_bytes(PAYLOAD[::-1])
    with pytest.raises(ValueError, match="mismatch"):
        fetch.verify_public(tmp_path, pins)
    legacy.write_bytes(PAYLOAD)
    for name, payload in (("b.glb", b"x"), ("big.bin", b"x" * (512 * 1024 + 1))):
        extra = tmp_path / name
        extra.write_bytes(payload)
        with pytest.raises(ValueError, match="unregistered"):
            fetch.verify_public(tmp_path, pins)
        extra.unlink()


@pytest.mark.parametrize(
    "bad_pins",
    [
        {"a.hdr": (True, hashlib.sha256(PAYLOAD).hexdigest())},
        {"a.hdr": (float("nan"), hashlib.sha256(PAYLOAD).hexdigest())},
        {"a.hdr": (float("inf"), hashlib.sha256(PAYLOAD).hexdigest())},
        {"a.hdr": (-1, hashlib.sha256(PAYLOAD).hexdigest())},
        {"a.hdr": (0, hashlib.sha256(PAYLOAD).hexdigest())},
        {"a.hdr": (str(len(PAYLOAD)), hashlib.sha256(PAYLOAD).hexdigest())},
        {"a.hdr": (len(PAYLOAD), "not-a-digest")},
        {"a.hdr": (len(PAYLOAD), 123)},
        {"a.hdr": len(PAYLOAD)},
        {"../a.hdr": (len(PAYLOAD), hashlib.sha256(PAYLOAD).hexdigest())},
        {"/a.hdr": (len(PAYLOAD), hashlib.sha256(PAYLOAD).hexdigest())},
        {"a\\b.hdr": (len(PAYLOAD), hashlib.sha256(PAYLOAD).hexdigest())},
        {"": (len(PAYLOAD), hashlib.sha256(PAYLOAD).hexdigest())},
        {1: (len(PAYLOAD), hashlib.sha256(PAYLOAD).hexdigest())},
        "not-a-dict",
        None,
    ],
)
def test_public_tree_rejects_invalid_pin_specs(
    tmp_path: Path, bad_pins: object
) -> None:
    fetch = _load()
    (tmp_path / "a.hdr").write_bytes(PAYLOAD)
    with pytest.raises(ValueError, match="invalid legacy pin"):
        fetch.verify_public(tmp_path, bad_pins)  # type: ignore[arg-type]


def _symlink(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target, target_is_directory=target.is_dir())
    except OSError as exc:  # pragma: no cover - platform without symlinks
        pytest.skip(f"symlinks unavailable: {exc}")


def test_load_manifest_rejects_symlinked_manifest(tmp_path: Path) -> None:
    link = tmp_path / "linked.json"
    _symlink(link, _write_manifest(tmp_path, []))
    with pytest.raises(ValueError, match="symlinked manifest"):
        _load().load_manifest(link)


def test_verify_tree_rejects_symlinked_root(tmp_path: Path) -> None:
    real, link = tmp_path / "real", tmp_path / "link"
    real.mkdir()
    _write_manifest(real, [])
    _symlink(link, real)
    with pytest.raises(ValueError, match="symlinked asset directory"):
        _load().verify_tree(link / "manifest.json")


@pytest.mark.parametrize("is_dir", [False, True])
def test_verify_tree_rejects_symlinked_entry(tmp_path: Path, is_dir: bool) -> None:
    root, target = tmp_path / "assets", tmp_path / "target"
    root.mkdir()
    entries: list[dict[str, object]] = []
    if is_dir:
        target.mkdir()
    else:  # listed with matching bytes: only the symlink guard can reject it
        target.write_bytes(PAYLOAD)
        entries = [_entry(path="linked", storage="git")]
    _symlink(root / "linked", target)
    with pytest.raises(ValueError, match="symlinked asset"):
        _load().verify_tree(_write_manifest(root, entries))


def test_verify_public_rejects_symlinked_root(tmp_path: Path) -> None:
    real, link = tmp_path / "real", tmp_path / "link"
    real.mkdir()
    _symlink(link, real)
    with pytest.raises(ValueError, match="symlinked public directory"):
        _load().verify_public(link, {})


@pytest.mark.parametrize("is_dir", [False, True])
def test_verify_public_rejects_symlinked_entry(tmp_path: Path, is_dir: bool) -> None:
    root, target = tmp_path / "public", tmp_path / "target"
    root.mkdir()
    pins: dict[str, tuple[int, str]] = {}
    if is_dir:
        target.mkdir()
    else:  # pinned with matching bytes: only the symlink guard can reject it
        target.write_bytes(PAYLOAD)
        pins = {"linked": (len(PAYLOAD), hashlib.sha256(PAYLOAD).hexdigest())}
    _symlink(root / "linked", target)
    with pytest.raises(ValueError, match="symlinked public asset"):
        _load().verify_public(root, pins)
