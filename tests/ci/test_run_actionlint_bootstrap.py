"""Regression: actionlint bootstrap must not trip Semgrep dynamic-urllib (merge_group)."""

from __future__ import annotations

import importlib.util
import threading
import time
from pathlib import Path
from unittest.mock import patch

import pytest

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = REPO_ROOT / "scripts/ci/run_actionlint.py"


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "run_actionlint_under_test", MODULE_PATH
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fetch_download_script_uses_curl_with_pinned_url() -> None:
    module = _load_module()
    with patch.object(module.subprocess, "run") as run:
        run.return_value = type("R", (), {"stdout": b"#!/bin/bash\n"})()
        body = module._fetch_download_script()
    assert body == b"#!/bin/bash\n"
    run.assert_called_once()
    cmd = run.call_args[0][0]
    assert cmd[0] == "curl"
    assert module.DOWNLOAD_SCRIPT_URL in cmd


def test_resolve_reuses_cached_binary_without_redownloading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_module()
    cache_dir = tmp_path / "runner-temp"
    cache_dir.mkdir()
    cached = cache_dir / f"actionlint-{module.ACTIONLINT_VERSION}"
    cached.write_bytes(b"cached-actionlint")
    monkeypatch.setenv("RUNNER_TEMP", str(cache_dir))
    monkeypatch.delenv("ACTIONLINT_PATH", raising=False)
    with (
        patch.object(module.shutil, "which", return_value=None),
        patch.object(
            module,
            "_fetch_download_script",
            side_effect=AssertionError("must not re-download a cached binary"),
        ),
    ):
        resolved = module.resolve_actionlint_binary(root=tmp_path / "repo")
    assert resolved == cached


def test_concurrent_resolve_downloads_isolated_and_publishes_intact_binary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Parallel xdist workers must not share one download target (merge_group eviction)."""
    module = _load_module()
    root = tmp_path / "repo"
    root.mkdir()
    cache_dir = tmp_path / "runner-temp"
    cache_dir.mkdir()
    monkeypatch.setenv("RUNNER_TEMP", str(cache_dir))
    monkeypatch.delenv("ACTIONLINT_PATH", raising=False)
    cwds: list[Path] = []
    lock = threading.Lock()

    def fake_run(cmd, cwd=None, **kwargs):  # noqa: ANN001, ANN202
        with lock:
            cwds.append(Path(cwd))
        time.sleep(0.05)
        payload = f"binary-for-{Path(cwd).name}".encode()
        (Path(cwd) / "actionlint").write_bytes(payload)
        return type("R", (), {"stdout": b""})()

    results: list[Path] = []
    errors: list[BaseException] = []

    def resolve() -> None:
        try:
            results.append(module.resolve_actionlint_binary(root=root))
        except BaseException as exc:  # noqa: BLE001
            with lock:
                errors.append(exc)

    with (
        patch.object(module.shutil, "which", return_value=None),
        patch.object(module, "_fetch_download_script", return_value=b"#!/bin/bash\n"),
        patch.object(module.subprocess, "run", side_effect=fake_run),
    ):
        threads = [threading.Thread(target=resolve) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)

    assert errors == []
    assert len(results) == 4
    assert len(set(results)) == 1
    dest = results[0]
    assert dest.parent == cache_dir
    published = dest.read_bytes()
    assert published in {f"binary-for-{cwd.name}".encode() for cwd in cwds}, (
        "published cache binary must be one complete download, never a torn mix"
    )
    assert all(cwd != root for cwd in cwds)
    assert len({str(cwd) for cwd in cwds}) == len(cwds), (
        "each download needs its own dir"
    )
    assert not (root / "actionlint").exists()


def test_module_does_not_import_urllib() -> None:
    source = MODULE_PATH.read_text(encoding="utf-8")
    assert "urllib" not in source


def test_fetch_download_script_retries_transient_http_errors() -> None:
    """curl must retry transient HTTP errors (exit 22 / 429 / 5xx) in CI."""
    module = _load_module()
    with patch.object(module.subprocess, "run") as run:
        run.return_value = type("R", (), {"stdout": b"#!/bin/bash\n"})()
        module._fetch_download_script()
    cmd = run.call_args[0][0]
    assert "--retry" in cmd
    assert "--retry-all-errors" in cmd
    assert "--connect-timeout" in cmd
    assert "--max-time" in cmd


def test_resolve_retries_transient_download_script_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Transient download-script curl failures (exit 22) must be retried."""
    import subprocess

    module = _load_module()
    root = tmp_path / "repo"
    root.mkdir()
    cache_dir = tmp_path / "runner-temp"
    cache_dir.mkdir()
    monkeypatch.setenv("RUNNER_TEMP", str(cache_dir))
    monkeypatch.delenv("ACTIONLINT_PATH", raising=False)
    attempts = 0

    def flaky_run(cmd, cwd=None, **kwargs):  # noqa: ANN001, ANN202
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise subprocess.CalledProcessError(22, cmd)
        (Path(cwd) / "actionlint").write_bytes(b"recovered-actionlint")
        return type("R", (), {"stdout": b""})()

    with (
        patch.object(module.shutil, "which", return_value=None),
        patch.object(module, "_fetch_download_script", return_value=b"#!/bin/bash\n"),
        patch.object(module.subprocess, "run", side_effect=flaky_run),
        patch.object(module.time, "sleep"),
    ):
        resolved = module.resolve_actionlint_binary(root=root)

    assert attempts == 2
    assert resolved.read_bytes() == b"recovered-actionlint"
