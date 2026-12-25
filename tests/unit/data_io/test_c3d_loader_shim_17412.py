"""Tests for the lazy ``load_mocap_any`` compatibility shim in ``data_io.c3d_loader`` (#17412)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.data_io import c3d_loader

pytestmark = pytest.mark.unit


def test_c3d_loader_exports_preserve_legacy_and_add_load_mocap_any() -> None:
    """Existing lazy helpers remain exported alongside ``load_mocap_any``."""
    assert "c3d_reader_class" in c3d_loader.__all__
    assert "marker_set_types" in c3d_loader.__all__
    assert "load_mocap_any" in c3d_loader.__all__
    assert callable(c3d_loader.load_mocap_any)


def test_c3d_loader_import_is_stdlib_only_no_eager_heavy_deps() -> None:
    """Importing ``data_io.c3d_loader`` must not load ezc3d, matplotlib, or motion_pipeline."""
    repo_root = Path(__file__).resolve().parents[3]
    probe = (
        f"import sys; sys.path.insert(0, {str(repo_root)!r}); "
        "import src.shared.python.data_io.c3d_loader as m; "
        "loaded = [k for k in ('ezc3d', 'matplotlib', 'src.shared.python.motion_pipeline') "
        "if k in sys.modules or any(s.startswith(k + '.') for s in sys.modules)]; "
        "assert not loaded, f'eager imports detected: {loaded}'; "
        "assert 'load_mocap_any' in m.__all__"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"stderr={result.stderr}\nstdout={result.stdout}"


@pytest.mark.parametrize("bad_path", [None, 123, True, 3.14])
def test_load_mocap_any_rejects_non_path_types(bad_path: Any) -> None:
    """DbC precondition: non-str / non-PathLike inputs fail closed with TypeError."""
    with pytest.raises(TypeError, match="path"):
        c3d_loader.load_mocap_any(bad_path)


@pytest.mark.parametrize("blank_path", ["", "   ", "\t\n"])
def test_load_mocap_any_rejects_blank_paths(blank_path: str) -> None:
    """DbC precondition: empty or whitespace-only paths fail closed with ValueError."""
    with pytest.raises(ValueError, match="empty"):
        c3d_loader.load_mocap_any(blank_path)


def test_load_mocap_any_delegates_to_motion_pipeline_load_any(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Shim delegates lazily to ``src.shared.python.motion_pipeline.sources.load_any``."""
    sentinel = object()
    captured: list[Any] = []

    def _fake_load_any(path: Any) -> Any:
        captured.append(path)
        return sentinel

    import src.shared.python.motion_pipeline.sources as sources_mod

    monkeypatch.setattr(sources_mod, "load_any", _fake_load_any)
    sample = tmp_path / "trial.c3d"
    assert c3d_loader.load_mocap_any(sample) is sentinel
    assert c3d_loader.load_mocap_any(str(sample)) is sentinel
    assert captured == [sample, sample]
    assert all(isinstance(p, Path) for p in captured)


def test_load_mocap_any_fails_closed_on_rw3_stub(tmp_path: Path) -> None:
    """Real ``load_any`` delegation preserves the fail-closed RW3 schema stub (#17412)."""
    from src.shared.python.motion_pipeline.sources.rw3_adapter import (
        UnverifiedRW3SchemaError,
    )

    rw3_path = tmp_path / "sample.rw3"
    rw3_path.write_bytes(b"RW3\x00dummy")

    with pytest.raises(UnverifiedRW3SchemaError):
        c3d_loader.load_mocap_any(rw3_path)
