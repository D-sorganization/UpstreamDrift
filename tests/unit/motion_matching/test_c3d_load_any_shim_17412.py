"""Tests for the lazy ``load_mocap_payload`` compatibility shim in ``motion_matching.loaders.c3d`` (#17412)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from src.shared.python.motion_matching.loaders import c3d

pytestmark = pytest.mark.unit


def test_loaders_c3d_preserves_legacy_and_exposes_load_mocap_payload() -> None:
    """Existing ``load_club_target_c3d`` stays intact alongside ``load_mocap_payload``."""
    assert callable(c3d.load_club_target_c3d)
    assert callable(c3d.load_mocap_payload)


@pytest.mark.parametrize("bad_path", [None, 123, True, 3.14])
def test_load_mocap_payload_rejects_non_path_types(bad_path: Any) -> None:
    """DbC precondition: non-str / non-Path inputs fail closed with TypeError."""
    with pytest.raises(TypeError, match="path"):
        c3d.load_mocap_payload(bad_path)


@pytest.mark.parametrize("blank_path", ["", "   ", "\t\n"])
def test_load_mocap_payload_rejects_blank_paths(blank_path: str) -> None:
    """DbC precondition: empty or whitespace-only string paths fail closed with ValueError."""
    with pytest.raises(ValueError, match="empty"):
        c3d.load_mocap_payload(blank_path)


def test_load_mocap_payload_rejects_missing_file_and_directory(tmp_path: Path) -> None:
    """DbC precondition: nonexistent paths and directories fail closed with FileNotFoundError."""
    missing = tmp_path / "does_not_exist.c3d"
    with pytest.raises(FileNotFoundError):
        c3d.load_mocap_payload(missing)
    with pytest.raises(FileNotFoundError):
        c3d.load_mocap_payload(tmp_path)


def test_load_mocap_payload_delegates_to_motion_pipeline_load_any(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Shim delegates lazily to ``motion_pipeline.sources.load_any`` with ``Path``."""
    sentinel = object()
    captured: list[Any] = []

    def _fake_load_any(path: Any) -> Any:
        captured.append(path)
        return sentinel

    import src.shared.python.motion_pipeline.sources as sources_mod

    monkeypatch.setattr(sources_mod, "load_any", _fake_load_any)
    sample = tmp_path / "trial.c3d"
    sample.write_bytes(b"C3D")

    result = c3d.load_mocap_payload(str(sample))
    assert result is sentinel
    assert captured == [sample]
    assert isinstance(captured[0], Path)


def test_load_mocap_payload_fails_closed_on_rw3_stub(tmp_path: Path) -> None:
    """Real ``load_any`` delegation preserves the fail-closed RW3 schema stub (#17412)."""
    from src.shared.python.motion_pipeline.sources.rw3_adapter import (
        UnverifiedRW3SchemaError,
    )

    rw3_path = tmp_path / "sample.rw3"
    rw3_path.write_bytes(b"RW3\x00dummy")

    with pytest.raises(UnverifiedRW3SchemaError):
        c3d.load_mocap_payload(rw3_path)
