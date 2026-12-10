"""Issue #16461: unified local-only dataset registry, ArtifactSink, denylist, holds.

TDD red-first spec for ``src/shared/python/dataset_tools`` additions:
registry contract, local-only resolution, held-dataset guards, CI denylist
matching, ArtifactSink containment/atomicity, and the deterministic
golden-swing fixture.
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.unit

from src.shared.python.dataset_tools import (  # noqa: E402
    GOLDEN_SWING_SHA256,
    ArtifactSink,
    DatasetNotFoundError,
    DatasetRegistry,
    DatasetSpec,
    DenylistViolationError,
    HeldDatasetError,
    LocalOnlyError,
    UnknownDatasetError,
    build_default_registry,
    find_denylist_violations,
    golden_swing,
    golden_swing_sha256,
)


def _spec(dataset_id: str = "synth", **kw: object) -> DatasetSpec:
    base: dict[str, object] = {"env_var": "SYNTH_DATASET_ROOT"}
    base.update(kw)
    return DatasetSpec(dataset_id=dataset_id, display_name=dataset_id, **base)  # type: ignore[arg-type]


class TestRegistryContract:
    def test_register_and_get_roundtrip(self) -> None:
        reg = DatasetRegistry()
        spec = _spec()
        reg.register(spec)
        assert reg.get("synth") is spec
        assert reg.ids() == ("synth",)

    def test_duplicate_registration_fails_closed(self) -> None:
        reg = DatasetRegistry()
        reg.register(_spec())
        with pytest.raises(ValueError, match="duplicate"):
            reg.register(_spec())

    def test_unknown_id_raises(self) -> None:
        with pytest.raises(UnknownDatasetError):
            DatasetRegistry().get("nope")

    def test_empty_id_rejected(self) -> None:
        with pytest.raises(ValueError, match="dataset_id"):
            _spec(dataset_id="  ")


class TestLocalOnlyResolution:
    def test_resolves_under_env_root(self, tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
        monkeypatch.setenv("SYNTH_DATASET_ROOT", str(tmp_path))
        reg = DatasetRegistry()
        reg.register(_spec(relative_subpath="sessions/a"))
        assert reg.resolve("synth") == tmp_path / "sessions" / "a"

    def test_missing_env_fails_closed_no_download(self, monkeypatch) -> None:  # type: ignore[no-untyped-def]
        monkeypatch.delenv("SYNTH_DATASET_ROOT", raising=False)
        reg = DatasetRegistry()
        reg.register(_spec())
        with pytest.raises(DatasetNotFoundError):
            reg.resolve("synth")

    def test_url_root_rejected(self, monkeypatch) -> None:  # type: ignore[no-untyped-def]
        monkeypatch.setenv("SYNTH_DATASET_ROOT", "https://example.invalid/data")
        reg = DatasetRegistry()
        reg.register(_spec())
        with pytest.raises(LocalOnlyError):
            reg.resolve("synth")

    def test_subpath_traversal_rejected(self, tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
        monkeypatch.setenv("SYNTH_DATASET_ROOT", str(tmp_path))
        reg = DatasetRegistry()
        reg.register(_spec(relative_subpath="../escape"))
        with pytest.raises(LocalOnlyError):
            reg.resolve("synth")


class TestHoldGuards:
    def test_held_spec_blocks_resolve_by_default(self, tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
        monkeypatch.setenv("SYNTH_DATASET_ROOT", str(tmp_path))
        reg = DatasetRegistry()
        reg.register(_spec(hold_reason="license review pending #16461"))
        with pytest.raises(HeldDatasetError, match="license review"):
            reg.resolve("synth")
        assert reg.is_held("synth") is True
        assert reg.resolve("synth", allow_held=True) == tmp_path

    def test_default_registry_holds_raw_multisense(self) -> None:
        reg = build_default_registry()
        assert reg.is_held("multisense_golf_raw") is True
        assert reg.is_held("golden_swing_synthetic") is False


class TestDenylist:
    def test_archive_and_binary_artifacts_denied(self) -> None:
        paths = ["data/raw/dump.zip", "data/x.NPY", "ok/swing.json", "notes.md"]
        violations = find_denylist_violations(paths)
        assert violations == ["data/raw/dump.zip", "data/x.NPY"]

    def test_sink_rejects_denylisted_name(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        sink = ArtifactSink(tmp_path)
        with pytest.raises(DenylistViolationError):
            sink.write_bytes("pack.tar.gz", b"x")


class TestArtifactSink:
    def test_write_roundtrip_with_hash_manifest(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        sink = ArtifactSink(tmp_path)
        record = sink.write_bytes("run/a.json", b'{"ok": true}')
        assert record.size == len(b'{"ok": true}')
        assert len(record.sha256) == 64
        assert (tmp_path / "run" / "a.json").read_bytes() == b'{"ok": true}'
        assert sink.manifest()["run/a.json"] == record.sha256
        assert not list((tmp_path / "run").glob("*.tmp"))

    def test_traversal_rejected(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        sink = ArtifactSink(tmp_path)
        with pytest.raises(LocalOnlyError):
            sink.write_bytes("../escape.txt", b"x")

    def test_absolute_path_rejected(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        sink = ArtifactSink(tmp_path)
        with pytest.raises(LocalOnlyError):
            sink.write_bytes(str(tmp_path / "abs.txt"), b"x")


class TestGoldenSwing:
    def test_deterministic_and_hash_pinned(self) -> None:
        first = golden_swing()
        assert golden_swing() == first
        assert golden_swing_sha256() == GOLDEN_SWING_SHA256
        assert len(first["timestamps_s"]) >= 2
        assert first["units"] == "SI"
        assert first["frame"] == "Z-up"
        joints = first["joints"]
        assert all(len(p) == 3 for p in joints["pelvis"])
        assert len(joints["pelvis"]) == len(first["timestamps_s"])
