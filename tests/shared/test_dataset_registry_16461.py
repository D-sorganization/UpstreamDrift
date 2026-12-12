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
    find_held_content_violations,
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

    def test_registration_fails_closed(self) -> None:
        reg = DatasetRegistry()
        reg.register(_spec())
        with pytest.raises(ValueError, match="duplicate"):
            reg.register(_spec())
        with pytest.raises(UnknownDatasetError):
            reg.get("nope")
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

    def test_default_registry_holds_permission_only_golfpose(self) -> None:
        reg = build_default_registry()
        assert reg.is_held("golfpose_nycu_local") is True
        assert "permission" in reg.get("golfpose_nycu_local").hold_reason.lower()
        with pytest.raises(HeldDatasetError):
            reg.resolve("golfpose_nycu_local")

    def test_multisense_hold_cleared_after_exact_cc0_verification(self) -> None:
        # CC0-1.0 coverage verified 2026-12-11 through the Harvard Dataverse API:
        # dataset license CC0 1.0, 34 files, no per-file license overrides and
        # no terms of use. Evidence is recorded in docs/legal/licenses.md.
        reg = build_default_registry()
        assert reg.is_held("multisense_golf_raw") is False
        assert reg.is_held("golden_swing_synthetic") is False


class TestDenylist:
    def test_archive_and_binary_artifacts_denied(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        paths = ["data/raw/dump.zip", "data/x.NPY", "ok/swing.json", "notes.md"]
        assert find_denylist_violations(paths) == ["data/raw/dump.zip", "data/x.NPY"]
        with pytest.raises(DenylistViolationError):
            ArtifactSink(tmp_path).write_bytes("pack.tar.gz", b"x")


class TestHeldPackageContent:
    def test_held_dataset_payloads_are_flagged(self) -> None:
        held = [
            "src/engines/physics_engines/pinocchio/data/club_swing_dataset/GW_ProV1.mat",
            "src/engines/physics_engines/pinocchio/data/club_swing_dataset/Old Revs/TW_wiffle_data.mat",
            "src/engines/physics_engines/pinocchio/data/club_swing_dataset/.MATLABDriveTag",
        ]
        assert find_held_content_violations(held) == held

    def test_sdist_root_prefix_is_detected(self) -> None:
        name = (
            "upstream_drift-2.1.3/src/engines/physics_engines/pinocchio/data/"
            "club_swing_dataset/TW_ProV1.mat"
        )
        assert find_held_content_violations([name]) == [name]

    def test_non_held_matlab_assets_are_not_flagged(self) -> None:
        paths = [
            "src/engines/Simscape_Multibody_Models/2D_Golf_Model/matlab/Tables/BASE.mat",
            "src/engines/physics_engines/pinocchio/data/club_swing_dataset/ClubDataGUI_v2.m",
            "src/engines/physics_engines/pinocchio/data/club_swing_dataset/__init__.py",
            "src/shared/python/dataset_tools/registry.py",
        ]
        assert find_held_content_violations(paths) == []


class TestDenylistScript:
    def test_script_cli_exit_codes(self) -> None:
        import subprocess
        import sys
        from pathlib import Path

        script = (
            Path(__file__).resolve().parents[2]
            / "scripts"
            / "check_dataset_denylist.py"
        )
        clean = subprocess.run(
            [sys.executable, str(script), "ok/swing.json"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert clean.returncode == 0, clean.stderr
        denied = subprocess.run(
            [sys.executable, str(script), "data/raw/dump.zip"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert denied.returncode == 1
        assert "dump.zip" in denied.stdout


class TestArtifactSink:
    def test_write_roundtrip_with_hash_manifest(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        sink = ArtifactSink(tmp_path)
        record = sink.write_bytes("run/a.json", b'{"ok": true}')
        assert record.size == len(b'{"ok": true}')
        assert len(record.sha256) == 64
        assert (tmp_path / "run" / "a.json").read_bytes() == b'{"ok": true}'
        assert sink.manifest()["run/a.json"] == record.sha256
        assert not list((tmp_path / "run").glob("*.tmp"))

    def test_traversal_and_absolute_rejected(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        sink = ArtifactSink(tmp_path)
        with pytest.raises(LocalOnlyError):
            sink.write_bytes("../escape.txt", b"x")
        with pytest.raises(LocalOnlyError):
            sink.write_bytes(str(tmp_path / "abs.txt"), b"x")

    def test_dot_name_and_url_root_rejected_without_tmp_leak(
        self,
        tmp_path,
        monkeypatch,  # type: ignore[no-untyped-def]
    ) -> None:
        from pathlib import Path

        with pytest.raises(LocalOnlyError):
            ArtifactSink(Path("https://example.com/data"))
        sink = ArtifactSink(tmp_path / "sink")
        for bad in (".", "sub/..", "https://example.com/a.json"):
            with pytest.raises(LocalOnlyError):
                sink.write_bytes(bad, b"x")
        assert not (tmp_path / "sink.tmp").exists()

        # Simulate replace failure and verify .tmp is cleaned up.
        def _boom(self, target):  # type: ignore[no-untyped-def]
            raise OSError("disk full")

        monkeypatch.setattr(Path, "replace", _boom)
        with pytest.raises(OSError, match="disk full"):
            sink.write_bytes("ok.json", b"x")
        assert not (tmp_path / "sink" / "ok.json.tmp").exists()


class TestDenylistGitGuard:
    def test_git_diff_failure_fails_closed_and_ignores_deletions(
        self,
        monkeypatch,  # type: ignore[no-untyped-def]
    ) -> None:
        import subprocess
        from types import SimpleNamespace

        import scripts.check_dataset_denylist as mod

        calls: list[list[str]] = []

        def _fake_run(cmd, **kwargs):  # type: ignore[no-untyped-def]
            calls.append(list(cmd))
            return SimpleNamespace(returncode=128, stdout="", stderr="bad revision")

        monkeypatch.setattr(subprocess, "run", _fake_run)
        assert mod.main([]) == 2
        assert "--diff-filter=d" in calls[0]


class TestGoldenSwing:
    def test_deterministic_and_hash_pinned(self) -> None:
        first = golden_swing()
        assert golden_swing() == first
        assert len(GOLDEN_SWING_SHA256) == 64
        assert (
            GOLDEN_SWING_SHA256
            == "92cd2fea19db817e513af5b99ca45087099104f534f7a35e889a2803315f74f7"
        )
        assert golden_swing_sha256() == GOLDEN_SWING_SHA256
        assert len(first["timestamps_s"]) >= 2
        assert first["units"] == "SI"
        assert first["frame"] == "Z-up"
        joints = first["joints"]
        assert all(len(p) == 3 for p in joints["pelvis"])
        assert len(joints["pelvis"]) == len(first["timestamps_s"])
