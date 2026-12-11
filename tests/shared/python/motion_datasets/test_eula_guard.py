"""EULA leak scanner tests for the NYCU GolfPose guard (UD-16431)."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.shared.python.motion_datasets import eula_guard
from src.shared.python.motion_datasets.eula_guard import (
    EulaLeak,
    _changed_paths,
    find_eula_leaks,
    main,
    scan_paths,
    scan_payloads,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

HDF5_MAGIC = b"\x89HDF\r\n\x1a\n" + b"\x00" * 8


class TestPathScanner:
    """Only GolfPose-named paths with a protected suffix are leaks."""

    @pytest.mark.parametrize(
        "path",
        [
            "data/NYCU_GolfPose/raw/capture.mp4",
            "datasets/nycu-golf/annotations.pkl",
            "cache/golf_pose/subject01.npz",
        ],
    )
    def test_identity_named_protected_payload_is_a_leak(self, path: str) -> None:
        leaks = scan_paths([path])
        assert len(leaks) == 1
        assert isinstance(leaks[0], EulaLeak)
        assert leaks[0].path == path

    @pytest.mark.parametrize(
        "path",
        [
            "src/shared/python/motion_datasets/golfpose_contract.py",
            "docs/golfpose_v1_contract.md",
            "src/engines/mujoco/docker/humanoid_golf.mp4",
            "data/cmu_mocap/subject_64/64_01.c3d",
        ],
    )
    def test_unprotected_or_unrelated_path_is_clean(self, path: str) -> None:
        assert scan_paths([path]) == ()


class TestPayloadScanner:
    """Magic bytes catch a protected container even with a renamed suffix."""

    def test_renamed_hdf5_payload_is_a_leak(self, tmp_path: Path) -> None:
        target = tmp_path / "golfpose" / "capture.bin"
        target.parent.mkdir()
        target.write_bytes(HDF5_MAGIC)
        leaks = scan_payloads(["golfpose/capture.bin"], tmp_path)
        assert len(leaks) == 1
        assert "HDF5" in leaks[0].reason

    def test_unrelated_binary_is_clean(self, tmp_path: Path) -> None:
        target = tmp_path / "assets" / "notes.txt"
        target.parent.mkdir()
        target.write_bytes(b"plain text payload with no container magic\n")
        assert scan_payloads(["assets/notes.txt"], tmp_path) == ()

    def test_payload_magic_is_decoupled_from_identity_token(
        self, tmp_path: Path
    ) -> None:
        target = tmp_path / "assets" / "body.bin"
        target.parent.mkdir()
        target.write_bytes(HDF5_MAGIC)
        leaks = scan_payloads(["assets/body.bin"], tmp_path)
        assert len(leaks) == 1
        assert "HDF5" in leaks[0].reason

    def test_mp4_signature_is_detected(self, tmp_path: Path) -> None:
        target = tmp_path / "golfpose_capture.dat"
        target.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 4)
        leaks = scan_payloads(["golfpose_capture.dat"], tmp_path)
        assert len(leaks) == 1
        assert "MP4" in leaks[0].reason

    def test_matlab_signature_is_detected(self, tmp_path: Path) -> None:
        target = tmp_path / "golfpose_annotations.dat"
        target.write_bytes(b"MATLAB 5.0 MAT-file, Platform: GLNXA64" + b"\x00" * 8)
        leaks = scan_payloads(["golfpose_annotations.dat"], tmp_path)
        assert len(leaks) == 1
        assert "MATLAB" in leaks[0].reason

    def test_missing_file_is_skipped(self, tmp_path: Path) -> None:
        assert scan_payloads(["golfpose/missing.h5"], tmp_path) == ()


class TestCombinedScanner:
    """The combined scan reports path and payload leaks once each."""

    def test_find_eula_leaks_combines_both_scanners(self, tmp_path: Path) -> None:
        target = tmp_path / "golfpose" / "renamed.bin"
        target.parent.mkdir()
        target.write_bytes(HDF5_MAGIC)
        leaks = find_eula_leaks(
            ["golfpose/raw.mp4", "golfpose/renamed.bin", "src/module.py"], tmp_path
        )
        assert {leak.path for leak in leaks} == {
            "golfpose/raw.mp4",
            "golfpose/renamed.bin",
        }

    def test_main_returns_one_on_a_leak(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert main(["golfpose/raw.mp4"]) == 1
        assert "EULA leak" in capsys.readouterr().out

    def test_main_returns_zero_when_clean(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert main(["src/module.py"]) == 0
        assert "clean" in capsys.readouterr().out


def _tar_bytes() -> bytes:
    header = bytearray(512)
    header[257:262] = b"ustar"
    return bytes(header)


class TestCompoundSuffixScanner:
    """A protected suffix anywhere in the name is caught, not only last."""

    @pytest.mark.parametrize(
        "path",
        [
            "data/golfpose_capture.tar.gz",
            "data/golfpose_capture.mp4.bak",
            "data/golfpose_capture.h5.bin",
            "data/golfpose_capture.npz.zip",
        ],
    )
    def test_compound_protected_suffix_is_a_leak(self, path: str) -> None:
        assert len(scan_paths([path])) == 1

    @pytest.mark.parametrize(
        "path",
        [
            "data/golfpose_capture_notes.md",
            "docs/golfpose_v1.md.txt",
        ],
    )
    def test_compound_unprotected_suffix_is_clean(self, path: str) -> None:
        assert scan_paths([path]) == ()


class TestExtendedPayloadMagics:
    """Renamed containers are caught by magic even without identity tokens."""

    @pytest.mark.parametrize(
        ("payload", "label"),
        [
            (b"\x80\x03\x95\x05\x00\x00\x00\x00\x00\x00\x00.", "pickle"),
            (b"7z\xbc\xaf'\x1c\x00\x04" + b"\x00" * 8, "7z"),
            (_tar_bytes(), "tar"),
            (b"RIFF\x24\x08\x00\x00AVI " + b"\x00" * 8, "AVI"),
            (b"\x1a\x45\xdf\xa3" + b"\x00" * 28, "Matroska"),
            (
                b"version https://git-lfs.github.com/spec/v1\n"
                b"oid sha256:0123456789abcdef0123456789abcdef"
                b"0123456789abcdef0123456789abcdef\nsize 1234\n",
                "Git LFS",
            ),
        ],
    )
    def test_extended_magic_is_a_leak(
        self, tmp_path: Path, payload: bytes, label: str
    ) -> None:
        target = tmp_path / "assets" / "capture.bin"
        target.parent.mkdir()
        target.write_bytes(payload)
        leaks = scan_payloads(["assets/capture.bin"], tmp_path)
        assert len(leaks) == 1
        assert label.lower() in leaks[0].reason.lower()


class TestChangedPathsFailClosed:
    """An unresolvable base ref is an error, never a clean empty scan."""

    def test_missing_base_ref_raises(self) -> None:
        with pytest.raises(RuntimeError, match="base ref"):
            _changed_paths("refs/heads/does-not-exist-16513")

    def test_blank_base_ref_raises(self) -> None:
        with pytest.raises(RuntimeError, match="base ref"):
            _changed_paths("  ")

    def test_main_returns_two_when_changed_paths_fail(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        def _raise(base_ref: str = "origin/main") -> list[str]:
            raise RuntimeError("base ref 'origin/main' is not resolvable")

        monkeypatch.setattr(eula_guard, "_changed_paths", _raise)
        assert main([]) == 2
        assert "scan error" in capsys.readouterr().err
