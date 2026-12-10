"""ud-swing CLI contract tests (UD-16462)."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from src.shared.python.motion_datasets.canonical import CanonicalSwingTrajectory
from src.shared.python.motion_datasets.cli import (
    EXIT_ERROR,
    EXIT_OK,
    EXIT_POLICY,
    build_parser,
    main,
)
from tests.shared.python.motion_datasets.builders import (
    sample_trajectory as build_sample_trajectory,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


@pytest.fixture()
def trajectory_json(
    sample_trajectory: CanonicalSwingTrajectory, tmp_path: Path
) -> Path:
    """Write the sample trajectory as canonical JSON next to the test."""
    path = tmp_path / "swing.json"
    path.write_text(json.dumps(sample_trajectory.to_dict(), indent=2), encoding="utf-8")
    return path


class TestParser:
    """The parser exposes the documented ud-swing surface."""

    def test_prog_is_ud_swing(self) -> None:
        assert build_parser().prog == "ud-swing"

    def test_inspect_subcommand_parses(self) -> None:
        args = build_parser().parse_args(["inspect", "trajectory.json"])
        assert args.command == "inspect"
        assert args.trajectory == "trajectory.json"

    def test_missing_subcommand_is_a_usage_error(self) -> None:
        with pytest.raises(SystemExit) as excinfo:
            build_parser().parse_args([])
        assert excinfo.value.code != 0


class TestInspectCommand:
    """`ud-swing inspect` validates, reports and never invents output."""

    def test_writes_html_and_returns_zero(
        self, trajectory_json: Path, tmp_path: Path
    ) -> None:
        out = tmp_path / "report.html"
        assert main(["inspect", str(trajectory_json), "--out", str(out)]) == EXIT_OK
        text = out.read_text(encoding="utf-8")
        assert text.startswith("<!DOCTYPE html>")
        assert "synthetic_swing_v1" in text

    def test_default_output_path_sits_next_to_input(
        self, trajectory_json: Path
    ) -> None:
        assert main(["inspect", str(trajectory_json)]) == EXIT_OK
        assert trajectory_json.with_suffix(".inspect.html").is_file()

    def test_stdout_output(
        self, trajectory_json: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert main(["inspect", str(trajectory_json), "--out", "-"]) == EXIT_OK
        assert capsys.readouterr().out.startswith("<!DOCTYPE html>")

    def test_json_summary(
        self,
        trajectory_json: Path,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        out = tmp_path / "report.html"
        code = main(["inspect", str(trajectory_json), "--out", str(out), "--json"])
        assert code == EXIT_OK
        summary = json.loads(capsys.readouterr().out)
        expected = build_sample_trajectory()
        assert summary["sha256"] == expected.canonical_sha256()
        assert summary["keypoint_frames"] == expected.keypoints.time_s.size
        assert summary["frame_id"] == "z_up_rh"
        assert summary["html_path"] == str(out)

    def test_json_with_stdout_html_is_a_usage_error(
        self, trajectory_json: Path
    ) -> None:
        with pytest.raises(SystemExit) as excinfo:
            main(["inspect", str(trajectory_json), "--out", "-", "--json"])
        assert excinfo.value.code == 2

    def test_title_flag(self, trajectory_json: Path, tmp_path: Path) -> None:
        out = tmp_path / "report.html"
        code = main(
            ["inspect", str(trajectory_json), "--out", str(out), "--title", "Driver"]
        )
        assert code == EXIT_OK
        assert "Driver" in out.read_text(encoding="utf-8")

    def test_fail_on_warning_returns_policy_exit(
        self, sample_trajectory: CanonicalSwingTrajectory, tmp_path: Path
    ) -> None:
        bare = dataclasses.replace(sample_trajectory, force_plates=None)
        path = tmp_path / "bare.json"
        path.write_text(json.dumps(bare.to_dict()), encoding="utf-8")
        out = tmp_path / "bare.html"
        assert (
            main(
                [
                    "inspect",
                    str(path),
                    "--out",
                    str(out),
                    "--fail-on",
                    "warning",
                ]
            )
            == EXIT_POLICY
        )
        assert out.is_file()

    def test_fail_on_warning_passes_for_clean_input(
        self, trajectory_json: Path, tmp_path: Path
    ) -> None:
        out = tmp_path / "report.html"
        assert (
            main(
                [
                    "inspect",
                    str(trajectory_json),
                    "--out",
                    str(out),
                    "--fail-on",
                    "warning",
                ]
            )
            == EXIT_OK
        )


class TestErrorPaths:
    """Bad input fails closed and never leaves a partial artifact."""

    def test_missing_file_returns_error(self, tmp_path: Path) -> None:
        assert main(["inspect", str(tmp_path / "absent.json")]) == EXIT_ERROR

    def test_invalid_json_returns_error(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        path = tmp_path / "broken.json"
        path.write_text("{not json", encoding="utf-8")
        assert main(["inspect", str(path)]) == EXIT_ERROR
        assert "error" in capsys.readouterr().err.lower()

    def test_schema_violation_returns_error_and_writes_nothing(
        self,
        sample_trajectory: CanonicalSwingTrajectory,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        payload = sample_trajectory.to_dict()
        payload["frame_id"] = "y_up_rh"
        path = tmp_path / "bad_frame.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        out = tmp_path / "bad_frame.html"
        assert main(["inspect", str(path), "--out", str(out)]) == EXIT_ERROR
        assert not out.exists()
        assert "error" in capsys.readouterr().err.lower()

    def test_unknown_top_level_key_returns_error(
        self, sample_trajectory: CanonicalSwingTrajectory, tmp_path: Path
    ) -> None:
        payload = sample_trajectory.to_dict()
        payload["extra"] = True
        path = tmp_path / "extra.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        assert main(["inspect", str(path)]) == EXIT_ERROR

    def test_unwritable_output_returns_error(
        self, trajectory_json: Path, tmp_path: Path
    ) -> None:
        assert main(["inspect", str(trajectory_json), "--out", str(tmp_path)]) == (
            EXIT_ERROR
        )
