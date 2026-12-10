"""ud-swing inspect HTML inspector contract tests (UD-16462)."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from src.shared.python.motion_datasets.canonical import CanonicalSwingTrajectory
from src.shared.python.motion_datasets.inspect_html import (
    InspectFindingV1,
    inspect_trajectory,
    render_inspect_html,
    write_inspect_html,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def _svg(html: str) -> str:
    start = html.index("<svg")
    return html[start : html.index("</svg>", start)]


class TestFindings:
    """Findings summarize the trajectory without inventing data."""

    def test_info_findings_for_a_valid_trajectory(
        self, sample_trajectory: CanonicalSwingTrajectory
    ) -> None:
        findings = inspect_trajectory(sample_trajectory)
        codes = {finding.code for finding in findings}
        assert "MDS-I001" in codes
        assert "MDS-I002" in codes
        assert all(isinstance(finding, InspectFindingV1) for finding in findings)
        assert all(finding.severity == "info" for finding in findings)

    def test_warns_when_force_plates_are_absent(
        self, sample_trajectory: CanonicalSwingTrajectory
    ) -> None:
        bare = dataclasses.replace(sample_trajectory, force_plates=None)
        codes = {finding.code for finding in inspect_trajectory(bare)}
        assert "MDS-W001" in codes

    def test_warns_when_confidence_is_absent(
        self, sample_trajectory: CanonicalSwingTrajectory
    ) -> None:
        no_confidence = dataclasses.replace(
            sample_trajectory,
            keypoints=dataclasses.replace(sample_trajectory.keypoints, confidence=None),
        )
        codes = {finding.code for finding in inspect_trajectory(no_confidence)}
        assert "MDS-W002" in codes

    def test_warns_on_low_confidence_samples(
        self, sample_trajectory: CanonicalSwingTrajectory
    ) -> None:
        confidence = sample_trajectory.keypoints.confidence.copy()  # type: ignore[union-attr]
        confidence[0, 0] = 0.2
        low = dataclasses.replace(
            sample_trajectory,
            keypoints=dataclasses.replace(
                sample_trajectory.keypoints, confidence=confidence
            ),
        )
        codes = {finding.code for finding in inspect_trajectory(low)}
        assert "MDS-W003" in codes

    def test_summary_reports_frames_and_duration(
        self, sample_trajectory: CanonicalSwingTrajectory
    ) -> None:
        summary = next(
            finding
            for finding in inspect_trajectory(sample_trajectory)
            if finding.code == "MDS-I001"
        )
        assert "5 keypoint frames" in summary.message
        assert "96.0 Hz" in summary.message


class TestRendering:
    """The inspector is deterministic, self-contained and escaped."""

    def test_is_a_complete_self_contained_document(
        self, sample_trajectory: CanonicalSwingTrajectory
    ) -> None:
        html = render_inspect_html(sample_trajectory)
        assert html.startswith("<!DOCTYPE html>")
        assert html.rstrip().endswith("</html>")
        assert "<style>" in html
        assert "<svg" in html
        lowered = html.lower()
        for forbidden in ("http://", "https://", "<script", "<link", "src=", "@import"):
            assert forbidden not in lowered

    def test_reports_identity_frame_units_and_checksum(
        self, sample_trajectory: CanonicalSwingTrajectory
    ) -> None:
        html = render_inspect_html(sample_trajectory)
        assert "synthetic_swing_v1" in html
        assert sample_trajectory.canonical_sha256() in html
        assert "Z-up" in html
        assert "canonical_swing_v1" in html
        for token in ("m", "s", "rad", "N", "kg"):
            assert f">{token}<" in html

    def test_lists_events_keypoints_and_force_plates(
        self, sample_trajectory: CanonicalSwingTrajectory
    ) -> None:
        html = render_inspect_html(sample_trajectory)
        for name in ("address", "top", "impact", "finish"):
            assert name in html
        for name in sample_trajectory.keypoints.names:
            assert name in html
        for name in ("left_plate", "right_plate"):
            assert name in html

    def test_consistent_setpoint_alt_text_for_absent_force_plates(
        self, sample_trajectory: CanonicalSwingTrajectory
    ) -> None:
        bare = dataclasses.replace(sample_trajectory, force_plates=None)
        html = render_inspect_html(bare)
        assert "No force-plate stream" in html

    def test_escapes_hostile_dataset_ids(
        self, sample_trajectory: CanonicalSwingTrajectory
    ) -> None:
        hostile = dataclasses.replace(
            sample_trajectory,
            provenance=dataclasses.replace(
                sample_trajectory.provenance,
                dataset_id='<script>alert("x")</script>&',
            ),
        )
        html = render_inspect_html(hostile)
        assert "<script>alert" not in html
        assert "&lt;script&gt;" in html
        assert "&amp;" in html

    def test_is_deterministic(
        self, sample_trajectory: CanonicalSwingTrajectory
    ) -> None:
        assert render_inspect_html(sample_trajectory) == render_inspect_html(
            sample_trajectory
        )

    def test_timestamp_only_appears_when_injected(
        self, sample_trajectory: CanonicalSwingTrajectory
    ) -> None:
        assert "2026-12-09T00:00:00Z" not in render_inspect_html(sample_trajectory)
        stamped = render_inspect_html(
            sample_trajectory, generated_utc="2026-12-09T00:00:00Z"
        )
        assert "2026-12-09T00:00:00Z" in stamped

    def test_custom_title_is_used(
        self, sample_trajectory: CanonicalSwingTrajectory
    ) -> None:
        html = render_inspect_html(sample_trajectory, title="Driver <capture>")
        assert "Driver &lt;capture&gt;" in html

    def test_svg_contains_finite_numeric_coordinates(
        self, sample_trajectory: CanonicalSwingTrajectory
    ) -> None:
        svg = _svg(render_inspect_html(sample_trajectory))
        assert "nan" not in svg.lower()
        assert "inf" not in svg.lower()

    def test_findings_are_rendered_with_severity_classes(
        self, sample_trajectory: CanonicalSwingTrajectory
    ) -> None:
        bare = dataclasses.replace(sample_trajectory, force_plates=None)
        html = render_inspect_html(bare)
        assert 'class="finding warning"' in html
        assert "MDS-W001" in html


class TestAtomicWrite:
    """write_inspect_html lands the exact document and no temp debris."""

    def test_writes_exact_content_atomically(
        self, sample_trajectory: CanonicalSwingTrajectory, tmp_path: Path
    ) -> None:
        target = tmp_path / "report.html"
        written = write_inspect_html(sample_trajectory, target)
        assert written == target
        assert target.read_text(encoding="utf-8") == render_inspect_html(
            sample_trajectory
        )
        assert [entry.name for entry in tmp_path.iterdir()] == ["report.html"]

    def test_creates_parent_directories(
        self, sample_trajectory: CanonicalSwingTrajectory, tmp_path: Path
    ) -> None:
        target = tmp_path / "nested" / "dir" / "report.html"
        write_inspect_html(sample_trajectory, target)
        assert target.is_file()

    def test_directory_target_fails(
        self, sample_trajectory: CanonicalSwingTrajectory, tmp_path: Path
    ) -> None:
        with pytest.raises(OSError):
            write_inspect_html(sample_trajectory, tmp_path)
