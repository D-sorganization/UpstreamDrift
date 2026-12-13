"""Contract tests for the MultiSenseGolf shot-outcome adapter (#16344).

MultiSenseGolf (Oh et al., Scientific Data 2026; Harvard Dataverse
doi:10.7910/DVN/LCCLLW, CC0 1.0) publishes per-swing shot outcomes in
``Documentation/Annotation Data.csv``. The headers below are copied verbatim
from that file; the rows are synthetic so no dataset bytes are committed.
"""

from __future__ import annotations

import math
from pathlib import Path

import jsonschema
import numpy as np
import pytest

from src.tools.launch_monitor_model import (
    MULTISENSE_GOLF_DATASET_ID,
    MULTISENSE_GOLF_LICENSE,
    AnalysisContextV2,
    FlexibleAnalysisRequest,
    analyze_multisense_golf_session,
    contract_v2_json_schema,
    import_multisense_golf_annotations,
    multisense_golf_analysis_context,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

HEADERS = (
    "Participant Number,Swing Number,Swing Start Time (s),Swing End Time (s),"
    "FPV Impact Frame,FPV Impact Timestamp (s),Front-View Impact Frame,"
    "Front-View Impact Timestamp (s),Timestamp Offset (s),Total Distance (m),"
    "Carry Distance (m),Ball Speed (m/s),Club Speed (m/s),Launch Angle (deg),"
    "Horizontal Launch Angle (deg),Clubface Angle (deg),Backspin (rpm),"
    "Sidespin (rpm),Lateral Distance (m)"
)
ROWS = (
    "1,1,1758243919.128,1758243922.061,-,-,68,1758243921.394,-,"
    "8.97,5.35,11.2,7.8,11.7,R 12.6,18.6,1623,57,R 2.0",
    "1,2,1758243933.028,1758243936.161,-,-,69,1758243935.328,-,"
    "10.93,5.42,11.8,9.6,8.9,L 6.0,-4.2,1248,-293,L 6.3",
    "17,1,1758250000.000,1758250003.000,-,-,70,1758250002.000,-,-,-,-,-,-,-,-,-,-,-",
    "17,2,1758250010.000,1758250013.000,-,-,71,1758250012.000,-,"
    "200.0,180.5,70.1,47.0,12.0,4.9,1.0,2500,100,L",
)


def _write(
    tmp_path: Path, headers: str = HEADERS, rows: tuple[str, ...] = ROWS
) -> Path:
    path = tmp_path / "Annotation Data.csv"
    path.write_text("﻿" + "\n".join((headers, *rows)) + "\n", encoding="utf-8")
    return path


def test_metrics_convert_to_si_with_right_positive_direction(tmp_path: Path) -> None:
    shots = import_multisense_golf_annotations(_write(tmp_path)).shots

    first, second = shots.iloc[0], shots.iloc[1]
    assert first["ball_speed"] == pytest.approx(11.2)
    assert first["club_speed"] == pytest.approx(7.8)
    assert first["carry_distance"] == pytest.approx(5.35)
    assert first["launch_angle"] == pytest.approx(math.radians(11.7))
    assert first["back_spin"] == pytest.approx(1623 * 2 * math.pi / 60)
    assert first["launch_direction"] == pytest.approx(math.radians(12.6))
    assert second["launch_direction"] == pytest.approx(math.radians(-6.0))
    assert second["side_spin"] == pytest.approx(-293 * 2 * math.pi / 60)
    assert first["status::ball_speed"] == "reported"


def test_missing_sensor_cells_stay_nan_and_flagged(tmp_path: Path) -> None:
    shots = import_multisense_golf_annotations(_write(tmp_path)).shots

    missing = shots.iloc[2]
    assert np.isnan(missing["ball_speed"])
    assert missing["status::ball_speed"] == "missing"
    assert missing["source::Ball Speed (m/s)"] == "-"


def test_unsigned_nonzero_direction_is_unparseable_not_zero(tmp_path: Path) -> None:
    shots = import_multisense_golf_annotations(_write(tmp_path)).shots

    ambiguous = shots.iloc[3]
    assert np.isnan(ambiguous["launch_direction"])
    assert ambiguous["status::launch_direction"] == "unparseable"
    assert ambiguous["source::Horizontal Launch Angle (deg)"] == "4.9"


def test_identity_and_provenance_are_preserved(tmp_path: Path) -> None:
    session = import_multisense_golf_annotations(_write(tmp_path))
    shots = session.shots

    assert list(shots["player"]) == ["P01", "P01", "P17", "P17"]
    assert list(shots["session_id"]) == [
        "multisense_golf-P01",
        "multisense_golf-P01",
        "multisense_golf-P17",
        "multisense_golf-P17",
    ]
    assert shots["shot_id"].is_unique
    assert set(shots["dataset_id"]) == {MULTISENSE_GOLF_DATASET_ID}
    assert set(shots["observation_kind"]) == {"shot"}
    assert shots["captured_at"].iloc[0].year == 2025
    assert session.metadata["license"] == MULTISENSE_GOLF_LICENSE == "CC0-1.0"
    assert session.manifest.source_units["ball_speed"] == "m/s"


def test_mismatched_unit_header_fails_closed(tmp_path: Path) -> None:
    path = _write(tmp_path, HEADERS.replace("Ball Speed (m/s)", "Ball Speed (mph)"))

    with pytest.raises(ValueError, match="unit"):
        import_multisense_golf_annotations(path)


def test_missing_required_channel_fails_closed(tmp_path: Path) -> None:
    path = _write(tmp_path, HEADERS.replace("Club Speed (m/s),", ""))

    with pytest.raises(ValueError, match="Club Speed"):
        import_multisense_golf_annotations(path)


def test_duplicate_swing_identity_fails_closed(tmp_path: Path) -> None:
    path = _write(tmp_path, rows=(ROWS[0], ROWS[0]))

    with pytest.raises(ValueError, match="duplicate"):
        import_multisense_golf_annotations(path)


def test_non_integer_swing_number_fails_closed(tmp_path: Path) -> None:
    """A swing label is not a swing identity and must not reach ``shot_id``."""
    cells = ROWS[0].split(",")
    cells[1] = "swing-1"

    with pytest.raises(ValueError, match="Swing Number"):
        import_multisense_golf_annotations(_write(tmp_path, rows=(",".join(cells),)))


def test_swing_numbers_are_canonicalized_before_identity(tmp_path: Path) -> None:
    """``01`` and ``1`` are the same published swing, not two identities."""
    first = ROWS[0].split(",")
    second = ROWS[0].split(",")
    second[1] = "01"

    with pytest.raises(ValueError, match="duplicate"):
        import_multisense_golf_annotations(
            _write(tmp_path, rows=(",".join(first), ",".join(second)))
        )


def test_non_numeric_start_time_fails_closed(tmp_path: Path) -> None:
    """A malformed start time must not silently become ``NaT``."""
    cells = ROWS[0].split(",")
    cells[2] = "not-a-timestamp"

    with pytest.raises(ValueError, match="Swing Start Time"):
        import_multisense_golf_annotations(_write(tmp_path, rows=(",".join(cells),)))


def test_negative_start_time_fails_closed(tmp_path: Path) -> None:
    """Epoch seconds before 1970 are not a MultiSenseGolf capture time."""
    cells = ROWS[0].split(",")
    cells[2] = "-5"

    with pytest.raises(ValueError, match="Swing Start Time"):
        import_multisense_golf_annotations(_write(tmp_path, rows=(",".join(cells),)))


def test_unrepresentable_start_time_fails_closed(tmp_path: Path) -> None:
    """A finite but overflowing start time must not leak a pandas OverflowError."""
    cells = ROWS[0].split(",")
    cells[2] = "1e20"

    with pytest.raises(ValueError, match="Swing Start Time"):
        import_multisense_golf_annotations(_write(tmp_path, rows=(",".join(cells),)))


def test_analysis_context_round_trips_the_v2_contract(tmp_path: Path) -> None:
    session = import_multisense_golf_annotations(_write(tmp_path))

    context = multisense_golf_analysis_context(session)
    restored = AnalysisContextV2.model_validate(context.model_dump(mode="json"))

    (source,) = restored.sources
    assert source.source_id == MULTISENSE_GOLF_DATASET_ID
    assert source.file_sha256 == session.manifest.file_sha256
    assert source.rights_status == "public_redistributable"
    assert source.session_ids == ("multisense_golf-P01", "multisense_golf-P17")
    assert restored.authority is not None
    assert restored.authority.dataset_id == MULTISENSE_GOLF_DATASET_ID
    assert restored.player_identity.identifier_column == "player"
    assert restored.source_units["back_spin"] == "rpm"


def test_non_finite_numeric_cells_are_unparseable_not_reported(
    tmp_path: Path,
) -> None:
    """``nan``/``inf`` cells must never be reported as measured values."""
    cells = ROWS[0].split(",")
    cells[11] = "inf"  # Ball Speed (m/s)
    cells[16] = "nan"  # Backspin (rpm)
    shots = import_multisense_golf_annotations(
        _write(tmp_path, rows=(",".join(cells),))
    ).shots

    first = shots.iloc[0]
    assert np.isnan(first["ball_speed"])
    assert first["status::ball_speed"] == "unparseable"
    assert np.isnan(first["back_spin"])
    assert first["status::back_spin"] == "unparseable"
    assert first["source::Ball Speed (m/s)"] == "inf"


def test_analysis_result_preserves_dataset_id_and_matches_v2_schema(
    tmp_path: Path,
) -> None:
    """The v2 envelope keeps MultiSenseGolf lineage and validates as published."""
    session = import_multisense_golf_annotations(_write(tmp_path))
    request = FlexibleAnalysisRequest(
        outcome="ball_speed",
        predictors=("club_speed",),
        analysis_mode="correlation",
        min_samples=3,
    )

    result = analyze_multisense_golf_session(session, request)

    assert result.lineage.authority is not None
    assert result.lineage.authority.dataset_id == MULTISENSE_GOLF_DATASET_ID
    (source,) = result.lineage.sources
    assert source.file_sha256 == session.manifest.file_sha256
    assert source.session_ids == ("multisense_golf-P01", "multisense_golf-P17")
    assert result.order_evidence.trust_level == "source_reported"
    assert result.order_evidence.order_column == "captured_at"
    assert result.order_evidence.order_kind == "timestamp"
    jsonschema.validate(result.model_dump(mode="json"), contract_v2_json_schema())


def test_analysis_rejects_a_session_not_imported_from_multisense_golf(
    tmp_path: Path,
) -> None:
    session = import_multisense_golf_annotations(_write(tmp_path))
    session.metadata.pop("dataset_id")
    request = FlexibleAnalysisRequest(
        outcome="ball_speed",
        predictors=("club_speed",),
        analysis_mode="correlation",
        min_samples=3,
    )

    with pytest.raises(ValueError, match="MultiSenseGolf"):
        analyze_multisense_golf_session(session, request)
