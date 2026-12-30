"""Batch cohort conversion uses the shared capture parsers."""

from pathlib import Path

import numpy as np
import pytest

from .test_swinglab_parsers import _make_c3d, _make_rw3

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def test_cohort_batch_uses_si_units_and_never_differences_across_gaps(
    tmp_path: Path,
) -> None:
    import json

    from src.motion_capture.swinglab_cohort import build_cohort

    points = np.array([[[0, 0, 0]], [[1, 0, 0]], [[10, 0, 0]], [[20, 0, 0]]])
    (tmp_path / "one.rw3").write_text(_make_rw3(points, ("Club",)), encoding="utf8")
    (tmp_path / "two.c3d").write_bytes(_make_c3d(points * 10, ("Club",), occ=(2, 0)))
    index = tmp_path / "index.csv"
    header = "file,player,group,club,Force (N)\n"
    index.write_text(header + "one.rw3,A,Pro,Iron,12\ntwo.c3d,B,Low,Wood,\n")
    data = json.loads(build_cohort(index))
    assert data["version"] == 1
    first, second = data["captures"]
    assert first["metrics"]["Club peak speed (m/s)"] == pytest.approx(12)
    assert second["metrics"]["Club peak speed (m/s)"] == pytest.approx(1.2)
    assert first["metrics"]["Reported · Force (N)"] == 12
    assert "file" not in first and second["player"] == "B"
    index.write_text(header + "one.rw3,A,Pro,Iron,inf\n")
    with pytest.raises(ValueError):
        build_cohort(index)


def test_cohort_rejects_index_without_two_usable_metrics(tmp_path: Path) -> None:
    from src.motion_capture.swinglab_cohort import build_cohort

    (tmp_path / "gap.c3d").write_bytes(
        _make_c3d(np.zeros((2, 1, 3)), ("Club",), occ=(0, 0))
    )
    index = tmp_path / "index.csv"
    index.write_text("file,player,group,club\ngap.c3d,A,Pro,Iron\n")
    with pytest.raises(ValueError, match="two metrics"):
        build_cohort(index)


@pytest.mark.parametrize("capture", ["duplicate.c3d", "reserved.rw3"])
def test_cohort_rejects_ambiguous_speed_metrics(tmp_path: Path, capture: str) -> None:
    from src.motion_capture.swinglab_cohort import build_cohort

    points = np.array([[[0, 0, 0], [0, 0, 0]], [[1, 0, 0], [3, 0, 0]]])
    (tmp_path / "duplicate.c3d").write_bytes(_make_c3d(points, ("Club", "Club ")))
    (tmp_path / "reserved.rw3").write_text(
        _make_rw3(points, ("Club", "Reported · Club")), encoding="utf8"
    )
    index = tmp_path / "index.csv"
    index.write_text(
        f"file,player,group,club,Club peak speed (m/s)\n{capture},A,Pro,Iron,7\n"
    )
    with pytest.raises(ValueError, match="Ambiguous marker"):
        build_cohort(index)
