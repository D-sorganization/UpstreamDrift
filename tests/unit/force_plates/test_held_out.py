"""Synthetic independent clocks, rotated plate and one paired shot."""

import hashlib
import json
import math
from pathlib import Path

import pytest

from src.shared.python.force_plates.held_out import main

pytestmark = pytest.mark.unit


@pytest.fixture
def trial(tmp_path: Path) -> list[str]:
    capture, frozen, plate, shot = [
        tmp_path / name for name in ("motion", "run.json", "p.csv", "s.csv")
    ]
    capture.write_bytes(b"synthetic kinematics")
    shot.write_text(
        "id,club [m/s],path [deg],face [deg],attack [deg],ball [m/s],launch [deg],spin [rpm],carry [m]\nA,40,2,3,-1,60,12,3000,200\n"
    )
    rows = ["id,clock [s],fx [N],fy [N],fz [N],x [m],y [m],mz [N*m]"]
    model = []
    for i in range(-51, 22):
        load = 800 - abs(i)
        rows.append(f"A,{2 + i / 100},10,0,{load},0.1,0,5")
        model.append([1 + i / 100, 0, 10, load, 1, 0.1, 5])
    plate.write_text("\n".join(rows))
    frozen.write_text(
        json.dumps(
            {
                "capture_sha256": hashlib.sha256(capture.read_bytes()).hexdigest(),
                "swing": "A",
                "calibration": ["B"],
                "fit": "kinematics_only",
                "weight_n": 800,
                "model": model,
                "shot": [40, 2, 3, -1, 60, 12, 3000, 200],
                "capture_impact": [1, 0.003],
                "plate_impact": [2, 0.004],
                "yaw_rad": math.pi / 2,
                "origin_m": [1, 0, 0],
                "plate_columns": {"time": "clock"},
                "shot_columns": {},
            }
        )
    )
    return [
        str(capture),
        str(plate),
        str(shot),
        str(frozen),
        hashlib.sha256(frozen.read_bytes()).hexdigest(),
    ]


def test_registered(trial, capsys):
    main(trial)
    report = json.loads(capsys.readouterr().out)
    assert report["passed"]
    assert report["offset_s"] == -1
    assert report["sigma_s"] == pytest.approx(0.005)
    assert max(report["errors"].values()) < 1e-9


@pytest.mark.parametrize(
    ("index", "old", "new"),
    [
        (1, "[N]", "[kg]"),
        (2, "[m/s]", "[mph]"),
        (2, "face", "other"),
        (1, "clock", "other"),
        (2, "A,", "B,"),
        (1, "10,0", "nan,0"),
        (0, "synthetic", "different"),
        (3, "800", "900"),
    ],
)
def test_refuse(trial, index, old, new):
    path = Path(trial[index])
    path.write_text(path.read_text().replace(old, new))
    with pytest.raises(ValueError):
        main(trial)


def test_failed_metrics(trial, capsys):
    plate, shot = map(Path, trial[1:3])
    plate.write_text(plate.read_text().replace(",10,0,", ",110,0,"))
    shot.write_text(shot.read_text().replace("3000", "3500"))
    main(trial)
    report = json.loads(capsys.readouterr().out)
    assert not report["passed"]
    assert report["errors"]["force_pct_bw"] == pytest.approx(12.5)
    assert report["errors"]["spin"] == 500


@pytest.mark.parametrize(
    "change",
    [
        {"calibration": ["A"]},
        {"fit": "measured"},
        {"plate_impact": [3, 0.004]},
        {"capture_impact": [1, -1]},
        {"shot": [1]},
        {"shot_columns": {"club": "ball"}},
    ],
)
def test_invalid_declaration(trial, change):
    path = Path(trial[3])
    path.write_text(json.dumps(json.loads(path.read_text()) | change))
    trial[4] = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        main(trial)


def test_peak_cop_and_moment(trial, capsys):
    path = Path(trial[1])
    path.write_text(
        path.read_text().replace(",0.1,0,5", ",0.13,0,11").replace(",797,", ",900,")
    )
    main(trial)
    errors = json.loads(capsys.readouterr().out)["errors"]
    assert errors["peak_ms"] == 30
    assert errors["cop_mm"] == pytest.approx(30)
    assert errors["free_nm"] == pytest.approx(6)
