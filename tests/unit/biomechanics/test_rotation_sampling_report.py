"""End-to-end sampling report tests with synthetic canonical JSON."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.shared.python.biomechanics.rotation_sampling_report import main

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def _arguments(tmp_path: Path, *, gap: bool = False) -> list[str]:
    args = []
    for key, hz in (("reference", 360), ("swing", 240)):
        t = np.arange(-hz // 4, hz // 4 + 1) / hz
        path = tmp_path / (key + "-private.json")
        angles = 20 * t - 30 * t**3
        r: list[object] = [
            m.tolist()
            for m in Rotation.from_euler("Z", angles.reshape(-1, 1)).as_matrix()
        ]
        if gap and key == "reference":
            r[hz // 4 - 5] = [[None] * 3 for _ in range(3)]
        path.write_text(
            json.dumps(
                {
                    "times": t.tolist(),
                    "source": "<script>private()</script>",
                    "world_frame": "lab",
                    "segments": {
                        "club": {
                            "positions": np.zeros((len(t), 3)).tolist(),
                            "rotations": r,
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        args.extend(["--" + key, str(path), "--" + key + "-frame", str(hz // 4)])
    return args


def test_report_summarizes_each_clock_without_copying_identifiers(
    tmp_path: Path,
) -> None:
    target = tmp_path / "lesson.html"
    args = _arguments(tmp_path) + ["--output", str(target)]
    assert main(args) == 0
    html = target.read_text(encoding="utf-8")
    assert "6 of 6" in html and "360 Hz" in html and "240 Hz" in html
    assert "120 Hz" in html and "75 ms" in html
    assert "private" not in html.lower() and "<script" not in html
    assert "Hold Frame Time" in html and "Find Peak Again" in html
    assert "−" in html and "ms" in html
    with pytest.raises(SystemExit):
        main(args)
    assert html == target.read_text(encoding="utf-8")


def test_csv_has_all_start_offsets_and_preserves_missing_measurements(
    tmp_path: Path,
) -> None:
    target = tmp_path / "sampling.csv"
    args = _arguments(tmp_path, gap=True) + [
        "--output",
        str(target),
        "--hz",
        "60",
        "--lead-ms",
        "50",
    ]
    main(args)
    with target.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 10
    assert [int(row["offset_samples"]) for row in rows] == [*range(6), *range(4)]
    assert all(row["shared_hz"] == "60" and row["lead_ms"] == "50" for row in rows)
    assert all(row["native_half_ms"] == row["fixed_half_ms"] == "" for row in rows[:6])
    assert all(-50 < float(row["fixed_half_ms"]) < 0 for row in rows[6:])
    assert "private" not in target.read_text(encoding="utf-8")
    html = tmp_path / "missing.html"
    main([*args[: args.index("--output")], "--output", str(html)])
    text = html.read_text(encoding="utf-8")
    assert "0 of 6" in text and "Unavailable" in text and "nan" not in text.lower()


@pytest.mark.parametrize("reason", ["malformed", "clock", "extension"])
def test_invalid_input_never_leaves_partial_output(tmp_path: Path, reason: str) -> None:
    args = _arguments(tmp_path)
    target = tmp_path / ("t.txt" if reason == "extension" else "t.html")
    if reason == "malformed":
        Path(args[1]).write_text("{}", encoding="utf-8")
    if reason == "clock":
        args.extend(["--hz", "115"])
    with pytest.raises(SystemExit):
        main(args + ["--output", str(target)])
    assert not target.exists()


def test_equal_stride_keeps_each_source_clock(tmp_path: Path) -> None:
    args = _arguments(tmp_path)
    source = Path(args[5])
    payload = json.loads(source.read_text(encoding="utf-8"))
    payload["times"] = (np.arange(len(payload["times"])) / 359).tolist()
    source.write_text(json.dumps(payload), encoding="utf-8")
    out = tmp_path / "stride.html"
    with pytest.raises(SystemExit):
        main([*args, "--output", str(out)])
    with pytest.raises(SystemExit):
        main([*args, "--hz", "120", "--keep-every", "3", "--output", str(out)])
    main([*args, "--keep-every", "3", "--output", str(out)])
    html = out.read_text(encoding="utf-8")
    assert "9 of 9" in html and "119.667 Hz" in html and "359 Hz" in html
    assert "8.36 ms" in html and "8.33 ms" in html
    sheet = tmp_path / "stride.csv"
    main([*args, "--keep-every", "3", "--output", str(sheet)])
    with sheet.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6
    assert rows[-1]["shared_hz"] == ""
    assert float(rows[-1]["retained_hz"]) == pytest.approx(359 / 3)
    assert rows[0]["keep_every"] == "3"
