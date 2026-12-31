"""Offline comparison of synthetic flexible-shaft bundles (#17879)."""

import json
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.swing_comparison.vary import main

pytestmark = pytest.mark.unit


def _run(key: str, duration: float = 2, peak: float = 10) -> dict[str, Any]:
    source = Path(__file__).with_name("fixtures") / "variation_v1.json"
    run = json.loads(source.read_text(encoding="utf-8"))
    run.update(bundle_id=key, arc_length_scale=1.0)
    if key == "failed":
        run.update(
            validity="solver_failed",
            samples=[],
            top_index=None,
            impact_index=None,
            failure_reason="missed <script>impact</script>",
        )
    elif key != "preview":
        run.update(
            validity="model_dependent" if key == "fast" else "dynamically_consistent",
            achieved_chs_mph=125 / duration,
        )
        for i, frame in enumerate(run["samples"]):
            phase = 0.505 if i == 1 else frame["phase"]
            frame.update(
                phase=phase,
                time_s=3 + phase * duration,
                shaft_q=[0.0],
                loads={"joint_torques_nm": [-peak if i == 1 else 0]},
            )
    return run


def _export(directory: Path, runs: list[dict[str, Any]], refs: Any = None) -> str:
    source, target = directory / "set.json", directory / "sheet.html"
    group = {"schema_version": "1.0", "baseline_id": "fixture-driver", "bundles": runs}
    source.write_text(json.dumps(group), encoding="utf-8")
    ids = [r["bundle_id"] for r in runs]
    args = ["compare", str(source), *ids, "--html", str(target)]
    if refs is not None:
        path = directory / "ratios.json"
        path.write_text(json.dumps({"baseline": "base", "ratios": {"fast": [refs]}}))
        args += ["--references", str(path)]
    main(args)
    return target.read_text(encoding="utf-8")


def test_offline_comparison_uses_original_peaks_and_elapsed_events(
    tmp_path: Path,
) -> None:
    runs = [_run("base"), _run("fast", 1, 31), _run("preview"), _run("failed")]
    html = _export(tmp_path, runs, 2.8)
    for run in runs:
        assert run["validity"] in html
    assert "31" in html and "3.100×" in html and "2.000×" in html
    assert "α² 2.800×" in html and "Δ +3.000 N m" in html
    assert "n/a" in html and "FIXTURE DATA" in html
    assert "no data — solver failed" in html and "missed &lt;script&gt;" in html
    assert "<script" not in html and "https:" not in html
    assert 'id="phase"' in html and 'id="time"' in html
    assert "Top · 50.5%" in html and "Impact · 0.8 s" in html
    assert html.count("<polyline") == 2 * (2 * 3 + 2 * 2)
    with pytest.raises(SystemExit):
        _export(tmp_path, runs)
    assert (tmp_path / "sheet.html").read_text(encoding="utf-8") == html


@pytest.mark.parametrize(
    "change", ["arc", "body", "clock", "source", "bool", "invalid", "zero"]
)
def test_invalid_reference_cannot_be_shown(
    tmp_path: Path, change: str, capsys: pytest.CaptureFixture[str]
) -> None:
    fast = _run("fast", 1, 31)
    if change == "arc":
        fast["arc_length_scale"] = 1.12
    if change == "body":
        fast["samples"][1]["body_q"][0] = 2
    if change == "clock":
        fast["samples"][1]["time_s"] += 0.01
    if change == "source":
        fast["source"] = "solver"
    refs = {"bool": True, "invalid": float("inf")}.get(change, 2.8)
    with pytest.raises(SystemExit):
        _export(
            tmp_path, [_run("base", peak=1e-10 if change == "zero" else 10), fast], refs
        )
    assert "invalid reference" in capsys.readouterr().err.lower()
    assert not (tmp_path / "sheet.html").exists()


def test_no_fake_curves_or_badges_for_failed_solves(tmp_path: Path) -> None:
    failed = _run("failed")
    html = _export(tmp_path, [failed, {**failed, "bundle_id": "<img src=x>"}])
    assert "<img" not in html and "&lt;img src=x&gt;" in html
    assert html.count("no data — solver failed") == 2
    assert "<svg" not in html and "<polyline" not in html


def test_both_axes_retain_native_extrema_and_arc_ratios(tmp_path: Path) -> None:
    base, long = _run("base"), _run("long", 1.6, 18)
    base.update(source="solver")
    long.update(source="solver", arc_length_scale=1.12)
    html = _export(tmp_path, [base, long])
    assert "1.800×" in html and "1.12×" in html
    assert "FIXTURE DATA" not in html and "<small>α²" not in html
    assert html.count(">-18</text>") == 2
    assert "0 <b>n/a</b>" in html
