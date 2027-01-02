"""One-command comparison report package (#18507). Synthetic data only."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from src.shared.python.momentum.report import build, summary

pytestmark = pytest.mark.unit


def _trace(
    key: str, score: float | None, delta: list[float | None], *, ok: bool = True
) -> dict:
    return {
        "key": key,
        "score": score,
        "difference_normalised": delta,
        "normalised_unit": "1/s",
        "determinable": ok,
        "estimated": True,
    }


def _wire(*traces: dict) -> dict:
    return {
        "version": 1,
        "subject": {"version": 1},
        "reference": {"version": 1},
        "events": ["address", "top", "impact"],
        "phase": [0.0, 0.5, 1.0],
        "traces": list(traces),
        "limits": ["<synthetic> limit"],
    }


def test_rank_keeps_the_largest_axis_of_each_characteristic() -> None:
    rows = summary.rank(
        _wire(
            _trace("arms.linear_momentum.x", 2.0, [0.0, 0.1, 0.2]),
            _trace("arms.linear_momentum.y", 5.0, [0.0, -0.4, 0.1]),
            _trace("club.force.z", 3.0, [0.1, 0.2, 0.9]),
        )
    )
    assert [(r.name, r.quantity, r.axis) for r in rows] == [
        ("arms", "linear_momentum", "y"),
        ("club", "force", "z"),
    ]
    assert rows[0].cue == "lower"
    assert rows[0].peak_difference == pytest.approx(-0.4)
    assert rows[1].event == "top"


def test_rank_ignores_samples_after_the_scored_window() -> None:
    wire = _wire(_trace("club.force.z", 4.0, [0.0, 0.2, 0.3, -0.9]))
    wire |= {"events": ["address", "top", "impact", "finish"], "phase": [0, 1, 2, 3]}
    [row] = summary.rank(wire)
    assert (row.cue, row.peak_difference, row.event) == ("higher", 0.3, "impact")


def test_rank_skips_unscored_and_marks_small_differences() -> None:
    rows = summary.rank(
        _wire(
            _trace("arms.force.x", None, [None, None, None]),
            _trace("hips.moment.x", 0.5, [None, 0.1, 0.0], ok=False),
        )
    )
    assert len(rows) == 1
    assert rows[0].cue == "within uncertainty"
    assert rows[0].determinable is False
    with pytest.raises(ValueError, match="unsupported comparison"):
        summary.rank({"version": 2})


def _inputs(tmp_path: Path) -> build.Inputs:
    for name in ("a.npz", "b.npz"):
        (tmp_path / name).write_bytes(b"synthetic")
    return build.Inputs(tmp_path / "a.npz", tmp_path / "b.npz", 1.8, 1.7)


def test_build_runs_every_step_and_writes_an_offline_report(tmp_path: Path) -> None:
    out, calls = tmp_path / "out", list[list[str]]()

    def runner(args: list[str]) -> None:
        calls.append(args)
        target = Path(args[args.index("--out") + 1])
        target.mkdir(parents=True, exist_ok=True)
        if args[0].endswith("core.dynamics"):
            wire = _wire(_trace("club.force.z", 3.0, [0.1, 0.2, 0.9]))
            (target / "comparison.json").write_text(json.dumps(wire))
        else:
            (target / "view.png").write_bytes(b"png")
            (target / "view.mp4").write_bytes(b"mp4")

    inputs = _inputs(tmp_path)  # available=bool: every module name counts as present
    report = build.build(
        inputs, out, runner=runner, clips=("torus",), limits=("-x",), available=bool
    )

    steps = "core.dynamics compare_views.capture render.capture render.capture"
    assert [c[0].rsplit("momentum.", 1)[1] for c in calls] == steps.split()
    assert calls[1][calls[1].index("--clips") + 1] == "torus"
    assert "--limit=-x" in calls[0]
    page = report.read_text(encoding="utf-8")
    assert 'src="compare/view.png"' in page
    assert 'src="subject/view.mp4"' in page
    assert "&lt;synthetic&gt; limit" in page
    assert "http" not in page
    ranked = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert ranked[0]["name"] == "club"


def test_build_refuses_output_inside_a_git_work_tree(tmp_path: Path) -> None:
    (tmp_path / "repo" / ".git").mkdir(parents=True)
    with pytest.raises(ValueError, match="git"):
        build.build(_inputs(tmp_path), tmp_path / "repo" / "out", runner=print)
    with pytest.raises(ValueError, match="empty"):  # stale media from another run
        build.build(_inputs(tmp_path), tmp_path, runner=print)


@pytest.mark.parametrize("bad", [float("inf"), float("nan"), 0, -1, True, "1.8", None])
@pytest.mark.parametrize("role", [0, 1])
def test_inputs_reject_unusable_heights(tmp_path: Path, bad: object, role: int) -> None:
    good = _inputs(tmp_path)
    heights: list = [1.8, 1.7]
    heights[role] = bad
    with pytest.raises(ValueError, match="height"):
        build.Inputs(good.subject, good.reference, *heights)


def test_relative_inputs_survive_the_change_of_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _inputs(tmp_path)
    monkeypatch.chdir(tmp_path)
    inputs = build.Inputs(Path("a.npz"), Path("b.npz"), 1.8, 1.7)
    assert inputs.subject == tmp_path.resolve() / "a.npz"
    assert inputs.reference == tmp_path.resolve() / "b.npz"
    with pytest.raises(ValueError, match="not found"):
        build.Inputs(Path("missing.npz"), Path("b.npz"), 1.8, 1.7)


def test_build_fails_before_any_step_when_a_module_is_absent(tmp_path: Path) -> None:
    out, calls = tmp_path / "out", list[list[str]]()
    absent = lambda module: not module.endswith("render.capture")  # noqa: E731
    with pytest.raises(RuntimeError, match="not installed: .*render.capture"):
        build.build(_inputs(tmp_path), out, runner=calls.append, available=absent)
    assert not calls
    assert not out.exists()
    with pytest.raises(ValueError, match="unknown clip"):
        build.build(_inputs(tmp_path), out, clips=("bogus",))
    assert not calls and not out.exists()
    assert build.available("src.shared.python.momentum.report.build")
    assert not build.available("src.shared.python.momentum.no_such.module")
    with pytest.raises(RuntimeError, match="no_such_module"):
        build.run_module(["src.shared.python.momentum.no_such_module"])


@pytest.mark.parametrize("index", range(4))
def test_step_flags_exist_on_the_real_module_cli(tmp_path: Path, index: int) -> None:
    step = build._steps(_inputs(tmp_path), tmp_path / "out", ("torus",))[index]
    if not build.available(step[0]):
        pytest.skip(f"{step[0]} is not installed yet (#18513)")
    command = [sys.executable, "-m", step[0], "--help"]
    done = subprocess.run(
        command, cwd=build._REPO_ROOT, capture_output=True, text=True, timeout=50
    )
    assert done.returncode == 0, done.stderr
    assert {a for a in step if a.startswith("--")} <= set(done.stdout.split())
