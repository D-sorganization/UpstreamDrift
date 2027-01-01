"""Private rendering from pinned, synthetic signed-work exports."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from scripts.research import render_drift_transfer as render
from scripts.research.proximal_distal_energy import two_arm_closed_loop as arm
from scripts.research.proximal_distal_energy.forward_two_arm import (
    ForwardTwoArmConfig,
    constant_control,
    rollout_forward_two_arm,
)
from scripts.research.signed_phase_work import export_phase

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def phases() -> list[dict]:
    params = arm.TwoArmParams.publication_default()
    start = params.consistent_configuration(np.array([0.0, -0.5]), 0.16)
    trace = rollout_forward_two_arm(
        start,
        np.zeros(7),
        constant_control(arm.TwoArmControl(18, 6, -2.5, 16, 5, 1.5)),
        params,
        ForwardTwoArmConfig(duration_s=0.02, step_s=0.0002),
    )
    return [
        export_phase(
            trace.time[s], trace.q[s], trace.qdot[s], trace.controls[s], params
        )
        for s in (slice(0, 51), slice(50, None))
    ]


def _pin(tmp: Path, phases: list[dict]) -> tuple[Path, str]:
    p = tmp / "phases.json"
    p.write_text(
        json.dumps(
            {
                "schema": "drift-phases-v1",
                "source": "synthetic",
                "impact_s": 0.04,
                "phases": phases,
            },
            allow_nan=False,
        )
    )
    return p, hashlib.sha256(p.read_bytes()).hexdigest()


def test_plot_uses_exact_phase_end_rows_and_no_interim_shares(
    phases: list[dict],
) -> None:
    for phase in phases:
        rows = render.snapshot(phase, -1)
        assert set(rows) == set(phase["interfaces"])
        for name, source in phase["interfaces"].items():
            for part in ("total", "drift", "control"):
                for field in ("work_j", "force_power_w", "couple_power_w"):
                    assert rows[name][part][field] == source[part][field][-1]
            assert rows[name]["shares"] == source["phase_end_drift_control_pct"]
            assert "shares" not in render.snapshot(phase, -2)[name]
            assert "shares" not in render.snapshot(phase, 0)[name]


def test_schedule_respects_irregular_time_and_shows_both_ends() -> None:
    times = [0.0, 0.004, 0.0041, 0.015, 0.02]
    ids = render.schedule(times)
    assert ids[0] == 0 and ids[-1] == len(times) - 1
    assert np.all(np.diff(ids) >= 0)
    assert ids.count(1) < ids.count(2)
    assert ids.count(4) >= render.FPS


def test_output_guard_blocks_repository_aliases_and_git_worktrees(
    tmp_path: Path,
) -> None:
    repo = Path(render.__file__).resolve().parents[2]
    alias = tmp_path / "alias"
    alias.symlink_to(repo, target_is_directory=True)
    other = tmp_path / "other"
    other.mkdir()
    (other / ".git").write_text("gitdir: ignored")
    for value in (alias / "new", repo / "any" / "new", other / "test"):
        with pytest.raises(ValueError, match="outside"):
            render.external(value)
    nested = tmp_path / "regular" / ".git"
    nested.mkdir(parents=True)
    assert render.external(nested.parent / "temp") == nested.parent / "temp"
    (nested / "HEAD").write_text("ref: refs/heads/main")
    with pytest.raises(ValueError, match="outside"):
        render.external(nested.parent / "temp")
    assert render.external(tmp_path / "ok") == tmp_path / "ok"


def test_reject_bad_pin_before_creating_output(
    tmp_path: Path, phases: list[dict]
) -> None:
    p, _ = _pin(tmp_path, phases)
    out = tmp_path / "out"
    with pytest.raises(ValueError):
        render.main([str(p), "--sha256", "0" * 64, "--out", str(out)])
    assert not out.exists()


def test_render_exact_outputs_and_preserve_prior_run(
    tmp_path: Path, phases: list[dict], monkeypatch: pytest.MonkeyPatch
) -> None:
    import imageio.v2 as imageio
    from PIL import Image

    monkeypatch.setattr(render, "schedule", lambda times: [0, len(times) - 1])
    p, pin = _pin(tmp_path, phases)
    out = tmp_path / "private"
    args = [str(p), "--sha256", pin, "--out", str(out)]
    assert render.main(args) == 0
    record = json.loads((out / "manifest.json").read_bytes())
    assert record["input_sha256"] == pin
    assert record["frames"] == 4
    assert record["threshold"] == 0.2
    if os.name == "posix":
        assert (out.stat().st_mode & 0o077) == 0
    # Windows ignores POSIX mode bits on mkdir; privacy there rests on the
    # user-profile ACL of the temp directory.
    for name, digest in record["files"].items():
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest
    plotted = json.loads((out / "plot_values.json").read_bytes())
    with Image.open(out / "work.png") as png:
        for i, phase in enumerate(phases):
            assert plotted[i] == json.loads(json.dumps(render.snapshot(phase, -1)))
            expected = render.draw(phase, i, -1)
            frame = png.crop(
                (0, i * expected.height, expected.width, (i + 1) * expected.height)
            )
            np.testing.assert_array_equal(frame, expected)
            decoded = imageio.get_reader(str(out / "work.mp4"))
            try:
                actual = decoded.get_data(2 * i + 1)
            finally:
                decoded.close()
            assert np.mean(np.abs(actual.astype(float) - np.asarray(expected))) < 5.0
    with pytest.raises(FileExistsError):
        render.main(args)


def test_no_partial_files_after_encoder_failure(
    tmp_path: Path, phases: list[dict], monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.tools.native_viewer_export import core

    class BrokenWriter:
        closed = False

        def append_data(self, frame: np.ndarray) -> None:
            raise RuntimeError("encoder failed")

        def close(self) -> None:
            self.closed = True

    writer = BrokenWriter()
    monkeypatch.setattr(core, "imageio_writer", lambda *args, **kwargs: writer)
    p, pin = _pin(tmp_path, phases)
    out = tmp_path / "private"
    with pytest.raises(RuntimeError, match="encoder failed"):
        render.main([str(p), "--sha256", pin, "--out", str(out)])
    assert writer.closed and list(tmp_path.iterdir()) == [p]


def test_conventions_and_suppression_are_drawn_on_screen(
    phases: list[dict], monkeypatch: pytest.MonkeyPatch
) -> None:
    from copy import deepcopy
    from PIL import ImageDraw
    from typing import Any

    phase = deepcopy(phases[0])
    phase["interfaces"]["hands_club"]["phase_end_drift_control_pct"] = None
    labels: list[str] = []
    original = ImageDraw.ImageDraw.text

    def collect(
        self: ImageDraw.ImageDraw, xy: Any, text: str, *args: Any, **kwargs: Any
    ) -> None:
        labels.append(text)
        original(self, xy, text, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", collect)
    render.draw(phase, 0, 1)
    assert all("%" not in s and s != "Withheld" for s in labels)
    for keyword in (
        "Positive into the distal",
        "zero command",
        "Control = total",
        "Rigid shaft",
        "hands combined",
        "Earlier muscle work",
        "ZTCF",
        "induced-power",
        "0.2",
        "SYNTHETIC",
        "Force  /  W",
        "Couple  /  W",
    ):
        assert any(keyword in s for s in labels)
    labels.clear()
    render.draw(phase, 0, -1)
    assert labels.count("Withheld") >= 2
    assert any("%" in s for s in labels)
