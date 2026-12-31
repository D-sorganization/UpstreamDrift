"""Shot Lab export text must describe the actual distribution in each clip."""

from dataclasses import replace
from typing import Any

import pytest

from src.shared.python.physics.shot_clip import showcase_clips
from src.shared.python.physics.shot_lab import deliver
from src.shared.python.physics.shot_presets import preset
from src.shared.python.physics.shot_sampling import Spreads, sample

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("left", [False, True])
def test_four_clips_replay_paired_draws_and_disclose_the_preset(left: bool) -> None:
    spreads = Spreads(aim_deg=0.125, residual_path_deg=0.75, strike_high_mm=3.5)
    clips = showcase_clips(left=left, spreads=spreads, seed=801, count=7)
    assert [clip.name for clip in clips] == ["fade", "draw", "low", "high"]
    for clip in clips:
        base = preset(clip.name, left=left)
        expected = sample(base, spreads, seed=801, count=7)
        assert clip.attempts == tuple(expected)
        lines = clip.burn_in_lines
        assert f"{clip.name.title()} | {'Left' if left else 'Right'}-Handed" in lines
        assert "Simulated | Golfer does not adapt" in lines
        assert "Assumed variability | distance unvalidated (#15443)" in lines
        assert "Seed 801 | 7 attempts" in lines
        assert (
            f"Transfer fraction (assumed) | Alignment {base.alignment_gain} "
            f"| Grip {base.grip_gain}"
        ) in lines
        assert "Input SD Before Truncation" in lines
        assert lines[-8:] == (
            "Aim 0.125 deg",
            "Open 1 deg",
            "Strong 2 deg",
            "Ball 10 mm",
            "Residual Face 0.5 deg",
            "Residual Path 0.75 deg",
            "Strike Toe 4 mm",
            "Strike High 3.5 mm",
        )


def test_misses_stay_in_the_export_count_and_zero_spreads_remain_visible() -> None:
    spreads = replace(Spreads(), aim_deg=0, strike_toe_mm=100)
    clip = showcase_clips(spreads=spreads, seed=1, count=20)[0]
    assert 0 < sum(deliver(s).status == "miss" for s in clip.attempts) < 20
    assert len(clip.attempts) == 20
    assert "Seed 1 | 20 attempts" in clip.burn_in_lines
    assert "Aim 0 deg" in clip.burn_in_lines


@pytest.mark.parametrize(
    ("key", "invalid"),
    [
        ("seed", False),
        ("seed", 1.5),
        ("left", 1),
        ("count", True),
        ("count", 1.5),
        ("count", 0),
        ("count", -1),
        ("count", 10_001),
        ("spreads", {}),
        ("spreads", Spreads(open_deg=True)),
    ],
)
def test_misleading_export_settings_are_rejected(key: str, invalid: Any) -> None:
    settings: dict[str, Any] = {"spreads": Spreads(), "seed": 13, "count": 2}
    settings[key] = invalid
    with pytest.raises((TypeError, ValueError), match=key):
        showcase_clips(**settings)


def test_one_attempt_is_labelled_in_the_singular() -> None:
    clip = showcase_clips(spreads=Spreads(), seed=-3, count=1)[0]
    assert "Seed -3 | 1 attempt" in clip.burn_in_lines
