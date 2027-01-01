"""Headless Shot Lab comparison checks."""

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("matplotlib")
pytest.importorskip("upstream_physics")

from matplotlib.figure import Figure

from src.shared.python.physics.shot_lab import Flight, Scenario, deliver, simulate
from src.shared.python.physics.shot_presets import preset
from src.shared.python.physics.shot_sampling import Spreads, sample
from src.tools.shot_pattern_analysis import shot_lab
from src.tools.shot_pattern_analysis.shot_lab import compare

pytestmark = pytest.mark.unit

_NAMES = ("fade", "draw", "low", "high")
# Aim is world-signed, so only a zero aim spread mirrors hand for hand.
_MIRRORABLE = Spreads(aim_deg=0)


def _flights(
    key: str, *, seed: int, count: int, spreads: Spreads = Spreads(), **flags: bool
) -> list[Flight]:
    """Valid flights sampled independently of the figure under test."""
    s = preset(key, left=flags.pop("left", False))
    rows = sample(s, spreads, seed=seed, count=count, **flags)
    return [f for f in map(simulate, rows) if f is not None]


def _landing(figure: Figure, group: int) -> np.ndarray:
    return np.asarray(figure.axes[0].collections[group].get_offsets())


def _apexes(figure: Figure, group: int) -> np.ndarray:
    return np.asarray(figure.axes[1].lines[group].get_ydata())


def _launch_spin(figure: Figure, group: int) -> np.ndarray:
    return np.asarray(figure.axes[2].collections[group].get_offsets())


def _cross(figure: Figure, group: int) -> np.ndarray:
    return np.asarray(figure.axes[3].collections[group].get_offsets())


def _d_plane(figure: Figure, group: int) -> np.ndarray:
    return np.asarray(figure.axes[3].lines[group].get_xydata())


def _text(figure: Figure) -> str:
    return "\n".join(t.get_text() for t in figure.texts)


def _sample_notes(figure: Figure) -> list[str]:
    return [ax.get_xlabel() for ax in figure.axes[:3]]


@pytest.mark.parametrize("name", ["fade", "draw", "low", "high"])
def test_comparison(name: str) -> None:
    figure = compare(name, seed=42, count=6)
    assert len(figure.axes) == 4
    for ax in figure.axes:
        assert "Simulated" in ax.get_title()
        assert "distance unvalidated (#15443)" in ax.get_title()
        assert ax.get_legend_handles_labels()[1][:2] == ["Neutral", name.title()]
    labels = " ".join(t.get_text() for t in figure.texts)
    for text in (
        "Assumed variability",
        "Golfer does not adapt",
        "Face-to-Path",
        "Start",
        "Strike",
        "Seed 42",
        "Retention",
    ):
        assert text in labels


@pytest.mark.parametrize("left", [False, True])
@pytest.mark.parametrize("setup", [False, True])
@pytest.mark.parametrize("residual", [False, True])
def test_samples_plot_the_sampled_flights(
    left: bool, setup: bool, residual: bool
) -> None:
    figure = compare(
        "fade", seed=7, count=12, left=left, setup=setup, residual=residual
    )
    for group, key in enumerate(("neutral", "fade")):
        expected = _flights(
            key, seed=7, count=12, left=left, setup=setup, residual=residual
        )
        assert len(expected) > 1
        np.testing.assert_allclose(
            _landing(figure, group), [(f.right_m, f.forward_m) for f in expected]
        )
        np.testing.assert_allclose(
            _apexes(figure, group), sorted(f.apex_m for f in expected)
        )
        np.testing.assert_allclose(
            _launch_spin(figure, group),
            [(f.launch_deg, f.spin_rpm) for f in expected],
        )


@pytest.mark.parametrize("name", _NAMES)
@pytest.mark.parametrize("left", [False, True])
@pytest.mark.parametrize("setup", [False, True])
def test_nominal_markers_are_the_simulated_presets(
    name: str, left: bool, setup: bool
) -> None:
    figure = compare(name, seed=42, count=8, left=left, setup=setup)
    for group, key in enumerate(("neutral", name)):
        s = preset(key, left=left)
        nominal = simulate(s)
        assert nominal is not None
        np.testing.assert_allclose(
            _cross(figure, group), [(nominal.start_deg, nominal.launch_deg)]
        )
        d = deliver(s)
        np.testing.assert_allclose(
            _d_plane(figure, group),
            [(d.path_deg, d.attack_deg), (d.face_deg, s.loft_deg)],
        )


@pytest.mark.parametrize("name", _NAMES)
def test_neutral_group_differs_from_shape(name: str) -> None:
    figure = compare(name, seed=42, count=8)
    for series in (_landing, _apexes, _launch_spin, _cross, _d_plane):
        assert not np.allclose(series(figure, 0), series(figure, 1))


@pytest.mark.parametrize("name", _NAMES)
def test_left_handed_mirrors_right_handed(name: str) -> None:
    right = compare(name, seed=42, count=10, spreads=_MIRRORABLE)
    left = compare(name, seed=42, count=10, spreads=_MIRRORABLE, left=True)
    flip = np.array([-1, 1])
    for group in (0, 1):
        for series in (_landing, _cross, _d_plane):
            np.testing.assert_allclose(
                series(left, group), series(right, group) * flip, atol=1e-9
            )
        np.testing.assert_allclose(_apexes(left, group), _apexes(right, group))
    assert not np.allclose(_landing(left, 1), _landing(right, 1))


@pytest.mark.parametrize("left", [False, True])
def test_header_states_handedness(left: bool) -> None:
    text = _text(compare("fade", seed=42, count=10, left=left))
    stated, other = ("Left", "Right") if left else ("Right", "Left")
    assert f"{stated}-Handed Golfer" in text
    assert f"{other}-Handed" not in text


def test_footer_counts_misses() -> None:
    spreads = Spreads(strike_toe_mm=40)
    figure = compare("fade", seed=42, count=40, spreads=spreads)
    _assert_status_counts(figure, spreads, preset)


def test_footer_counts_ground_contact(monkeypatch: pytest.MonkeyPatch) -> None:
    # Presets never reach the ground; a downward attack makes some draws do so.
    def descending(name: str, *, left: bool = False) -> Scenario:
        return replace(preset(name, left=left), attack_deg=-20)

    monkeypatch.setattr(shot_lab, "preset", descending)
    spreads = Spreads(strike_toe_mm=40)
    figure = compare("fade", seed=42, count=40, spreads=spreads)
    statuses = _assert_status_counts(figure, spreads, descending)
    assert statuses.count("ground") > 0


def _assert_status_counts(figure: Figure, spreads: Spreads, build) -> list[str]:
    """Check footer and sample counts against independently delivered rows."""
    seen: list[str] = []
    for key, label in (("neutral", "Neutral"), ("fade", "Fade")):
        rows = sample(build(key), spreads, seed=42, count=40)
        statuses = [deliver(row).status for row in rows]
        ground, miss = statuses.count("ground"), statuses.count("miss")
        assert miss > 0
        assert f"{label}   Ground {ground}   Miss {miss}" in _text(figure)
        for note in _sample_notes(figure):
            assert f"{label} {statuses.count('hit')}/40" in note
        seen += statuses
    return seen


@pytest.mark.parametrize(("count", "small"), [(29, True), (30, False)])
def test_small_sample_is_flagged(count: int, small: bool) -> None:
    exact = Spreads(**dict.fromkeys(Spreads.__dataclass_fields__, 0))
    figure = compare("fade", seed=42, count=count, spreads=exact)
    for note in _sample_notes(figure):
        assert f"Neutral {count}/{count}" in note
        assert f"Fade {count}/{count}" in note
        assert ("Small Sample" in note) is small


@pytest.mark.parametrize(("seed", "count"), [(42, 20), (3, 1)])
def test_group_without_a_valid_flight_is_rejected(seed: int, count: int) -> None:
    toe = 1e6 if count > 1 else 40
    with pytest.raises(ValueError, match=f"Neutral has no valid flight.*{count}"):
        compare("fade", seed=seed, count=count, spreads=Spreads(strike_toe_mm=toe))


@pytest.mark.parametrize(
    ("name", "seed", "count"),
    [("neutral", 42, 6), ("hook", 42, 6), ("fade", 42, 0), ("fade", 1.5, 6)],
)
def test_invalid_requests_are_rejected(name: str, seed: int, count: int) -> None:
    with pytest.raises(ValueError):
        compare(name, seed=seed, count=count)
