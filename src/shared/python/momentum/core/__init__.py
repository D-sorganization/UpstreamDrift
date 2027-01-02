"""MomentumVisuals v1. World SI, time in seconds. Serialize with dataclasses.asdict."""

from dataclasses import dataclass, field
from math import cos, sin

Vec = tuple[float, float, float]
ZERO: Vec = (0.0, 0.0, 0.0)
MODES = ("group_com", "system_com")


@dataclass(frozen=True)
class Angular:
    reference_mode: str
    vector: Vec
    rate: Vec
    magnitude_rate: float
    axis: Vec
    axis_held: bool
    trend: int  # -1 losing, 0 steady, 1 gaining


@dataclass(frozen=True)
class Group:
    members: tuple[str, ...]
    com: Vec
    linear: Vec
    linear_rate: Vec
    linear_magnitude_rate: float
    angular: dict[str, Angular]
    estimated: bool


@dataclass(frozen=True)
class Interface:
    """Proximal on distal at point. False forbids splitting the combined load."""

    point: Vec
    force: Vec
    moment: Vec
    determinable: bool
    estimated: bool


@dataclass(frozen=True)
class Frame:
    frame: int
    time: float
    groups: dict[str, Group]
    whole: Group
    interfaces: dict[str, Interface]
    external_moment_residual: Vec | None = None


@dataclass(frozen=True)
class MomentumVisuals:
    frames: tuple[Frame, ...]
    h_ref: dict[str, float]
    filter_window: int  # samples, 0 for analytic fixture
    synthetic: bool
    estimated: bool
    hand_orientation_available: bool = False
    impact_rates_smoothed: bool = True
    fixed_point: Vec | None = None
    version: int = field(default=1, init=False)

    def __post_init__(self) -> None:
        if not self.frames or not set(MODES) <= self.h_ref.keys():
            raise ValueError("frames and both COM modes required")


def trend(rate: float, peak: float) -> int:
    """Two percent of peak per 100 ms deadband."""
    return int(rate > 0.2 * peak) - int(rate < -0.2 * peak)


def synthetic_fixture(count: int = 121) -> MomentumVisuals:
    """Analytic spins about parallel axes. No capture inputs or measured loads."""
    names = ("legs", "hips", "torso", "arms", "club")
    if count < 2:
        raise ValueError("need multiple frames")
    frames = []
    peak = max(
        sum(2 + cos(6 * i / (count - 1) - j) for j in range(5)) for i in range(count)
    )
    for i in range(count):
        t = i / (count - 1)
        groups = {}
        total = derivative = 0.0
        for j, name in enumerate((*names, "whole")):
            if name != "whole":
                phase = 6 * t - j
                h, dh = 2 + cos(phase), -6 * sin(phase)
                total += h
                derivative += dh
            else:
                h, dh = total, derivative

            groups[name] = Group(
                names if name == "whole" else (name,),
                (0.0, 0.0, 1.0 if j == 5 else 0.5 + 0.25 * j),
                ZERO,
                ZERO,
                0.0,
                {
                    mode: Angular(
                        mode,
                        (0.0, 0.0, h),
                        (0.0, 0.0, dh),
                        dh,
                        (0.0, 0.0, 1.0),
                        False,
                        trend(dh, peak),
                    )
                    for mode in MODES
                },
                False,
            )
        whole = groups.pop("whole")
        hands = Interface(
            (0.0, 0.0, 1.5),
            ZERO,
            groups["club"].angular["group_com"].rate,
            False,
            False,
        )
        frames.append(Frame(i, t, groups, whole, {"hands": hands}))
    return MomentumVisuals(
        tuple(frames),
        dict.fromkeys(MODES, peak),
        0,
        True,
        False,
        impact_rates_smoothed=False,
    )
