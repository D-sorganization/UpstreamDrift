"""Lighting for the parkland Cycles scene, before overlay compositing."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import math
from statistics import median
from time import perf_counter
from typing import Protocol


class Sun(Protocol):
    """Subset of Blender SunLight used by the course."""

    @property
    def type(self) -> str:
        """Return the Blender light type, such as SUN."""

    angle: float
    color: tuple[float, float, float]
    use_shadow: bool


def light_course(sun: Sun) -> None:
    """Broaden the penumbra with distance while retaining sharp ground contact.

    Geometry casts the shadow, including a moving clubhead. No proxy disc,
    additional lamp, exposure change or screen-space colour pass is needed.
    """
    if sun.type != "SUN":
        raise ValueError("course lighting requires a SUN light")
    sun.color = (1.0, 1.0, 1.0)
    sun.angle = math.radians(2.5)
    sun.use_shadow = True


def compare_impact(sun: Sun, render: Callable[[str], None], *, pairs: int = 6) -> float:
    """Time one fixed view after warmup, alternating order to limit cache bias.

    Return median candidate time divided by median baseline time. Call on the
    original lamp before light_course. The callback must render synchronously.
    """
    if pairs < 2 or pairs % 2:
        raise ValueError("use an even number of pairs, at least two")
    red, green, blue = sun.color
    original = (red, green, blue), sun.angle, sun.use_shadow
    timings: dict[str, list[float]] = {"before": [], "after": []}
    render("warmup")
    for index in range(pairs):
        for label in ("after", "before") if index % 2 else ("before", "after"):
            if label == "before":
                sun.color, sun.angle, sun.use_shadow = original
            else:
                light_course(sun)
            start = perf_counter()
            render(f"{label}-{index}")
            timings[label].append(perf_counter() - start)
    light_course(sun)
    return median(timings["after"]) / median(timings["before"])


class Device(Protocol):
    """Cycles compute device."""

    @property
    def type(self) -> str:
        """Return the Cycles compute backend, such as OPTIX."""

    use: bool


def select_optix(devices: Sequence[Device]) -> None:
    """Enable only OptiX GPUs and refuse a CPU-only render."""
    if not any(device.type == "OPTIX" for device in devices):
        raise RuntimeError("no OPTIX device available")
    for device in devices:
        device.use = device.type == "OPTIX"
