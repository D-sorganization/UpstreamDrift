"""Production-path runtime probes for the feature map (#17438).

Each probe calls a shipped entry point under a dispatch trace, then judges the
result against a reference the production code does not supply. The trace proves
which code ran; the reference proves the numbers. Run all of them with::

    python3 -m scripts.production_probes

Every probe is advisory for now: a failure is reported and the command exits 0.
A missing engine reads as ``unavailable``, never as ``pass``.
"""

from __future__ import annotations

import asyncio
import json
import math
import sys
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from itertools import chain, pairwise
from types import FrameType
from typing import TYPE_CHECKING

from src.config.feature_map_loader import Feature, FeatureMap

if TYPE_CHECKING:
    from src.api.routes.putting_green import PuttSimulationResponse

#: Non-default green speed exposes a handler that ignores the request.
_STIMP_FT = 12.0
#: Independent calibration definition from ADR-0045 and the putting reference.
_RELEASE_MPS = 1.83
#: 0.005 m/s stop truncation leaves at most 28 micrometres at Stimp 12.
_ROLL_ATOL_M = 3e-5

#: Bruno 2015 (doi 10.1115/1.4030408, section 2.1) thoracic/lumbar motion split.
BRUNO_2015_RATIO = {
    "flexion": 49 / 51,
    "lateral_bending": 73 / 27,
    "axial_rotation": 83 / 17,
}
#: Coupling residual allowed, as a fraction of peak thoracic motion; the soft
#: MuJoCo equality measures under 1e-3.
COUPLING_RTOL = 0.01
LUMBAR_OFFSET_RAD = 0.1
SETTLE_STEPS, HOLD_STEPS = 200, 200


@dataclass(frozen=True)
class ProbeReport:
    """One probe's verdict: ``pass``, ``fail`` or ``unavailable``."""

    feature_id: str
    status: str
    problems: tuple[str, ...]


@contextmanager
def dispatch_trace(symbols: Sequence[str]) -> Iterator[set[str]]:
    """Collect which ``module:qualname`` functions run, in this thread.

    Matches executing code, so import aliases and decorators cannot hide a call.
    The previous profile hook is restored on exit.
    """
    wanted, seen = frozenset(symbols), set[str]()

    def hook(frame: FrameType, event: str, _arg: object) -> None:
        if event == "call":
            name = f"{frame.f_globals.get('__name__')}:{frame.f_code.co_qualname}"
            if name in wanted:
                seen.add(name)

    before = sys.getprofile()
    sys.setprofile(hook)
    try:
        yield seen
    finally:
        sys.setprofile(before)


def probe_trunk_coupling() -> list[str]:
    """Step the showpiece model from a lumbar offset on each trunk axis."""
    import mujoco

    from src.engines.physics_engines.mujoco.python.showpiece_model import (
        showpiece_mjcf,
    )

    model = mujoco.MjModel.from_xml_string(showpiece_mjcf())
    problems = []
    for axis, ratio in BRUNO_2015_RATIO.items():
        data = mujoco.MjData(model)
        lumbar = model.joint(f"lumbar_{axis}").qposadr[0]
        thoracic = model.joint(f"thoracic_{axis}").qposadr[0]
        data.qpos[lumbar] = LUMBAR_OFFSET_RAD
        mujoco.mj_step(model, data, SETTLE_STEPS)
        peak = error = 0.0
        for _ in range(HOLD_STEPS):
            mujoco.mj_step(model, data)
            peak = max(peak, abs(data.qpos[thoracic]))
            error = max(error, abs(data.qpos[thoracic] - ratio * data.qpos[lumbar]))
        if not 0.0 < error <= COUPLING_RTOL * peak:
            problems.append(
                f"{axis}: thoracic departs {error:.3g} rad from the Bruno 2015 "
                f"ratio {ratio:.3f} (peak {peak:.3g} rad)"
            )
    return problems


def _roll_problems(putt: PuttSimulationResponse) -> list[str]:
    """Check a flat straight putt in +Y, with the hole outside the ball path."""
    problems = []
    if putt.roll_model != "usga-stimp-roll/1":
        problems.append(f"unexpected roll_model: {putt.roll_model}")
    modes = putt.modes
    if not (len(modes) == len(putt.velocities) == len(putt.positions) >= 3):
        return [*problems, "missing or misaligned trajectory samples"]
    for point in chain(putt.velocities, putt.positions, [putt.final_position]):
        if len(point) != 2 or not all(map(math.isfinite, point)):
            return [*problems, "expected finite planar trajectory samples"]
    if putt.holed or modes[-1] != "rest" or "roll" not in modes:
        return [*problems, "expected a free roll to rest"]
    speeds = [math.hypot(*v) for v in putt.velocities]
    if not all(map(math.isfinite, speeds)) or speeds[-1] != 0.0:
        return [*problems, "invalid speed or nonzero speed at rest"]
    # Horizontal translational kinetic energy is proportional to speed squared.
    # Compare speeds directly to avoid squaring a large finite input.
    if any(b > a + 1e-12 * speeds[0] for a, b in pairwise(speeds)):
        problems.append("horizontal kinetic energy increased on a flat green")
    if putt.final_position != putt.positions[-1]:
        problems.append("rest position differs from the last sample")

    # The request specifies *putter* speed. Start after flight and skid. On a
    # level green, constant deceleration gives d(v) / d(1.83) = (v / 1.83)^2.
    first = modes.index("roll")
    expected = _STIMP_FT * 0.3048 * (speeds[first] / _RELEASE_MPS) ** 2
    actual = putt.final_position[1] - putt.positions[first][1]
    if expected <= _ROLL_ATOL_M or not math.isclose(
        actual, expected, abs_tol=_ROLL_ATOL_M, rel_tol=0.0
    ):
        problems.append(f"roll-out {actual:.8g} m, expected {expected:.8g} m")
    return problems


async def _simulate_flat_putt() -> list[str]:
    """Exercise the public POST in-process on the dispatch trace's thread."""
    import httpx
    from fastapi import FastAPI

    from src.api.routes.putting_green import PuttSimulationResponse, router

    app = FastAPI()
    app.include_router(router)
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://probe"
    ) as client:
        response = await client.post(
            "/tools/putting-green/simulate",
            json={
                "ball_x": 5.0,
                "ball_y": 3.0,
                "direction_x": 0.0,
                "direction_y": 1.0,
                "speed": 2.0,
                "stimp_rating": _STIMP_FT,
                "hole_x": 10.0,
                "hole_y": 19.0,
            },
        )
    if response.status_code != 200:
        return [f"putting simulation returned HTTP {response.status_code}"]
    return _roll_problems(PuttSimulationResponse.model_validate_json(response.content))


def probe_putting_roll() -> list[str]:
    """Report dispatch-independent model, energy and distance discrepancies."""
    return asyncio.run(_simulate_flat_putt())


PROBES: dict[str, Callable[[], list[str]]] = {
    "putting-green-simulate": probe_putting_roll,
    "showpiece-golfer-model": probe_trunk_coupling,
}


def run_probe(feature: Feature, physics: Callable[[], list[str]]) -> ProbeReport:
    """Run ``physics`` under a trace of ``feature``'s production path.

    A missing third-party package is ``unavailable``; any other error, including
    a missing product module, is a failure.
    """

    def report(status: str, problems: Sequence[str]) -> ProbeReport:
        return ProbeReport(feature.feature_id, status, tuple(problems))

    symbols = feature.symbols()
    try:
        with dispatch_trace(symbols) as seen:
            problems = physics()
    except ModuleNotFoundError as exc:
        product = (exc.name or "src").partition(".")[0] == "src"
        return report("fail" if product else "unavailable", [str(exc)])
    except (ArithmeticError, LookupError, RuntimeError, TypeError, ValueError) as exc:
        return report("fail", [f"{type(exc).__name__}: {exc}"])
    missed = [f"not dispatched: {s}" for s in symbols if s not in seen]
    return report("fail" if missed or problems else "pass", missed + problems)


def main() -> int:
    """Run every mapped probe and print the reports as JSON."""
    feature_map = FeatureMap.load()
    reports = [run_probe(feature_map.feature(i), p) for i, p in PROBES.items()]
    print(json.dumps([asdict(r) for r in reports], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
