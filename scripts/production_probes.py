"""Production-path runtime probes for the feature map (#17438).

Each probe calls a shipped entry point under a dispatch trace, then judges the
result against a reference the production code does not supply. The trace proves
which code ran; the reference proves the numbers. Run all of them with::

    python3 -m scripts.production_probes

Every probe is advisory for now: a failure is reported and the command exits 0.
A missing engine reads as ``unavailable``, never as ``pass``.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from types import FrameType

from src.config.feature_map_loader import Feature, FeatureMap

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


PROBES: dict[str, Callable[[], list[str]]] = {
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
