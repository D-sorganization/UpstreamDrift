"""Attach constrained inverse dynamics to a flexible swing bundle (#17876)."""

import json

import numpy as np
from numpy.typing import NDArray

from src.shared.python.motion_matching.club_shaft_chain import passive_coordinates
from src.shared.python.swing_comparison.variation import (
    SwingVariationBundle,
    ValidityStatus,
)

Array = NDArray[np.float64]


def with_inverse_dynamics(
    bundle: SwingVariationBundle, spec_bytes: bytes, rates: Array, accelerations: Array
) -> SwingVariationBundle:
    """Attach loads using solver derivatives in native DOF order, one row per sample."""
    bundle = SwingVariationBundle.model_validate(bundle.model_dump())
    spec = json.loads(spec_bytes)
    shaft = passive_coordinates(spec)
    if not shaft or not bundle.samples or bundle.samples[0].shaft_q is None:
        raise ValueError("Expected a solved flexible trajectory")
    if bundle.source == "measured" or bundle.samples[0].loads is not None:
        raise ValueError("Expected unloaded solver or fixture samples")

    from src.engines.physics_engines.mujoco.python.swing_load_allocator import (
        InfeasibleFrame,
        SwingLoadAllocator,
    )

    model = SwingLoadAllocator(spec_bytes)
    body = [name for name in spec["coordinate_order"] if name not in shaft]
    if not all(
        isinstance(x, np.ndarray)
        and x.dtype.kind in "fiu"
        and x.shape == (len(bundle.samples), model.nv)
        and np.isfinite(x).all()
        for x in (rates, accelerations)
    ):
        raise ValueError("Expected finite solver derivatives in native order")
    result = bundle.model_dump()
    for i, sample in enumerate(bundle.samples):
        pose = dict(zip(body, sample.body_q, strict=True))
        pose.update(zip(shaft, sample.shaft_q or (), strict=True))
        q = np.array([pose[name] for name in model.coordinate_order])
        try:
            loads = model.frame(q, rates[i], accelerations[i])
        except InfeasibleFrame as exc:
            result.update(
                validity=ValidityStatus.SOLVER_FAILED,
                samples=(),
                failure_reason=f"frame {i}: {exc}",
                achieved_chs_mph=None,
                top_index=None,
                impact_index=None,
            )
            return SwingVariationBundle.model_validate(result)
        result["samples"][i]["loads"] = loads
    result["validity"] = ValidityStatus.MODEL_DEPENDENT
    return SwingVariationBundle.model_validate(result)
