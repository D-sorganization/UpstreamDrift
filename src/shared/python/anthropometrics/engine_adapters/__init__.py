"""Concrete :class:`~anthropometrics.contracts.EngineAdapter` implementations.

Five adapters ship out of the box, one per supported physics
engine. Each implements :class:`anthropometrics.EngineAdapter`
and round-trips a :class:`SubjectAnthropometrics` losslessly
(``rtol=1e-9, atol=1e-12``) through the engine's native on-disk
format:

* :class:`DrakeAdapter`     — URDF
* :class:`PinocchioAdapter` — URDF
* :class:`MyoSuiteAdapter`  — URDF + MJCF
* :class:`OpenSimAdapter`   — ``.osim`` XML
* :class:`SimscapeAdapter`  — ``.mat`` (scipy.io.savemat)

Adapters are registered in :data:`ADAPTER_REGISTRY` keyed by
``engine_name`` so callers can resolve one dynamically::

    from anthropometrics.engine_adapters import ADAPTER_REGISTRY
    adapter = ADAPTER_REGISTRY["drake"]
    adapter.export(subject, Path("subject.urdf"))

The URDF adapters (:class:`DrakeAdapter`, :class:`PinocchioAdapter`
and the ``.urdf`` sibling of :class:`MyoSuiteAdapter`) emit a
**metadata-only** document: per-segment ``<inertial>`` blocks plus the
``ud:`` sidecar, joined by zero-origin ``fixed`` joints. An engine that
loads one reports no error and silently assembles a rigid,
zero-degrees-of-freedom body, so verify any URDF before engine
consumption::

    from anthropometrics.engine_adapters import require_dynamics_ready_urdf
    require_dynamics_ready_urdf(Path("subject.urdf"))  # raises for an export
"""

from __future__ import annotations

from ..contracts import EngineAdapter
from ._urdf_io import (
    MODEL_KIND_DYNAMICS,
    MODEL_KIND_METADATA_ONLY,
    require_dynamics_ready_urdf,
    urdf_dynamics_blockers,
)
from .drake import DrakeAdapter
from .myosuite import MyoSuiteAdapter
from .opensim import OpenSimAdapter
from .pinocchio import PinocchioAdapter
from .simscape import SimscapeAdapter

ADAPTER_REGISTRY: dict[str, EngineAdapter] = {
    DrakeAdapter.engine_name: DrakeAdapter(),
    PinocchioAdapter.engine_name: PinocchioAdapter(),
    MyoSuiteAdapter.engine_name: MyoSuiteAdapter(),
    OpenSimAdapter.engine_name: OpenSimAdapter(),
    SimscapeAdapter.engine_name: SimscapeAdapter(),
}

__all__ = [
    "ADAPTER_REGISTRY",
    "MODEL_KIND_DYNAMICS",
    "MODEL_KIND_METADATA_ONLY",
    "DrakeAdapter",
    "MyoSuiteAdapter",
    "OpenSimAdapter",
    "PinocchioAdapter",
    "SimscapeAdapter",
    "require_dynamics_ready_urdf",
    "urdf_dynamics_blockers",
]
