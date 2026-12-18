"""ADR-0062 counterfactual surface of :class:`SimscapeAdapter` (#16152, P2).

ADR-0062 D5 requires every engine adapter to declare one capability. The
Simscape adapter defers ZTCF and ZVCF to MATLAB (#4006), so it declares
``unsupported``:

- ``compute_zvcf_v2`` raises :class:`ZvcfUnsupportedError`. It never returns
  ``M^-1 tau``, a ``zvcf/1`` value or zeros, and it refuses before touching
  any model state, so the refusal does not depend on the lifecycle.
- ``compute_zvbl`` is the rest baseline ``zvbl/1 = a(q, 0, 0)``. It is still
  deferred to #4006 and fails with :class:`SimscapeUnsupportedOperationError`.
- ``compute_zvcf`` is the deprecated ``zvcf/1`` call site. It warns and
  delegates to ``compute_zvbl``, the same rename every other adapter carries.

The checks run in the method bodies, so they hold under ``python -O``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from src.engines.simscape._lifecycle import AdapterState
from src.shared.python.engine_core import zvcf_adapter as zc
from src.shared.python.simulation_backends.zvcf_v2 import (
    AdapterCapability,
    real_array,
)

if TYPE_CHECKING:
    from src.engines.simscape._lifecycle import LifecycleGuard

__all__ = ["SimscapeCounterfactualMixin"]


class SimscapeCounterfactualMixin:
    """ADR-0062 D5 ``unsupported`` declaration for the Simscape adapter."""

    if TYPE_CHECKING:
        _lifecycle: LifecycleGuard

        @property
        def dof(self) -> int:
            """Joint count of the loaded model (provided by the host)."""

        @staticmethod
        def _deferred_array(operation: str) -> np.ndarray:
            """Raise the canonical deferred-work error (provided by the host)."""

    def counterfactual_capability(self) -> AdapterCapability:
        """Report the ADR-0062 D5 capability: ``unsupported`` until #4006."""
        return AdapterCapability.UNSUPPORTED

    def compute_zvcf_v2(
        self, q: np.ndarray, v: np.ndarray, tau: np.ndarray
    ) -> np.ndarray:
        """Refuse ``zvcf/2`` with the typed error; never a fallback value.

        Raises:
            ZvcfUnsupportedError: always, while the capability is
                ``unsupported``.
        """
        del q, v, tau  # the refusal must not depend on the inputs
        zc.require_supported(self.counterfactual_capability())
        return self._deferred_array("compute_zvcf_v2")

    def compute_zvbl(self, q: np.ndarray) -> np.ndarray:
        """Rest baseline ``zvbl/1 = a(q, 0, 0)``, deferred to #4006.

        Raises:
            SimscapeStateError: if no model is loaded.
            ZvcfContractError: if ``q`` is not a finite real ``(dof,)`` array.
            SimscapeUnsupportedOperationError: always, once the inputs are valid.
        """
        self._lifecycle.require(
            AdapterState.LOADED, AdapterState.RUNNING, operation="compute_zvbl"
        )
        real_array(q, "q", (self.dof,))
        return self._deferred_array("compute_zvbl")

    def compute_zvcf(self, q: np.ndarray) -> np.ndarray:
        """Deprecated ``zvcf/1``: warn and delegate to :meth:`compute_zvbl`."""
        return zc.legacy(self.compute_zvbl, q)
