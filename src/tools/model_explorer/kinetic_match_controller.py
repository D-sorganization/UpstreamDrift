"""Headless Model Explorer controller for the kinetic match (#15685, K6).

The Model Explorer's kinetic-match surface (#15150 D10) calls the same
capability as REST and MCP,
:func:`src.sim_run.kinetic_match_capability.run_kinetic_match_capability`,
and adds the always-visible HUD provenance block (K4). No PyQt6 import: a
widget binds to :meth:`KineticMatchExplorerController.execute` later.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from src.shared.python.motion_matching.kinetic_hud_provenance import (
    build_kinetic_hud_provenance,
)
from src.sim_run.kinetic_match_capability import (
    RESPONSE_FIELDS,
    run_kinetic_match_capability,
)

__all__ = ["KineticMatchExplorerController"]

_DEFAULT_REPLAY_MODE = "inverse_dynamics"


class KineticMatchExplorerController:
    """Run a kinetic match and shape the Model Explorer view model."""

    response_fields: tuple[str, ...] = RESPONSE_FIELDS

    def execute(self, request: Mapping[str, object]) -> dict[str, Any]:
        """Run the shared capability on ``request`` and attach the HUD.

        Raises the capability's ``TypeError`` / ``ValueError`` for a bad
        request.
        """
        return self.view_model(run_kinetic_match_capability(dict(request)))

    def view_model(self, response: Mapping[str, Any]) -> dict[str, Any]:
        """``response`` (every name in ``RESPONSE_FIELDS``) plus ``hud``."""
        missing = [name for name in RESPONSE_FIELDS if name not in response]
        if missing:
            raise ValueError(f"kinetic match response lacks {missing}")
        receipt: Mapping[str, Any] = response["receipt"]
        settings: Mapping[str, Any] = receipt["settings"]
        peaks: Mapping[str, Any] = receipt["peaks"]
        hud = build_kinetic_hud_provenance(
            replay_mode=receipt.get("replay_mode", _DEFAULT_REPLAY_MODE),
            shaft_source=settings["shaft_source"],
            bilateral_grip=True,
            regularisation_grip=settings["regularisation_grip"],
            peak_root_residual_n=peaks.get("root_residual_n"),
            peak_grip_force_n=peaks.get("grip_force_n"),
        )
        view = {name: response[name] for name in RESPONSE_FIELDS}
        view["hud"] = hud.as_dict()
        return view
