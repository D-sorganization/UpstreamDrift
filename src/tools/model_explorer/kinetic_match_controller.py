"""Headless Model Explorer controller for the kinetic match (#15685, K6).

The Model Explorer's kinetic-match surface (#15150 D10) calls the same
capability as REST and MCP,
:func:`src.sim_run.kinetic_match_capability.run_kinetic_match_capability`,
and adds the always-visible HUD provenance block (K4). No PyQt6 import: the
dialog in :mod:`src.tools.model_explorer.kinetic_match_dialog` builds its
request, suggested output path and summary text here and runs
:meth:`KineticMatchExplorerController.execute` on a background worker.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from src.shared.python.motion_matching.kinetic_hud_provenance import (
    build_kinetic_hud_provenance,
)
from src.sim_run.kinetic_match_capability import (
    RESPONSE_FIELDS,
    load_capability_settings,
    run_kinetic_match_capability,
)
from src.sim_run.remote_paths import resolve_roots

__all__ = [
    "DIALOG_INT_KEYS",
    "DIALOG_SETTINGS_PATH",
    "KineticMatchExplorerController",
    "load_dialog_settings",
]

_DEFAULT_REPLAY_MODE = "inverse_dynamics"
DIALOG_SETTINGS_PATH = Path(__file__).with_name("kinetic_match_dialog_settings.json")
#: Dialog settings that must be positive integers (milliseconds or pixels).
DIALOG_INT_KEYS = (
    "poll_interval_ms",
    "dialog_width",
    "dialog_height",
    "result_min_height",
)


def load_dialog_settings(path: Path = DIALOG_SETTINGS_PATH) -> dict[str, Any]:
    """Load and check the Kinetic Match dialog settings.

    Raises:
        ValueError: a size or interval is not a positive integer, or the output
            stem suffix is not a non-empty string.
    """
    settings = json.loads(path.read_text(encoding="utf-8"))
    for key in DIALOG_INT_KEYS:
        value = settings.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{key} must be a positive integer, got {value!r}")
    suffix = settings.get("output_stem_suffix")
    if not isinstance(suffix, str) or not suffix.strip():
        raise ValueError("output_stem_suffix must be a non-empty string")
    return settings


def _required_text(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string, got {type(value).__name__}")
    text = value.strip()
    if not text:
        raise ValueError(f"{name} must not be empty")
    return text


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

    def build_request(
        self,
        bundle: object,
        out: object,
        *,
        shaft_source: object = None,
        method: object = None,
    ) -> dict[str, str]:
        """Capability request from the dialog fields; unset options are omitted.

        Raises:
            TypeError: a field is not a string (options may also be ``None``).
            ValueError: a path or a given option is blank.
        """
        request = {
            "bundle": _required_text(bundle, "bundle"),
            "out": _required_text(out, "out"),
        }
        for name, value in (("shaft_source", shaft_source), ("method", method)):
            if value is not None:
                request[name] = _required_text(value, name)
        return request

    def option_values(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """The shaft sources and methods the kinetic match accepts."""
        from src.shared.python.motion_matching import kinetic_match

        return tuple(kinetic_match.SHAFT_SOURCES), tuple(kinetic_match.METHODS)

    def default_out(self, bundle: object) -> str:
        """Suggested output bundle for ``bundle``, below the output root."""
        stem = Path(_required_text(bundle, "bundle")).stem
        settings = load_dialog_settings()
        capability = load_capability_settings()
        _, out_root = resolve_roots(capability["roots"])
        name = f"{stem}{settings['output_stem_suffix']}{capability['bundle_suffix']}"
        return str(out_root / name)

    def summary_text(self, view: Mapping[str, Any]) -> str:
        """Readable receipt summary of a :meth:`view_model` result.

        Raises:
            ValueError: ``view`` lacks the HUD block.
        """
        hud = view.get("hud")
        if not isinstance(hud, Mapping):
            raise ValueError("kinetic match view lacks its hud block")
        lines = [f"Verdict: {view['verdict']}"]
        lines += [f"Reason: {reason}" for reason in view["reasons"]]
        lines += [f"Peak {name}: {value}" for name, value in view["peaks"].items()]
        lines += [
            f"Method: {view['method']}",
            f"Output bundle: {view['out_bundle']}",
            f"Receipt: {view['receipt_path']}",
            "",
            *hud["lines"],
        ]
        return "\n".join(lines)
