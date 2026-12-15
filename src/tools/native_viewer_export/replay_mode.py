"""How a clip's motion was produced, labelled on every clip (#15150, D3).

Four honest modes, decided from the bundle and never guessed:

* kinematic replay: every effort is zero, the motion is recorded, not simulated;
* feedback-tracked dynamics: non-zero efforts written by the closed-loop tracker
  (the bundle's provenance records its ``controller``);
* open-loop dynamics from t0: efforts replayed from an initial state, declared by
  the bundle's ``replay_mode`` provenance field;
* inverse dynamics: the recorded motion with the efforts that inverse dynamics
  and allocation give for it (the kinetic match, #15685), declared the same
  way. The motion is not simulated.

Anything else is ``unknown_replay_mode``. Labels and keys live in
``replay_mode_settings.json``.
"""

from __future__ import annotations

import json
from enum import Enum
from pathlib import Path
from typing import Any

from src.tools.native_viewer_export.kinematic_replay import is_kinematic_replay

SETTINGS_PATH = Path(__file__).with_name("replay_mode_settings.json")


class ReplayMode(str, Enum):
    """The replay mode of a clip; the value is the manifest string."""

    KINEMATIC = "kinematic_replay"
    FEEDBACK_TRACKED = "feedback_tracked_dynamics"
    OPEN_LOOP = "open_loop_dynamics"
    INVERSE_DYNAMICS = "inverse_dynamics"
    UNKNOWN = "unknown_replay_mode"


def _read(path: Path | None = None) -> dict[str, Any]:
    return json.loads((path or SETTINGS_PATH).read_text(encoding="utf-8"))


def load_labels(path: Path | None = None) -> dict[str, str]:
    """Display text per mode value; ``ValueError`` if a mode has no label."""
    labels = _read(path)["labels"]
    missing = [m.value for m in ReplayMode if not str(labels.get(m.value, "")).strip()]
    if missing:
        raise ValueError(f"replay mode label missing for {missing}")
    return {m.value: str(labels[m.value]) for m in ReplayMode}


def display_text(mode: ReplayMode) -> str:
    """The label text of ``mode``; ``TypeError`` for anything else."""
    if not isinstance(mode, ReplayMode):
        raise TypeError(f"mode must be a ReplayMode, got {type(mode).__name__}")
    return load_labels()[mode.value]


def hud_line(mode: ReplayMode) -> str:
    """The HUD line stating ``mode``."""
    return f"{_read()['hud_prefix']}{display_text(mode)}"


_DECLARABLE = frozenset(
    m.value
    for m in (
        ReplayMode.FEEDBACK_TRACKED,
        ReplayMode.OPEN_LOOP,
        ReplayMode.INVERSE_DYNAMICS,
    )
)


def replay_mode_of(bundle: Any) -> ReplayMode:
    """Mode of ``bundle``: zero efforts decide kinematic; else a declared
    dynamics label, else a recorded tracker controller; else unknown.

    Raises ``ValueError`` for an empty effort table.
    """
    if is_kinematic_replay(bundle):
        return ReplayMode.KINEMATIC
    settings = _read()
    provenance = getattr(bundle, "provenance", None) or {}
    declared = provenance.get(settings["provenance_key"])
    if declared in _DECLARABLE:
        return ReplayMode(declared)
    if declared is None and provenance.get(settings["controller_key"]):
        return ReplayMode.FEEDBACK_TRACKED
    return ReplayMode.UNKNOWN


def hud_line_of(bundle: Any) -> str:
    """The HUD line for the replay mode recorded in ``bundle``."""
    return hud_line(replay_mode_of(bundle))


def null_space_prefix() -> str:
    """HUD text before a recorded null-space note."""
    return str(_read()["null_space_prefix"])


def null_space_hud_line(bundle: Any) -> str | None:
    """The HUD line stating the bundle's recorded null-space note (#15685, K4).

    A kinetic match writes one solution in the null space of the closed arm
    loop and records which controller or objective chose it. Returns ``None``
    for a kinematic replay (no forces are shown) or a bundle with no
    kinetic-match receipt. Raises ``ValueError`` when the receipt is not a
    mapping or its note is missing, blank or not text, so a forces render
    never drops the note silently.
    """
    if replay_mode_of(bundle) is ReplayMode.KINEMATIC:
        return None
    settings = _read()
    provenance = getattr(bundle, "provenance", None) or {}
    receipt_key = settings["receipt_key"]
    if receipt_key not in provenance:
        return None
    receipt = provenance[receipt_key]
    if not isinstance(receipt, dict):
        raise ValueError(f"{receipt_key} receipt must be a mapping")
    note = receipt.get(settings["null_space_key"])
    if not isinstance(note, str) or not note.strip():
        raise ValueError(f"{receipt_key} receipt has no null-space note")
    return f"{settings['null_space_prefix']}{note.strip()}"


def hud_lines_of(bundle: Any) -> tuple[str, ...]:
    """Replay-mode line, then the null-space note when the bundle records one.

    Postcondition: the first line is always :func:`hud_line_of`.
    """
    note = null_space_hud_line(bundle)
    mode = hud_line_of(bundle)
    return (mode,) if note is None else (mode, note)
