"""Characterization of how the Pinocchio C3D ``main`` forwards CLI options (#15029).

The solver itself needs Pinocchio, so it is replaced by a recorder: these tests pin the
positional paths and every keyword option ``main`` hands to ``match_pinocchio_c3d``.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import pytest

import scripts.match_pinocchio_c3d as cli

pytestmark = pytest.mark.unit

_DEFAULTS = {
    "ground_height_m": None,
    "t_start_s": 0.0,
    "t_end_s": None,
    "rate_hz": 360.0,
    "ik_iterations": 15,
    "cutoff_hz": 12.0,
    "mode": "both",
    "render_playback": False,
    "playback_stride": 3,
}


def _forwarded(monkeypatch: pytest.MonkeyPatch, argv: list[str]) -> dict[str, Any]:
    calls: list[dict[str, Any]] = []

    def recorder(*args: Any, **kwargs: Any) -> dict[str, Any]:
        options = [kwargs.pop("options", None), *args[4:]]
        for grouped in options:
            if dataclasses.is_dataclass(grouped) and not isinstance(grouped, type):
                kwargs.update(dataclasses.asdict(grouped))
        calls.append({"paths": [str(p) for p in args[:4]], **kwargs})
        return {}

    monkeypatch.setattr(cli, "match_pinocchio_c3d", recorder)
    monkeypatch.setattr(cli, "setup_logging", lambda verbose: None)
    assert cli.main(argv) == 0
    assert len(calls) == 1
    return calls[0]


def test_main_forwards_the_documented_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """With no flags, ``main`` passes the default paths and option values."""
    call = _forwarded(monkeypatch, [])
    assert call.pop("paths") == [
        "docs/development/full_body_models/evidence/ground_support/anthro_driver/"
        "full_body_spec_hipcal_scaled.json",
        "data/C3D_TA_Driver.c3d",
        "docs/development/full_body_models/evidence/ground_support/"
        "anthro_driver_shoot_g025/receipt.json",
        "evidence/matched/driver_full_pinocchio",
    ]
    assert call == _DEFAULTS


def test_main_forwards_every_option_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each option flag reaches the solver under its own keyword."""
    argv = ["--spec", "s.json", "--capture", "c.c3d", "--attachments-receipt", "r.json"]
    argv += ["--out", "o", "--ground-height", "0.02", "--t-start", "0.5"]
    argv += ["--t-end", "1.5", "--rate-hz", "240", "--ik-iterations", "7"]
    argv += ["--cutoff-hz", "8", "--mode", "trail_zero", "--render-playback"]
    argv += ["--playback-stride", "5", "--quiet"]
    call = _forwarded(monkeypatch, argv)
    assert call == {
        "paths": ["s.json", "c.c3d", "r.json", "o"],
        "ground_height_m": 0.02,
        "t_start_s": 0.5,
        "t_end_s": 1.5,
        "rate_hz": 240.0,
        "ik_iterations": 7,
        "cutoff_hz": 8.0,
        "mode": "trail_zero",
        "render_playback": True,
        "playback_stride": 5,
    }


def test_match_options_defaults_match_the_cli_defaults() -> None:
    """The options dataclass and the CLI agree on every default."""
    assert dataclasses.asdict(cli.MatchOptions()) == _DEFAULTS


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"mode": "neither"}, "mode must be one of"),
        ({"ik_iterations": 0}, "must be >= 1"),
        ({"playback_stride": 0}, "must be >= 1"),
        ({"rate_hz": 0.0}, "must be positive"),
        ({"cutoff_hz": -1.0}, "must be positive"),
    ],
)
def test_match_options_reject_invalid_values(
    override: dict[str, Any], message: str
) -> None:
    """Invalid options fail at construction, before any solver work."""
    with pytest.raises(ValueError, match=message):
        cli.MatchOptions(**override)


def test_match_options_are_frozen() -> None:
    """Options cannot change once a run has started."""
    options = cli.MatchOptions()
    with pytest.raises(dataclasses.FrozenInstanceError):
        options.mode = "optimum"  # type: ignore[misc]
