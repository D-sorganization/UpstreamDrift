"""Closure residual of every engine over the canned swing (OSV-2, #11728).

One report per club: MuJoCo, Drake and Pinocchio through their matching plants,
OpenSim through the native weld frames of the generated model, and MyoSuite
(whose retargeted scene needs the pinned ``myo_sim`` assets).  Each engine that
cannot supply a residual is reported unavailable with the reason.
"""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from scripts.set_spec_grip_rotation import read_totals
from src.shared.python.contracts import ensure
from src.shared.python.grip_contact.closure_series import (
    GripClosureSeries,
    closure_series_from_residuals,
)
from src.shared.python.grip_contact.swing_input import (
    CoordinateSwing,
    load_coordinate_swing,
)
from src.shared.python.motion_matching.execution.grip_rotation import (
    apply_grip_rotation,
)
from src.shared.python.motion_matching.full_body_spec import canonical_sha256

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/fixtures/club_face"
SPECS = ROOT / "docs/development/full_body_models"
GRIP_BASES = ("fixture", "current")
PLANT_ENGINES = ("mujoco", "drake", "pinocchio")
CLUBS = ("driver", "iron7")


def _plant_series(engine: str, spec: dict[str, Any], q: Any) -> GripClosureSeries:
    from src.shared.python.motion_matching.pipeline.plant import (  # noqa: PLC0415
        get_plant,
    )

    try:
        plant = get_plant(engine, spec)
    except Exception as exc:  # noqa: BLE001 - any build failure is "unavailable"
        return GripClosureSeries.unavailable(engine, f"{type(exc).__name__}: {exc}")
    return closure_series_from_residuals(engine, plant.closure_residuals, q)


def _myosuite_series() -> GripClosureSeries:
    from src.engines.physics_engines.myosuite.python import (  # noqa: PLC0415
        golfer_scene,
    )

    scene = golfer_scene.resolve_golfer_scene()
    if scene.is_placeholder:
        return GripClosureSeries.unavailable(
            "myosuite", "pinned myo_sim assets unavailable: placeholder scene"
        )
    return GripClosureSeries.unavailable(
        "myosuite",
        "no canned swing in the MyoSuite retargeted coordinate space is committed",
    )


def replay_spec(club: str, grip: str) -> dict[str, Any]:
    """Resolve the grip recorded with the swing or explicitly request today's.

    Driver coordinates were solved for the A2 wrist transforms (#14551,
    #14763). Restoring those transforms qualifies replay consistency alone.
    It does not qualify the wrist posture or modify the deployed model.
    """
    if club not in CLUBS or grip not in GRIP_BASES:
        raise ValueError(f"Expected a club in {CLUBS} and grip in {GRIP_BASES}")
    spec: dict[str, Any] = json.loads(
        (SPECS / f"full_body_spec_anthro_{club}.json").read_bytes()
    )
    if grip == "fixture" and club == "driver":
        receipt = SPECS / "evidence/grip_roll/neutral_grip_a2.json"
        spec, _ = apply_grip_rotation(spec, read_totals(receipt))
    return spec


def _opensim_series(spec: dict[str, Any], swing: CoordinateSwing) -> GripClosureSeries:
    """Build the weld from the identical replay geometry, without visual assets."""
    from src.engines.physics_engines.opensim.python.full_body_osim import (
        ClubVisuals,
        export_full_body_osim,
    )
    from src.engines.physics_engines.opensim.python.grip_closure import (
        weld_closure_series,
    )

    xml, _ = export_full_body_osim(spec, club=ClubVisuals(geometry_ref=None))
    with TemporaryDirectory() as directory:
        path = Path(directory) / "grip_replay.osim"
        path.write_text(xml, encoding="utf-8")
        return weld_closure_series(path, swing.names, swing.q)


def swing_closure_report(
    club: str, *, grip: str = "fixture"
) -> dict[str, dict[str, object]]:
    """Measure a single recorded trajectory with one declared grip basis."""
    spec = replay_spec(club, grip)
    swing = load_coordinate_swing(
        FIXTURES / f"swing_q_{club}.npz",
        FIXTURES / "address_poses.json",
        club,
        spec["coordinate_order"],
    )
    record = json.loads((FIXTURES / "provenance.json").read_bytes())["clubs"][club]
    historical = grip == "fixture" and club == "driver"
    if swing.sha256 != record["fixture_sha256"] or (
        historical and record.get("neutral_grip_resolve", {}).get("issue") != 14551
    ):
        raise ValueError("Swing fixture does not match the recorded grip provenance")
    identity = {
        "grip_basis": "fixture-a2" if historical else grip,
        "spec_sha256": canonical_sha256(spec),
        "fixture_sha256": swing.sha256,
    }
    series = [_plant_series(engine, spec, swing.q) for engine in PLANT_ENGINES]
    series.extend((_opensim_series(spec, swing), _myosuite_series()))
    ensure(
        all(s.residual_m is None or s.residual_m.size == len(swing.q) for s in series),
        "Every available engine must account for the entire swing",
    )
    return {
        s.engine: {
            **s.as_document(),
            **identity,
            "residual_kind": (
                "weld_log_linear"
                if s.engine == "pinocchio"
                else "frame_distance"
                if s.engine in ("mujoco", "drake", "opensim")
                else None
            ),
        }
        for s in series
    }


def main(argv: list[str] | None = None) -> int:
    """Write both club reports with the grip basis chosen at the command line."""
    import argparse  # noqa: PLC0415

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="JSON report path (OpenSim writes its own log lines to stdout)",
    )
    parser.add_argument(
        "--grip",
        choices=GRIP_BASES,
        default="fixture",
        help="Replay the fixture grip (historical A2 for driver) or compare the current model on unchanged coordinates.",
    )
    args = parser.parse_args(argv)
    report = {club: swing_closure_report(club, grip=args.grip) for club in CLUBS}
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
