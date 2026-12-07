"""HRG-D3 (#13174): labelled address, top and impact stills of the v2 trunk visuals.

Builds a full-body-v2 same-input bundle by migrating the MuJoCo ``q_track`` from
``ground_support/anthro_driver_drake`` (via ``scripts.same_input_bundle export``),
renders through ``scripts.render_golfer_realism_showcase --v2-spec``, and writes
``receipt.json`` beside the PNGs. Event frames come from the v1 bundle's shared
``club_face`` rules; trunk migration can move the face centre enough that impact
detection on the v2 trajectory fails, so the v1 indices are reused at equal times.

Usage (Linux, MuJoCo; ``MUJOCO_GL=osmesa`` when EGL is unavailable)::

    MUJOCO_GL=osmesa python3 \\
        docs/development/full_body_models/evidence/trunk_visuals/render_trunk_visuals_evidence.py

Migration uses the input bundle's hash-validated embedded source spec, never a
mutable repository default. The v2 trunk is derived from the run's committed
uncalibrated base (``full_body_v1_source_spec.json``), because L5/S1 placement
refuses a hip-calibrated spec. The run's calibration is then carried onto the
v2 spec, so the run's coordinates drive the body they were tracked on (#15670). The derived bundle records source/derived spec,
input bundle and migration implementation hashes. The v1 bundle's ball-impact
plan and reference split are re-armed onto the derived run, so the evidence
bundle records a contact instead of ``ball_impact: null`` (#16055). Stills are
visual evidence only, not physics validation.
"""

from __future__ import annotations

import hashlib
import json
import shlex
import subprocess
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[5]
EVIDENCE = Path(__file__).resolve().parent
DRAKE_RUN = ROOT / (
    "docs/development/full_body_models/evidence/ground_support/anthro_driver_drake"
)
V2_SPEC = EVIDENCE / "full_body_v2_anthro_driver.json"
V1_BASE_SPEC = EVIDENCE / "full_body_v1_source_spec.json"
V2_BUNDLE = EVIDENCE / "driver_v2_bundle.npz"
OUT = EVIDENCE / "render_out"
RECEIPT = EVIDENCE / "receipt.json"
EXPORT_DURATION_S = 1.65


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_head() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=ROOT)
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"
    return out.strip()


def _export_v1_bundle(tmp: Path) -> Path:
    out = tmp / "anthro_driver_drake_v1.npz"
    cmd = [
        sys.executable,
        "-m",
        "scripts.same_input_bundle",
        "export",
        "--run-dir",
        str(DRAKE_RUN),
        "--out",
        str(out),
        "--duration",
        str(EXPORT_DURATION_S),
    ]
    subprocess.run(cmd, check=True, cwd=ROOT)
    return out


def _build_v2_bundle(v1_bundle: Path) -> tuple[bytes, Path]:
    """Derive and migrate from the validated bundle's exact model specification."""
    from src.shared.python.motion_matching import full_body_migration as migration
    from src.shared.python.motion_matching.full_body_v2_calibration import (
        carry_calibration,
    )
    from src.shared.python.motion_matching.full_body_v2_geometry import (
        derive_landmark_v2_spec,
    )
    from src.shared.python.motion_matching.same_input import InputBundle
    from src.shared.python.motion_matching.same_input.reference import (
        bundle_impact_plan,
        generate_reference_bundle,
    )

    loaded = InputBundle.load(v1_bundle)
    v1_doc = json.loads(loaded.spec_bytes)
    base_doc = json.loads(V1_BASE_SPEC.read_text(encoding="utf-8"))
    trunk_doc = derive_landmark_v2_spec(
        base_doc, provenance="HRG-D3 trunk stills evidence (#13174)"
    )
    v2_doc = carry_calibration(trunk_doc, base_doc, v1_doc)
    v2_bytes = json.dumps(v2_doc, sort_keys=True).encode("utf-8")
    q_v2 = migration.TrunkMigrator(v1_doc, v2_doc).migrate_coordinates(
        loaded.reference_q, loaded.coordinate_order
    )
    times = loaded.dt_s * np.arange(len(q_v2))
    impact, split = bundle_impact_plan(loaded)
    bundle = generate_reference_bundle(
        v2_bytes,
        times,
        q_v2,
        impact=impact,
        split_time_s=split,
        provenance={
            "issue": "13174",
            "source_run": "ground_support/anthro_driver_drake",
            "source_v1_bundle_sha256": _sha256(v1_bundle),
            "source_v1_spec_sha256": loaded.spec_sha256,
            "derived_v2_spec_sha256": hashlib.sha256(v2_bytes).hexdigest(),
            "migration_source_sha256": _sha256(Path(migration.__file__)),
            "impact_plan_source": "v1 bundle plan re-armed; the v2 run latches "
            "its own contact (#16055)",
            "event_frames_source": (
                "v1 MuJoCo face-centre rules on the same-input export"
            ),
        },
    )
    V2_SPEC.write_bytes(v2_bytes)
    bundle.save(V2_BUNDLE)
    return v2_bytes, V2_BUNDLE


def _render_stills(v1_bundle: Path, argv_tail: list[str]) -> Path:
    from scripts import render_golfer_realism_showcase as showcase
    from scripts import render_v2_trunk_stills as stills
    from src.shared.python.motion_matching.same_input import InputBundle
    from src.tools.native_viewer_export.core import SwingInput

    v1_loaded = InputBundle.load(v1_bundle)
    v1_swing = SwingInput(
        v1_loaded, v1_loaded.reference_q, "capture-A_driver", "Driver", "mujoco"
    )
    frames = stills.detect_event_frames(v1_swing)

    argv = [
        "--v2-spec",
        str(V2_SPEC),
        "--swing",
        f"driver={V2_BUNDLE}",
        "--engines",
        "mujoco",
        "--views",
        "face_on,dtl",
        "--out",
        str(OUT),
        "--capture",
        "capture-A",
    ]
    plan = showcase.plan_from_args(showcase.build_parser().parse_args(argv))
    argv_join = argv_tail or argv
    command = shlex.join(
        ["python3", "-m", "scripts.render_golfer_realism_showcase", *argv_join]
    )
    plan = replace(plan, command=command)
    settings = replace(showcase.settings_for(plan), overlays=False, hud=False)
    manifest = stills.render_v2_stills(
        plan, settings, event_finder=lambda _swing: dict(frames)
    )
    return manifest


def _write_receipt(
    manifest: Path, spec_sha256: str, event_frames: dict[str, int]
) -> None:
    doc = json.loads(manifest.read_text(encoding="utf-8"))
    stills = doc.get("stills", [])
    by_event: dict[str, dict[str, str]] = {}
    for row in stills:
        by_event.setdefault(row["event"], {})[row["view"]] = _sha256(
            OUT / Path(row["file"])
        )
    body: dict[str, Any] = {
        "issue": 13174,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "verified_main_sha": _git_head(),
        "command": doc.get("command"),
        "spec_sha256": spec_sha256,
        "event_frames": event_frames,
        "manifest": manifest.relative_to(EVIDENCE).as_posix(),
        "stills_sha256": by_event,
        "note": (
            "Event frames from v1 same-input export face-centre rules; "
            "v2 trunk migration preserves sample times."
        ),
    }
    RECEIPT.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    """Export the v1 bundle, migrate the trunk to v2, and render the stills.

    Re-arms the v1 ball-impact plan on the derived run, detects the event
    frames from the v1 face-centre rules, renders the labelled stills, and
    writes ``receipt.json`` beside them.
    """
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        v1_bundle = _export_v1_bundle(Path(tmpdir))
        spec_bytes, _ = _build_v2_bundle(v1_bundle)
        from src.shared.python.motion_matching.same_input import InputBundle
        from src.tools.native_viewer_export.core import SwingInput
        from scripts.render_v2_trunk_stills import detect_event_frames

        v1_loaded = InputBundle.load(v1_bundle)
        frames = detect_event_frames(
            SwingInput(
                v1_loaded, v1_loaded.reference_q, "capture-A_driver", "Driver", "mujoco"
            )
        )
        manifest = _render_stills(v1_bundle, sys.argv[1:])
        _write_receipt(manifest, hashlib.sha256(spec_bytes).hexdigest(), frames)
    print(f"wrote receipt {RECEIPT}")  # noqa: T201
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
