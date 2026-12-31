"""Showcase inventory: computed-but-unshown modules with validation status (#18162).

Canonical structured inventory for ``docs/portfolio/showcase_inventory.md``.
Every module, test, and caller path below was re-verified against
``origin/main`` when this inventory landed. No candidate has validated
output for the showcased swing in this checkout (the reviewed source
exports live outside it), so no candidate is scheduled for production.

Run ``python -m scripts.showcase_inventory`` to check the inventory
against the checkout, or ``--write-doc`` to regenerate the document.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

VERDICTS = ("ready-to-video", "needs-validation-or-wiring", "do-not-show")

MJ = "src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf"
SP = "src/shared/python"
V = "src/tools/native_viewer_export"


@dataclass(frozen=True)
class InventoryEntry:
    """One computed-but-unshown (or already-shown) candidate module."""

    name: str
    module: str
    computes: str
    tests: tuple[str, ...]
    callers: tuple[str, ...]
    overlap: str
    verdict: str
    reason: str
    validated_for_showcased_swing: bool
    scheduled_for_production: bool


def _entry(
    name: str,
    module: str,
    computes: str,
    tests: tuple[str, ...],
    callers: tuple[str, ...],
    overlap: str,
    verdict: str,
    reason: str,
) -> InventoryEntry:
    # Nothing in this inventory was run on the showcased swing: the
    # reviewed exports are outside the checkout, so validated output and
    # production scheduling stay False until a lane proves otherwise.
    return InventoryEntry(
        name=name,
        module=module,
        computes=computes,
        tests=tests,
        callers=callers,
        overlap=overlap,
        verdict=verdict,
        reason=reason,
        validated_for_showcased_swing=False,
        scheduled_for_production=False,
    )


ENTRIES: tuple[InventoryEntry, ...] = (
    _entry(
        "Segment angular momentum",
        f"{SP}/body_part_viz/mujoco_segment_angular_momentum.py",
        "Per-body and segment-group angular momentum about whole-body CoM",
        ("tests/unit/body_part_viz/test_mujoco_segment_angular_momentum.py",),
        (f"{MJ}/angmom_glyph_overlay.py",),
        "None listed among showcase videos 01, 02, 05, 06, 07, 09",
        "ready-to-video",
        "Kinematics only and wired as a GUI overlay; needs a render path "
        "(no exporter flag). Not validated on the showcased swing.",
    ),
    _entry(
        "Grip wrench",
        f"{SP}/biomechanics/grip_wrench.py",
        "Per-hand wrench, midhands net force and equivalent couple",
        (
            "tests/unit/biomechanics/test_grip_wrench.py",
            "tests/unit/tools/native_viewer_export/test_midhands_15720.py",
        ),
        (f"{V}/midhands.py", f"{V}/cli.py"),
        "Grip impulse; hand-path force",
        "ready-to-video",
        "Net force and couple only; the per-hand split is a modelled "
        "allocation. Not validated on the showcased swing.",
    ),
    _entry(
        "Coordination",
        f"{SP}/analysis/coordination_metrics.py",
        "Vector-coding angle, relative phase, correlation, lag",
        ("tests/unit/analysis/test_coordination_metrics.py",),
        (f"{MJ}/advanced_gui_methods.py",),
        "Near X-factor (video 06)",
        "needs-validation-or-wiring",
        "Check pelvis/torso joint mapping on the fitted model first.",
    ),
    _entry(
        "Whole-system angular momentum",
        f"{SP}/analysis/angular_momentum.py",
        "Peak, mean, variability of a supplied momentum series",
        ("tests/unit/analysis/test_angular_momentum.py",),
        (f"{SP}/analysis/reporting.py",),
        "None listed",
        "needs-validation-or-wiring",
        "Summary only and no writer found for the series; use the "
        "segment provider instead.",
    ),
    _entry(
        "Shaft-flex player metrics",
        f"{SP}/analysis/shaft_flex_player_metrics.py",
        "Impact speed, deflection, elastic power, hand work per rollout",
        ("tests/unit/analysis/test_shaft_flex_player_metrics_15824.py",),
        (),
        "Energy, hand-path work, four-flex video (09)",
        "needs-validation-or-wiring",
        "No producer calls it; tests only.",
    ),
    _entry(
        "Swing metrics",
        f"{SP}/analysis/swing_metrics.py",
        "Range of motion, tempo, X-factor and rate",
        ("tests/unit/analysis/test_swing_metrics.py",),
        (
            f"{SP}/analysis/reporting.py",
            "src/api/services/analysis_service.py",
        ),
        "X-factor shown (video 06)",
        "needs-validation-or-wiring",
        "Only tempo and ROM are new; tempo finds transition by a speed heuristic.",
    ),
    _entry(
        "Wrist lever angle",
        f"{SP}/swing_comparison/metrics.py",
        "Lead forearm to shaft angle through the swing",
        ("tests/unit/swing_comparison/test_metrics.py",),
        (),
        "None listed",
        "needs-validation-or-wiring",
        "Only reached via compare(); map fit points to marker names.",
    ),
    _entry(
        "Trunk tilt and side bend",
        f"{SP}/biomechanics/posture_impact_metrics.py",
        "Forward tilt and lateral bend at swing events",
        ("tests/unit/biomechanics/test_posture_impact_metrics.py",),
        (),
        "Translations part duplicates sway gap",
        "needs-validation-or-wiring",
        "The posture part has no caller; tests only.",
    ),
    _entry(
        "Swing posture",
        f"{SP}/biomechanics/swing_posture_metrics.py",
        "Four pelvis and trunk geometry metrics at events",
        ("tests/unit/biomechanics/test_swing_posture_metrics.py",),
        (),
        "Sway gap, pelvis/thorax centres",
        "needs-validation-or-wiring",
        "No caller; partly duplicate.",
    ),
    _entry(
        "Rotation timing",
        f"{SP}/biomechanics/rotation_timing.py",
        "When fractions of angular travel occur around an event",
        ("tests/unit/biomechanics/test_rotation_timing.py",),
        (f"{SP}/biomechanics/rotation_timing_report.py",),
        "Kinematic-sequence video (06)",
        "needs-validation-or-wiring",
        "Report helper only; no swing entry point.",
    ),
    _entry(
        "Contact reaction",
        f"{SP}/physics/contact_reaction_decomposition.py",
        "Pointwise attribution of constraint reaction by source",
        ("tests/unit/test_contact_reaction_decomposition.py",),
        (),
        "Drift share, ZTCF/ZVCF",
        "needs-validation-or-wiring",
        "Package re-export and tests only; no engine adapter found.",
    ),
    _entry(
        "Shot dispersion",
        f"{V}/shot_dispersion.py",
        "Flight spread from random grip roll and ball position",
        ("tests/unit/tools/native_viewer_export/test_shot_dispersion_15150.py",),
        (f"{V}/cli.py",),
        "Ball-flight video (02)",
        "needs-validation-or-wiring",
        "Spreads are labelled illustrative, not measured.",
    ),
    _entry(
        "Kinematic sequence",
        f"{SP}/biomechanics/kinematic_sequence.py",
        "Order and timing of segment peak speeds",
        ("tests/unit/biomechanics/test_kinematic_sequence.py",),
        (
            f"{MJ}/advanced_gui_methods.py",
            "src/api/services/analysis_service.py",
        ),
        "Video 06 (showcase sequence)",
        "do-not-show",
        "Already a showcase video. The API engine-driven path needs "
        "get_segment_angular_velocities, which no engine under src/ "
        "defines (guarded by hasattr in analysis_service.py).",
    ),
    _entry(
        "Ball flight",
        f"{SP}/physics/swing_ball_flight_pipeline.py",
        "Drag, lift and spin-decay trajectory",
        ("tests/unit/physics/test_swing_ball_flight_pipeline_5337.py",),
        (f"{V}/flight_tracer.py",),
        "Video 02 (showcase swing)",
        "do-not-show",
        "Already a showcase video; model prediction, not measurement.",
    ),
    _entry(
        "Impact",
        f"{SP}/physics/impact_model",
        "Rigid-body club-ball launch conditions",
        ("tests/unit/impact_model/test_impact_solver_a_p_i.py",),
        (f"{SP}/physics/swing_ball_flight_pipeline.py",),
        "Video 01 (showcase impact)",
        "do-not-show",
        "Already a showcase video, reached via the ball-flight pipeline.",
    ),
    _entry(
        "Shaft",
        f"{SP}/physics/flexible_shaft.py",
        "Beam and finite-element shaft deflection",
        ("tests/unit/motion_matching/test_flexible_shaft_default_15684.py",),
        (f"{SP}/motion_matching/club_shaft_chain.py",),
        "Videos 01 and 09",
        "do-not-show",
        "Already in showcase videos.",
    ),
    _entry(
        "ISP force",
        f"{SP}/biomechanics/isp_force_metrics.py",
        "MacKenzie net-force components; plane-motion rates",
        ("tests/unit/biomechanics/test_isp_force_metrics_16017.py",),
        (f"{V}/swing_plane_panels.py",),
        "Net force and swing plane",
        "do-not-show",
        "Duplicate; the plane-motion rates part has no caller.",
    ),
    _entry(
        "Interface power",
        f"{SP}/biomechanics/robertson_winter_interface_power.py",
        "Force and moment power at each joint interface",
        ("tests/unit/biomechanics/test_robertson_winter_interface_power.py",),
        (f"{MJ}/physics_engine.py",),
        "Joint power, transfer, net intersegment forces",
        "do-not-show",
        "Duplicate of shown joint-power content.",
    ),
    _entry(
        "Stability",
        f"{SP}/analysis/stability_metrics.py",
        "Horizontal CoM-CoP distance and inclination",
        ("tests/unit/analysis/test_stability_metrics.py",),
        (f"{SP}/analysis/reporting.py",),
        "Ground-reaction video (05) with CoP and CoM",
        "do-not-show",
        "Duplicate; CoP is modelled (no force plates).",
    ),
    _entry(
        "CoP trace",
        f"{SP}/biomechanics/cop_trace_renderer.py",
        "CoP path segments and CoM ground symbol",
        ("tests/unit/biomechanics/test_grf_cop_physics_and_cog_15776.py",),
        (),
        "Ground-reaction videos (05)",
        "do-not-show",
        "Duplicate; tests only.",
    ),
    _entry(
        "Passive squaring",
        f"{SP}/biomechanics/shallowing/passive_squaring.py",
        "m*r*omega^2 force times signed offset, returned as wrist moment",
        ("tests/unit/shared_python/test_passive_squaring.py",),
        (),
        "None listed",
        "needs-validation-or-wiring",
        "Earlier defect fixed on main: in_plane_radius_m now supplies "
        "the second length. Still tests only, with no caller.",
    ),
    _entry(
        "Force-source attribution",
        f"{SP}/biomechanics/force_source_attribution.py",
        "Source attribution via a pinned external contract",
        ("tests/unit/biomechanics/test_force_source_attribution.py",),
        ("scripts/research/proximal_distal_energy/run_force_source_optimization.py",),
        "Drift share, synthetic ratio",
        "do-not-show",
        "Double pendulum only; not the fitted body.",
    ),
    _entry(
        "PCA",
        f"{SP}/analysis/pca_analysis.py",
        "Principal components; joint peak order",
        ("tests/unit/analysis/test_pca_analysis.py",),
        (f"{SP}/validation_pkg/statistical_analysis.py",),
        "Peak order duplicates video 06",
        "do-not-show",
        "Little meaning from one swing.",
    ),
    _entry(
        "Nonlinear dynamics",
        f"{SP}/analysis/nonlinear_dynamics.py",
        "Divergence, recurrence, entropy, fractal measures",
        ("tests/unit/analysis/test_nonlinear_dynamics.py",),
        (
            f"{SP}/plotting/renderers/signal.py",
            f"{SP}/plotting/renderers/stability.py",
        ),
        "None listed",
        "do-not-show",
        "Not defensible on one short transient swing. The earlier "
        "missing compute_lyapunov_divergence defect is fixed on main "
        "(defined and tested).",
    ),
    _entry(
        "DTW comparison",
        f"{SP}/biomechanics/swing_comparison.py",
        "Time-warped similarity of two swings",
        ("tests/unit/test_swing_comparison.py",),
        (),
        "None listed",
        "do-not-show",
        "Needs a second swing.",
    ),
    _entry(
        "Swing band",
        f"{SP}/biomechanics/swing_band.py",
        "Spread of repeated attempts against a reference",
        ("tests/unit/biomechanics/test_swing_band.py",),
        (),
        "None listed",
        "do-not-show",
        "Needs repeated swings; plot helper only.",
    ),
    _entry(
        "Displacement",
        f"{SP}/biomechanics/displacement.py",
        "Point displacement difference between two recordings",
        ("tests/unit/biomechanics/test_displacement.py",),
        (),
        "Sway gap",
        "do-not-show",
        "Needs two recordings; handout helper only.",
    ),
)


def _text_errors(label: str, value: object) -> list[str]:
    if isinstance(value, bool) or not isinstance(value, str) or not value.strip():
        return [f"{label}: must be a non-empty string"]
    if any(ch in value for ch in ("\n", "|")):
        return [f"{label}: must not contain newline or pipe"]
    return []


def validate_entries(entries: tuple[InventoryEntry, ...], root: Path) -> list[str]:
    """Return contract violations; an empty list means the inventory holds."""
    errors: list[str] = []
    seen: set[str] = set()
    for entry in entries:
        label = entry.name if isinstance(entry.name, str) else repr(entry.name)
        errors += _text_errors(f"{label}.name", entry.name)
        errors += _text_errors(f"{label}.module", entry.module)
        errors += _text_errors(f"{label}.computes", entry.computes)
        errors += _text_errors(f"{label}.overlap", entry.overlap)
        errors += _text_errors(f"{label}.reason", entry.reason)
        if isinstance(entry.name, str):
            if entry.name in seen:
                errors.append(f"{label}: duplicate name")
            seen.add(entry.name)
        if entry.verdict not in VERDICTS:
            errors.append(f"{label}: unknown verdict {entry.verdict!r}")
        if type(entry.validated_for_showcased_swing) is not bool:
            errors.append(
                f"{label}: validated_for_showcased_swing must be bool, "
                f"got {type(entry.validated_for_showcased_swing).__name__}"
            )
        elif entry.scheduled_for_production and not entry.validated_for_showcased_swing:
            errors.append(
                f"{label}: scheduled for production without validated "
                "output for the showcased swing"
            )
        if type(entry.scheduled_for_production) is not bool:
            errors.append(f"{label}: scheduled_for_production must be bool")
        if isinstance(entry.module, str) and entry.module:
            if not (root / entry.module).exists():
                errors.append(f"{label}: module missing: {entry.module}")
        for kind, paths in (
            ("test", entry.tests),
            ("caller", entry.callers),
        ):
            if not isinstance(paths, tuple) or any(
                not isinstance(p, str)
                or isinstance(p, bool)
                or not p.strip()
                or (isinstance(p, float) and not math.isfinite(p))
                for p in paths
            ):
                errors.append(f"{label}: {kind} paths must be non-empty strings")
                continue
            for rel in paths:
                if not (root / rel).exists():
                    errors.append(f"{label}: {kind} missing: {rel}")
    return errors


def render_markdown(entries: tuple[InventoryEntry, ...]) -> str:
    """Render the inventory document; the test pins the file to this output."""
    lines = [
        "# Showcase Inventory: Computed but Unshown Modules",
        "",
        "Canonical source: `scripts/showcase_inventory.py` (#18162). "
        "Regenerate with `python -m scripts.showcase_inventory --write-doc`.",
        "",
        "No candidate below has validated output for the showcased swing in "
        "this checkout: the reviewed source exports live outside it and "
        "nothing here was run against them. Candidates without validated "
        'output are not scheduled for production. "Ready to video" means '
        "wired code with tests and inputs a fit can supply, nothing more.",
        "",
        "Showcase videos already published (see `README.md` and "
        "`scripts/build_readme_showcase_assets.py`): 01 impact and club, "
        "02 ball flight, 05 ground reaction, 06 torques and kinematic "
        "sequence, 07 tension/compression, 09 four shaft flexes.",
        "",
        "| Candidate | Module | Computes | Validated for Showcase | "
        "Scheduled | Overlap | Verdict | Reason |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for e in entries:
        callers = ", ".join(e.callers) if e.callers else "none found"
        validated = "yes" if e.validated_for_showcased_swing else "no"
        scheduled = "yes" if e.scheduled_for_production else "no"
        lines.append(
            f"| {e.name} | `{e.module}` | {e.computes} | {validated} | "
            f"{scheduled} | {e.overlap} | {e.verdict} | {e.reason} |"
        )
        lines.append(
            f"| | tests: {', '.join('`' + t + '`' for t in e.tests)} | "
            f"callers: {callers} | | | | | |"
        )
    lines += [
        "",
        "## Verified Defects and Corrections",
        "",
        "- The API engine-driven kinematic sequence needs "
        "`get_segment_angular_velocities`; no engine under `src/` defines "
        "it (the API guards with `hasattr`).",
        "- Two defects reported in earlier triage are fixed on current "
        "`main` and are not carried here as defects: "
        "`compute_passive_squaring_torque` takes `in_plane_radius_m`, and "
        "`compute_lyapunov_divergence` is defined and tested.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Validate the inventory and optionally re-render its document."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-doc", action="store_true")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    errors = validate_entries(ENTRIES, root)
    if args.write_doc and not errors:
        doc = root / "docs" / "portfolio" / "showcase_inventory.md"
        doc.write_text(render_markdown(ENTRIES))
    for error in errors:
        print(f"ERROR: {error}")
    print(f"showcase inventory: {len(ENTRIES)} entries, {len(errors)} errors")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
