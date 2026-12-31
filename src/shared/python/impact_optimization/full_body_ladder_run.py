"""Real-run entry point for the full-body speed ladder (SHOW-C3c 3b-2, #14559).

Loads the driver_v2 reference bundle and runs it on the spec the bundle embeds
(the plant its efforts were recorded on), builds a search window (projection
off, 4 substeps) and a full-fidelity window (``DEFAULT_POLICY``), runs the
guarded ladder over a documented joint subset, re-plays every rung at full
fidelity and writes the verdict.  On the embedded spec the two policies agree
on the baseline face to 2e-6 deg; on another spec they need not (48.7 mph
apart on ``SHOWPIECE_V2``, #14559), so ``--spec`` is a diagnostic and the
receipt states whether it is the bundle's own.  The ladder is not executed by
the tests and not by CI.  Nothing here claims 125 mph; an unreached rung is
reported as not reached.

Two guards refuse a fit before any search.  ``require_physical_baseline``
refuses recorded efforts that do not give a physical impact.
``PhysiologicalEnvelope.require_inside`` refuses recorded efforts that leave the
torque envelope, naming each joint: the search clips to the envelope, so such a
fit would be replaced by its clipped copy.

Run ``python -m src.shared.python.impact_optimization.full_body_ladder_run
--out <dir outside the repo>``.  Add ``--acceptance`` to score SHOW-C3 itself
(#14559: face/path/AoA held at the matched speed) on the matched model instead of
running the ladder; that writes ``acceptance.json`` and exits non-zero on a miss.

Design by Contract:
    Preconditions: every controlled joint is a plant coordinate; outputs go
    outside the repo (arrays never get committed).
    Postconditions: ``summary.json`` and ``report.md`` exist in ``--out`` (the
    ladder), or ``acceptance.json`` does (``--acceptance``).
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NamedTuple

from src.shared.python.contracts import require
from src.shared.python.impact_optimization.impact_sample import (
    TRANSIENT_NOTE,
    impact_sample,
    recorded_impact_frame,
)
from src.shared.python.impact_optimization.speed_continuation import LadderSpec

logger = logging.getLogger(__name__)

__all__ = [
    "ACCEPTANCE_TRUST_RADIUS",
    "CONTROLLED_JOINTS",
    "acceptance_spec",
    "ladder_spec",
    "main",
    "require_outside_repo",
    "run_spec",
    "select_controlled",
]

_REPO = Path(__file__).resolve().parents[4]
BUNDLE = (
    _REPO
    / "docs/development/full_body_models/evidence/trunk_visuals/driver_v2_bundle.npz"
)
#: Lumbar and thoracic axial rotation, neck axial, and the lead (left) arm chain.
#: The pelvis (HipInput*) is a root coordinate: fixed, never controlled.
CONTROLLED_JOINTS = frozenset(
    {
        "lumbar_axial_rotation",
        "thoracic_axial_rotation",
        "NeckInputZ",
        "LScapInputX",
        "LScapInputY",
        "LSInputX",
        "LSInputY",
        "LSInputZ",
        "LEInput",
        "LFInput",
        "LWInputX",
        "LWInputY",
    }
)
#: Window start and the (exclusive) end of the impact search range: the bundle's
#: reference clubhead speed peaks at step 1330.  The impact sample inside it
#: comes from :func:`impact_sample` (D44), not from a fixed step.
WINDOW_START, SEARCH_END = 1225, 1331


def select_controlled(order: Sequence[str]) -> tuple[str, ...]:
    """The controlled joints in plant order; every one must exist."""
    missing = sorted(CONTROLLED_JOINTS.difference(order))
    require(not missing, f"controlled joints missing from the plant: {missing}")
    return tuple(j for j in order if j in CONTROLLED_JOINTS)


def ladder_spec() -> LadderSpec:
    """Rungs from 105 mph up to the firm 125 mph target (never relabelled)."""
    return LadderSpec(105.0, 125.0, 5.0)


#: Weighted-RMS trajectory deviation allowed around the matched fit (radians);
#: the same radius the guarded ladder searches with, so both stay comparable.
ACCEPTANCE_TRUST_RADIUS = 0.5


def acceptance_spec(envelope: Any) -> Any:
    """SHOW-C3 acceptance settings (#14559) on the matched model at its own speed.

    A plain :class:`ImpactTarget` is the default straight shot with the speed
    left free, which the facade reads as "hold the matched value".
    """
    from src.shared.python.impact_optimization.impact_target import ImpactTarget
    from src.shared.python.impact_optimization.trust_region_acceptance import (
        MatchedSwingAcceptanceSpec,
    )

    return MatchedSwingAcceptanceSpec(
        target=ImpactTarget(),
        envelope=envelope,
        trust_radius=ACCEPTANCE_TRUST_RADIUS,
    )


def _window(
    plant: Any, bundle: Any, impact_fn: Any, steps: int, policy: Any
) -> Any:  # pragma: no cover - needs the committed bundle and MuJoCo
    """Replay window over the recorded reference state at ``WINDOW_START``."""
    import numpy as np

    from src.shared.python.impact_optimization.full_body_rollout import RolloutWindow

    a = WINDOW_START
    return RolloutWindow(
        plant,
        np.asarray(bundle.reference_q[a], dtype=float),
        np.asarray(bundle.reference_v[a], dtype=float),
        np.asarray(bundle.efforts[a : a + steps], dtype=float),
        bundle.dt_s,
        impact_fn,
        policy,
    )


def require_outside_repo(path: Path) -> None:
    """Batch outputs (arrays, renders) never go inside the repository tree."""
    target = Path(path).resolve()
    require(
        not target.is_relative_to(_REPO),
        "outputs must live outside the repo",
        str(target),
    )


def _report_text(
    run: Any,
    envelope: Any,
    order: tuple[str, ...],
    subject: Any,
    notes: dict[str, str],
    summary: dict[str, Any],
) -> str:
    """Rung table plus every torque binding with its class (D29, D32, D34)."""
    from src.shared.python.impact_optimization.continuation_report import (
        render_continuation_report,
    )
    from src.shared.python.impact_optimization.full_body_rollout import (
        envelope_subset,
    )
    from src.shared.python.impact_optimization.speed_continuation import (
        binding_report,
        source_band_from_capacity,
    )
    from src.shared.python.loop_nullspace.capacity import capacity_for
    from src.shared.python.impact_optimization.ladder_verification import (
        render_replay_report,
    )

    sub = envelope_subset(envelope, run.controlled)
    table = render_continuation_report(
        run.result,
        run.kinematic_by_rung,
        notes,
        run.held,
        search_diagnostics=True,
        assumed_limits=sub.assumed_limits(),
        unchecked_rom=sub.unbounded_rom_slots,
    )
    band = source_band_from_capacity(capacity_for(order, subject), sub)
    lines = binding_report(run.result, sub, notes, band)
    bullets = "".join(f"- {ln}\n" for ln in lines)
    return (
        f"{render_replay_report(summary)}\n\n## Search Diagnostics\n\n"
        "The search used four substeps with projection off. "
        "The default-policy replay determines acceptance.\n\n"
        f"{table}\n### Search Torque Bindings\n\n{bullets}"
    )


def _impact_steps(
    model: Any,
    ids: Sequence[int],
    site: int,
    bundle: Any,
    event_frame: int | None = None,
) -> tuple[int, dict[str, Any]]:  # pragma: no cover - part of the held real run
    """Window length so the last sample is the D44 impact sample, with its receipt.

    The bundle records no ball position, so the rule uses ``event_frame``, the
    bundle's recorded impact event (D52); without one it refuses.
    """
    import mujoco
    import numpy as np

    data = mujoco.MjData(model)
    path = []
    for t in range(WINDOW_START, SEARCH_END):
        for k, j in enumerate(ids):
            data.qpos[model.jnt_qposadr[j]] = bundle.reference_q[t][k]
        mujoco.mj_kinematics(model, data)
        path.append(np.array(data.site_xpos[site], dtype=float))
    event_index = None if event_frame is None else event_frame - WINDOW_START
    idx = impact_sample(np.asarray(path), event_index=event_index)
    require(idx >= 1, "the impact sample must follow the window start", idx)
    receipt = {
        "bundle_sample": WINDOW_START + idx,
        "rule": "recorded impact event of the bundle (no ball position), D52",
        "search_range": [WINDOW_START, SEARCH_END],
        "transient": TRANSIENT_NOTE,
    }
    return idx, receipt


def _scene(
    spec_bytes: bytes, spec: Any
) -> tuple[Any, tuple[str, ...], list[int], int, Any]:
    """MuJoCo model, coordinate order, joint ids, clubhead site and the C2 impact reader."""  # pragma: no cover
    import mujoco

    from src.engines.physics_engines.mujoco.python.full_body_mjcf import (
        export_full_body_mjcf,
    )
    from src.shared.python.impact_optimization.full_body_ladder import (
        make_mujoco_impact_fn,
    )
    from src.shared.python.impact_parameters import TargetFrame
    from src.shared.python.impact_parameters.adapters import (
        club_face_spec_from_spec,
        clubhead_site_and_body,
    )

    xml, meta = export_full_body_mjcf(spec_bytes)
    model = mujoco.MjModel.from_xml_string(xml)
    order = tuple(meta["coordinate_order"])
    ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in order]
    site, body = clubhead_site_and_body(model, meta["frame_sites"]["Clubhead"])
    fn = make_mujoco_impact_fn(
        model, ids, body, TargetFrame(), club_face_spec_from_spec(spec)
    )
    return model, order, ids, site, fn


def run_spec(spec_path: Path | None, bundle: Any) -> tuple[bytes, dict[str, Any]]:
    """Spec bytes to run ``bundle`` on, and a receipt of whether they are its own.

    Without ``spec_path`` the bundle's embedded spec is used: its efforts were
    recorded on that plant, and replaying them on another one is a different
    experiment.  An explicit path is honoured as a diagnostic and never hidden:
    the receipt records both hashes and ``spec_matches_bundle``.
    """
    import hashlib

    own = bytes(bundle.spec_bytes)
    require(len(own) > 0, "the bundle embeds no spec")
    chosen = own if spec_path is None else Path(spec_path).read_bytes()
    run_sha, own_sha = (hashlib.sha256(b).hexdigest() for b in (chosen, own))
    if run_sha != own_sha:
        logger.warning(
            "running the bundle on a spec it was not recorded on: %s vs %s",
            run_sha[:12],
            own_sha[:12],
        )
    receipt = {
        "spec_sha256": run_sha,
        "bundle_spec_sha256": own_sha,
        "spec_matches_bundle": run_sha == own_sha,
    }
    return chosen, receipt


class _SceneInputs(NamedTuple):
    """Matched-model scene values shared by the ladder and acceptance runs."""

    spec_bytes: bytes
    spec: dict[str, Any]
    bundle: Any
    order: tuple[str, ...]
    impact_fn: Any
    steps: Any
    sample_receipt: dict[str, Any]


def _scene_inputs(
    spec_path: Path | None, bundle_path: Path, impact_step: int | None
) -> _SceneInputs:
    """Load the spec/bundle and sample the impact steps for both entry points."""
    from src.shared.python.motion_matching.same_input.bundle import InputBundle

    bundle = InputBundle.load(bundle_path)
    spec_bytes, spec_receipt = run_spec(spec_path, bundle)
    spec = json.loads(spec_bytes)
    model, order, ids, site, impact_fn = _scene(spec_bytes, spec)
    event = impact_step or recorded_impact_frame(bundle_path.parent / "receipt.json")
    steps, sample_receipt = _impact_steps(model, ids, site, bundle, event)
    sample_receipt.update(spec_receipt)
    return _SceneInputs(
        spec_bytes, spec, bundle, order, impact_fn, steps, sample_receipt
    )


def _run(
    out: Path,
    baseline_only: bool = False,
    default_policy: bool = False,
    bundle_path: Path = BUNDLE,
    spec_path: Path | None = None,
    face_free: bool = False,
    impact_step: int | None = None,
) -> int:  # pragma: no cover - the real run is held (D24)
    """Run."""
    from src.shared.python.impact_optimization.full_body_ladder import (
        BaselineBand,
        run_full_body_ladder,
    )
    from src.shared.python.impact_optimization.ladder_verification import (
        summarise_ladder,
        verify_at_full_fidelity,
        write_summary,
    )
    from src.shared.python.impact_optimization.physiological_envelope import (
        DEFAULT_LIMITS_PATH,
        PhysiologicalEnvelope,
        load_limits,
    )
    from src.shared.python.impact_optimization.trajectory_optimiser import (
        OptimiserConfig,
    )
    from src.shared.python.loop_nullspace.capacity import CapacitySubject
    from src.shared.python.motion_matching.same_input.integrator import (
        DEFAULT_POLICY,
        StepPolicy,
    )
    from src.shared.python.motion_matching.same_input.plant import VectorPlant

    (
        spec_bytes,
        spec,
        bundle,
        order,
        impact_fn,
        steps,
        sample_receipt,
    ) = _scene_inputs(spec_path, bundle_path, impact_step)
    logger.info("impact sample: %s", sample_receipt["bundle_sample"])
    joints = select_controlled(order)
    subject = CapacitySubject(mass_kg=78.0, stature_m=1.71)
    envelope = PhysiologicalEnvelope.from_spec(
        spec, subject, load_limits(DEFAULT_LIMITS_PATH)
    )
    plant = VectorPlant("mujoco", spec_bytes)
    if baseline_only:
        policy = (
            DEFAULT_POLICY if default_policy else StepPolicy(substeps=4, project=False)
        )
        return _baseline(
            _window(plant, bundle, impact_fn, steps, policy), joints, face_free
        )
    run = run_full_body_ladder(
        _window(plant, bundle, impact_fn, steps, StepPolicy(substeps=4, project=False)),
        joints,
        envelope,
        band=baseline_band(face_free),
        trust_radius=ACCEPTANCE_TRUST_RADIUS,
        config=OptimiserConfig(),
        ladder=ladder_spec(),
    )
    checks = verify_at_full_fidelity(
        run, _window(plant, bundle, impact_fn, steps, DEFAULT_POLICY), envelope
    )
    notes = dict.fromkeys(
        (*envelope.assumed_torque_slots, *envelope.assumed_velocity_slots),
        "assumed limit slot (not a measured value)",
    )
    summary = {**summarise_ladder(run, checks, notes), "impact_sample": sample_receipt}
    out.mkdir(parents=True, exist_ok=True)
    write_summary(summary, out / "summary.json")
    report = _report_text(run, envelope, order, subject, notes, summary)
    (out / "report.md").write_text(report, encoding="utf-8")
    logger.info("%s", summary["claim_top_rung"])
    return 0


def baseline_band(face_free: bool = False) -> Any:
    """The physical-baseline band; ``face_free`` leaves the face unchecked (flag, OFF)."""
    from src.shared.python.impact_optimization.full_body_ladder import BaselineBand

    return BaselineBand(max_abs_face_deg=None) if face_free else BaselineBand()


def _baseline(
    search: Any, joints: tuple[str, ...], face_free: bool = False
) -> int:  # pragma: no cover
    """Roll out the recorded baseline once and report the physical-baseline guard.

    No ladder runs: this only shows whether the spec gives a physical impact.
    """
    from src.shared.python.impact_optimization.full_body_ladder import (
        require_physical_baseline,
    )
    from src.shared.python.impact_optimization.full_body_rollout import (
        make_full_body_rollout,
    )

    impact = make_full_body_rollout(search, joints)(
        search.baseline_torque(joints)
    ).impact
    logger.info(
        "baseline: %.1f mph, face %s, path %s, aoa %.2f",
        impact.speed_mph,
        impact.face_deg,
        impact.path_deg,
        impact.aoa_deg,
    )
    require_physical_baseline(impact, baseline_band(face_free))
    logger.info("baseline is physical")
    return 0


def _acceptance(
    out: Path,
    bundle_path: Path,
    spec_path: Path | None,
    face_free: bool,
    impact_step: int | None,
) -> int:  # pragma: no cover - needs MuJoCo and the uncommitted fit bundle (D24)
    """Score SHOW-C3 acceptance (#14559) on the matched model and write the verdict.

    Runs the trust-region search at the matched speed over ``CONTROLLED_JOINTS``;
    exits non-zero when a tolerance is missed, so the run is a gate, not a note.
    """
    from src.shared.python.impact_optimization.full_body_ladder import (
        held_joints,
        require_physical_baseline,
    )
    from src.shared.python.impact_optimization.full_body_rollout import (
        envelope_subset,
        make_full_body_rollout,
    )
    from src.shared.python.impact_optimization.ladder_verification import write_summary
    from src.shared.python.impact_optimization.physiological_envelope import (
        DEFAULT_LIMITS_PATH,
        PhysiologicalEnvelope,
        load_limits,
    )
    from src.shared.python.impact_optimization.trust_region_acceptance import (
        optimize_impact_targets_on_matched_swing,
    )
    from src.shared.python.loop_nullspace.capacity import CapacitySubject
    from src.shared.python.motion_matching.same_input.integrator import StepPolicy
    from src.shared.python.motion_matching.same_input.plant import VectorPlant

    (
        spec_bytes,
        spec,
        bundle,
        order,
        impact_fn,
        steps,
        sample_receipt,
    ) = _scene_inputs(spec_path, bundle_path, impact_step)
    joints = select_controlled(order)
    envelope = envelope_subset(
        PhysiologicalEnvelope.from_spec(
            spec,
            CapacitySubject(mass_kg=78.0, stature_m=1.71),
            load_limits(DEFAULT_LIMITS_PATH),
        ),  # fmt: skip
        joints,
    )
    search = _window(
        VectorPlant("mujoco", spec_bytes), bundle, impact_fn, steps,
        StepPolicy(substeps=4, project=False),
    )  # fmt: skip
    base_tau = search.baseline_torque(joints)
    rollout = make_full_body_rollout(search, joints)
    require_physical_baseline(rollout(base_tau).impact, baseline_band(face_free))
    report = optimize_impact_targets_on_matched_swing(
        rollout, base_tau, search.times_s, acceptance_spec(envelope)
    )
    out.mkdir(parents=True, exist_ok=True)
    write_summary(
        {
            **report.to_summary(),
            "controlled": list(joints),
            "held": list(held_joints(search, joints)),
            "trust_radius_units": "weighted-RMS joint radians",
            "impact_sample": sample_receipt,
        },
        out / "acceptance.json",
    )
    logger.info("acceptance verdict: %s", report.to_summary())
    return 0 if report.tolerances_met else 1


def main(argv: Sequence[str] | None = None) -> int:
    """CLI: ``--out`` is a directory outside the repository."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--baseline-only",
        action="store_true",
        help="build the envelope and check the baseline only; no ladder",
    )
    parser.add_argument(
        "--default-policy",
        action="store_true",
        help="with --baseline-only: roll out with DEFAULT_POLICY, not the search policy",
    )
    parser.add_argument(
        "--bundle",
        type=Path,
        default=BUNDLE,
        help="same-input bundle (.npz); a re-anchored one stays local, never committed",
    )
    parser.add_argument(
        "--spec",
        type=Path,
        default=None,
        help="spec to run on (default: the spec the bundle embeds); another one is "
        "a diagnostic, e.g. the capture grip, and the receipt says so",
    )
    parser.add_argument(
        "--face-free",
        action="store_true",
        help="leave the baseline face unchecked (it is an optimiser output); default OFF",
    )
    parser.add_argument(
        "--impact-step",
        type=int,
        default=None,
        help="bundle step of the recorded impact event when no receipt.json sits "
        "beside the bundle (the v1 face-centre event; never a guess)",
    )
    parser.add_argument(
        "--acceptance",
        action="store_true",
        help="run the SHOW-C3 trust-region acceptance (#14559) on the matched model "
        "at its own speed and write acceptance.json; exits non-zero on a miss",
    )
    args = parser.parse_args(argv)
    require_outside_repo(args.out)
    if args.acceptance:
        return _acceptance(
            args.out, args.bundle, args.spec, args.face_free, args.impact_step
        )
    return _run(
        args.out,
        args.baseline_only,
        args.default_policy,
        args.bundle,
        args.spec,
        args.face_free,
        args.impact_step,
    )


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
