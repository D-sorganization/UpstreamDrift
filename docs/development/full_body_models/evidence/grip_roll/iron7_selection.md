# 7-Iron Grip Selection

Issue #13758 closed before both clubs had the selected grip. For #13757
the lead hand uses `hand_to_euler(HandAngles(15, 40, 0))` in degrees.
The trail hand uses `trail_grip_euler(lead, 15)`, including its sagittal
mirror. Reading the mirrored triple as a left hand gives misleading angles.
These are owner inputs. The setter's standard "refitted per capture"
provenance suffix denotes receipt application here. No capture was fitted.

For each side compare extrinsic xyz rotations by the magnitude of the
rotation vector of the recorded transpose times the target. The 3° limit
is unchanged. The original driver errors were 0.00147° and 0.00003°.
The 7-iron errors fell from 43.235° and 76.976° to zero within rounding.

![Synthetic Grip Comparison](iron7_grip_comparison.png)

The four panels project the parent specs' MuJoCo shorts-preset grip,
shaft and hand mesh triangles along local +X onto YZ at the same scale,
centered on the grip. The synthetic address comparison fixes the wrist
frame. It does not solve a world-space address or verify contact.

## Wrist Limits and Prior Sensitivity

The synthetic receipt uses 101 equally spaced samples from 0 to 2π.
Forearm, cock and flexion coordinates in degrees are 45 sin(t),
20 sin(2t) and 35 sin(3t). Hold physical hand orientation fixed using
`refit_wrist_zero` and count samples outside any committed coordinate
range. Lead violations rose from 0 to 20, trail from 0 to 64.
Peak flexion-axis excess reached 9.1545° and 43.6534° respectively.
These results do not qualify a captured swing or forward dynamics.

For the two synthetic limit poses in `test_synthetic_prior_tradeoff`,
the unpenalized RMS range excess and geodesic distance to anatomical
neutral trade off as follows. The fitted set spans 0.895°.

| Prior Weight | RMS Excess (°) | Neutral Distance (°) | Set (°) |
| ---: | ---: | ---: | ---: |
| 0 | 0.0965 | 7.800 | −0.0005 |
| 0.001 | 0.0967 | 7.782 | −0.0006 |
| 0.1 | 0.9821 | 2.263 | 0.8945 |

Flat residuals give no basis to select a weight. The sweep rejects that
case. Production defaults and set tolerance remain undecided.

## Reproduction

From the repository root with the pinned Tools tree initialized, run

```sh
models=docs/development/full_body_models
python -m scripts.set_spec_grip_rotation apply "$models/evidence/grip_roll/iron7_owner_grip.json" "$models/full_body_spec_anthro_iron7.json"
python scripts/generate_golfer_reference_specs.py
python -m pytest -qs tests/unit/motion_matching/test_grip_neutral_regression.py tests/unit/motion_matching/test_grip_fit_dbc_13757.py
```

## Clubface Replay

A joint vector is relative to the wrist frames of its fitted model. Changing
the lead grip changes the club orientation at fixed wrist coordinates. The
OSV-8 and OSV-10 checks therefore use the scaled model stored beside each
swing, verified against its recorded SHA-256. The 2° address and 5° tracking
limits still apply. This replay does not qualify a new grip against a capture.

Run the synthetic face checks with
`python -m pytest tests/unit/model_appearance/test_clubface_square_at_address.py -k "current_grip or face_fk_uses"`.
With all coordinates zero except lead wrist X and Y inputs of 0.12 and
−0.18 rad, the rendered normal must agree with the current model's world
clubface vector within 1°. This checks mesh alignment, not swing tracking.

## Current Main Regeneration and Historical Replay

PR #18515 was regenerated with `main` at
`3c756c8cbd11c1fad1d371ecde8804b46bdc7cf9` merged into its existing branch.
The initial local run reproduced all seven merge-group failures: four iron
receipt provenance assertions, the iron7 de Leva round-trip, the synthetic
M1 source-model digest, and the historical B impact-speed pin.

Per Barb's ruling, the historical B coordinates keep the fitted frames in
`tests/fixtures/club_face/spec_iron7.json`, verified against their existing
provenance digest. The speed test and the diagnostic now replay that same
model. The 40.20 m/s pin, its 0.01 m/s tolerance, and every acceptance limit
are unchanged. The owner-selected mirrored grip remains the default for new
7-iron work. Follow-up #18555 owns subsequent qualification.

The de Leva reconstruction restores the CM-origin provenance note last,
matching the builder's append order; its reconstructed solids and every
non-provenance field match the prior selected-grip document exactly. The
reference overlays, OpenSim XML/receipt, club mesh assets and inventory pins
were regenerated from this document. The synthetic M1 export was rebuilt
from the current driver reference with the synthetic input in
`test_reduction._synthetic`; only its source-model SHA-256 changed.

## Seated Wrist Frames for New Pipeline Runs

The parent records the owner Euler rotations but retains legacy wrist
origins. Rendering a skinned pair without grip_config uses an independent
default pose. After foot seeding and before hip calibration, seated_iron_spec
checks both stored triples against the selected mirrored iron grip above.
Other capture fits and configured grips keep their frames. Both hands take
the selected anatomical angles. The trail Euler mirror belongs only to the
stored transformation.

In club coordinates (metres), set the lead follower origin to the seated
lead wrist. For trail follower F, desired club-frame wrist W and club weld
B, set the hand weld A = F W⁻¹ B. Use the seated hand's distal, radial
and dorsal axes H and corresponding forearm axes U to set the follower
rotation to H Uᵀ R_base in each carrier. This reuses the skinned wrist
and anatomical zero calculations (#15253, #18390). Solve the pose again.
Masses, inertias, weld point B and all limits stay fixed.

For each command below set UD_IRON_GRIP_RUN to the resulting directory
and run `python -m pytest tests/unit/motion_matching/pipeline/test_iron_grip_frame.py`.
Require both origins within 1e-12 m of their seated targets, a stable
anatomical zero, valid provenance and all six native coordinates within
the existing radian bounds at calibration and loaded replay frame zero.
Both runs passed these checks and failed physical acceptance. The nominal
run no longer needs tee recovery. Surface continuity, measured anatomical
motion and open-loop dynamics remain unqualified. The new outputs are
local. The following results and regeneration record document the
pre-correction experiment at 11ada040.

## Bounded Swing Solve and Feedback Tracking

For a newly seated selected iron, solve the damped normal equations
H Δq = −Jᵀr with H = JᵀJ + λ diag(diag(JᵀJ) + 1e−9).
Clipping the unconstrained step discarded part of the coupled weld
correction. Pin each violating increment at the corresponding distance
to its stop. For remaining indices F and pinned indices A, solve
H_FF Δq_F = −(Jᵀr)_F − H_FA Δq_A until feasible. Reset the active set
each iteration and retain the existing cost-decrease check. This local
step need not find the global constrained minimum.

Redistribution alone still missed the closure gate. In full trajectory,
consistency and ZMP solves, quadruple the squared-error weight on weld
translation in metres from 100 to 400. Keep the rotation weight at 100
for radians. Address calibration and strided scale search stay unchanged.
The nominal fit still missed tracking at 30 rad/s. On identical welded
references, compare KKT feedback frequencies using whole-swing marker RMS,
peak torque and support loads. Use 20 rad/s for both selected iron runs
with critical damping and unchanged balance gains. Higher gains worsened
nominal whole-swing RMS. This is in-sample tuning of feedback-assisted
dynamics. It cannot qualify open-loop motion, joint loads or contact.

Use the two commands below and the local receipt test above. Require
maximum IK and reference closure at most 5 mm and replay marker RMS at
most 95 mm. Inspect every ZMP pass and all independent acceptance gates.
The earlier receipts remain historical. The local runs retain their
capture, candidate and scaled model hashes.

## Historical Address Recovery and Static-Seed Comparison

The initial nominal run failed because the smoothed tracking reference put
the bottom of the address ball 104.4 mm above the calibrated ground after
foot preload. Address IK itself constrains the sole. The swing solve and
smoothing can move the club away from that fitted pose.

For a 7-iron with ball impact enabled, evaluate the rendered face centre in
world coordinates after the replay foot preload. If its Z coordinate minus
ball radius and ground height exceeds 101.6 mm, return to the calibrated
address. If preload buries that endpoint, solve for zero tee height along
the segment from calibration to the filtered pose with Brent's method.
For elapsed time t in seconds, set u = min(1, 12t) and add the initial
coordinate difference times 1 − 10u³ + 15u⁴ − 6u⁵ to the reference. This
taper ends after one period of the existing 12 Hz tracking filter with
zero first and second derivatives. ZMP evaluation and weld projection
follow. Replay checks the actual loaded pose against the unchanged legal
interval. The ground plane, joint limits and historical B pin are unchanged.

The completed nominal run restores the ball to ground level. Address,
trajectory IK and tracked RMS are 114.66, 61.88 and 96.49 mm. Tracking
exceeds 95 mm and closure reaches 9.59 mm against 5 mm. The nominal
verdict remains **REJECTED**. At initialization, the weld-projected
trail wrist exceeds the calibration bounds on both axes. The IK bounds
do not constrain the subsequent weld projection.

Run the nominal command with `--address-only` to inspect `wrist_check`.
It compares both wrists and forearms in radians with the existing IK
bounds and reports degrees. These model coordinates are distinct from
anatomical angles derived from segment orientations.

The same static-seed/ZMP command on main at `1ce7784e6ab7` and on the
selected grip uses matching capture and candidate hashes. The selected
grip worsens all four errors. Both runs lack the normal-force evidence
required by the acceptance contract.

| Static-Seed/ZMP Metric | Main, Old Grip | Selected Grip |
| --- | ---: | ---: |
| Address Marker RMS (mm) | 30.43 | 77.89 |
| IK Marker RMS (mm) | 31.09 | 161.86 |
| Tracked Marker RMS (mm), Limit 95 | 75.55 | 3000.58 |
| Maximum Closure (mm), Limit 5 | 1.81 | 228.88 |
| Weight Fraction Range (BW) | 0.35–2.56 | 0.00–189.87 |
| Verdict | REJECTED | REJECTED |

The new nominal and static receipts live separately under
`ground_support/anthro_iron_grip13757/` and
`ground_support/anthro_iron_seeds_zmp_grip13757/`. Historical receipt
directories and their citations remain intact. Physical qualification
and historical B requalification remain open under #18555.

Regeneration uses Python 3.12.10, NumPy 2.4.4, SciPy 1.17.1 and MuJoCo 3.8.0
on Windows, with one BLAS/OpenMP thread. The prior Linux solver stack was
not reproduced, so numerical changes include runtime sensitivity. The
physics/calibration/IK/dynamics stages run normally; only the diagnostic GIF
renderer raises `ImportError` to skip rendering on the headless host.
No private capture registry or owner recording is used or published.
These are software provenance and replay checks, not native OpenSim,
physical-dynamics or capture-qualification acceptance.

### Reproduce the Regeneration Attempts

[The Regeneration Record](iron7_regeneration_18515.json) pins the source,
runtime, final models and unchanged limits. Set `FLEET_TASK_SCRATCH` to the
owner-required task directory, then run this with the pinned Tools source on
`PYTHONPATH` and the runtime above. Keep all run outputs in that directory.

```python
import os
from pathlib import Path
from src.shared.python.motion_matching.pipeline import cli

scratch = Path(os.environ["FLEET_TASK_SCRATCH"])

def skip_diagnostic_gifs(*args, **kwargs):
    raise ImportError("diagnostic rendering disabled for headless regeneration")

cli.render_playback = skip_diagnostic_gifs
common = ["--spec", "docs/development/full_body_models/full_body_spec_anthro_iron7.json",
          "--skip-hip-calibration", "--capture", "iron"]
for name, flags in [
    ("anthro_iron", []),
    ("anthro_iron_seeds_zmp", ["--static-seeds", "--zmp-filter", "--fix-club-markers"]),
]:
    cli.run_pipeline(cli.build_parser().parse_args(
        common + flags + ["--out", str(scratch / name)]))
```

Only the JSON receipts and final scaled models are retained in Git.
The regeneration record preserves the initial failure and raw generator
digests before normalizing line endings to LF for Git.
