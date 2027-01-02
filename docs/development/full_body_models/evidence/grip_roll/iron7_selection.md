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

Ground-support regeneration against the selected-grip parent is attempted
with the unchanged canonical nominal and static-seed/ZMP commands. The
nominal run reaches dynamics setup but fails the existing legal-tee
contract: its address ball needs a +104.4 mm tee, above the 101.6 mm ceiling.
No valid nominal receipt is produced. The historical nominal receipt is
not re-hashed or relabelled as a result for the new grip; its two provenance
checks remain blocking.

The static-seed/ZMP run completes and emits the actual receipt and final
scaled model in `ground_support/anthro_iron_seeds_zmp_grip13757/`. The current
calibrated provenance checks now validate that run against the current base.
Its acceptance block is **REJECTED**: address / IK / tracked dynamics RMS are
77.89 / 161.86 / 3000.58 mm, and whole-marker error exceeds the unchanged
95 mm limit. Closure is 228.88 mm against the unchanged 5 mm limit.
This is rejected tracking evidence, never a qualified replacement for the
old fitted-grip accuracy. Both older receipt directories and existing
handoff citations are preserved.
Follow-up #18555 remains the existing qualification work item.
The regeneration record beside this note contains the commands, runtime,
source and output-model digests, and outcomes without capture samples.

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
    try:
        cli.run_pipeline(cli.build_parser().parse_args(
            common + flags + ["--out", str(scratch / name)]))
    except ValueError as exc:
        print(f"{name}: {exc}")
```

The nominal failure is recorded, not suppressed as a successful run. Only the
calibrated JSON receipt and its final scaled model are retained in Git; no
raw trajectory, dynamics record, capture, playback or private path is added.
