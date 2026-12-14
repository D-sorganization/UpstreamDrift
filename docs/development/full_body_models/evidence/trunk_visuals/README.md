# HRG-D3 Trunk Visual Stills (#13174)

Address, top and impact MuJoCo stills of the full-body-v2 pelvis, abdomen and thorax visuals.

Regenerate (needs MuJoCo; use `MUJOCO_GL=osmesa` without EGL):

```bash
MUJOCO_GL=osmesa python3 docs/development/full_body_models/evidence/trunk_visuals/render_trunk_visuals_evidence.py
```

Artifacts:

- `full_body_v2_anthro_driver.json`: the v2 spec. Its trunk is derived from `full_body_v1_source_spec.json`, and it carries the run's hip, ankle, shank and ground calibration from `ground_support/anthro_driver_drake/full_body_spec_hipcal_scaled.json`, which is its `source_spec_sha256` (`f53c9916…`, #15670).
- `driver_v2_bundle.npz`: the same-input bundle (the v1 `anthro_driver_drake` export, trunk-migrated). It is the Model Explorer demo swing.
- `full_body_v1_source_spec.json`: the run's uncalibrated base (`ab724a31…`). That is `full_body_spec_anthro_driver.json` as of `99a4b0c5ac1`, before the neutral-grip work moved its grip frames. The v2 trunk landmarks are derived from it, because L5/S1 placement refuses a hip-calibrated spec without an HRG-C3 pelvis relocation (#14727).
- `render_out/`: six PNGs (face-on and down-the-line) plus `v2_trunk_stills_manifest_capture-A.json`. They were rendered on the earlier spec `4063705f` (see below).
- `receipt.json`: spec sha256, event frames, PNG hashes and the command echo of those stills.

## Calibrated Bundle (#15670)

Spec `4063705f` was the v2 trunk on the uncalibrated base, without the run's hip calibration. Replaying the run's coordinates on that body put the feet 6–10 cm off at the hips and 1.3 cm off at the shanks, with no ground calibration. With zero root efforts the pelvis slid off its contact: it sank to 0.72 m by 0.8 s and to −0.5 m by 1.4 s, so the demo golfer fell over. The regenerated bundle keeps the pelvis within 2.3 cm (height) and 5.9 cm (planar) of the run's target over the whole swing. Both peaks fall at impact or on the last follow-through sample, and the original pipeline run itself reaches 1.4 cm and 3.0 cm. `test_driver_v2_bundle_reproduces.py` pins that.

The stills and `receipt.json` still record `4063705f`. Its trunk visuals are identical to the current spec's; only the lower-body calibration differs. Re-render them with the command above when GL is available.

Stills are visual evidence only, not physics validation.

## Reproducing the Bundle (#14727)

The bundle's `reference_q` is the rollout of its run, not its tracking target. Feeding it back in as the target is a second-generation run that diverges by design. The true inputs are:

1. `python -m scripts.same_input_bundle export --run-dir docs/development/full_body_models/evidence/ground_support/anthro_driver_drake --out v1.npz --duration 1.65`.
2. `TrunkMigrator(run_spec, v2_spec).migrate_coordinates(v1_reference_q, order)`, with the run's `full_body_spec_hipcal_scaled.json`.
3. `generate_reference_bundle(v2_bytes, times, q_v2)`.

`tests/unit/motion_matching/same_input/test_driver_v2_bundle_reproduces.py` pins a 30 ms horizon of this to 1e-11 rad. Exclude the last sample of a truncated horizon from any comparison, because its reference rate changes.

## Face Baseline (#14727)

The capture observes the face — `ground_support/anthro_driver_drake/receipt.json` records `ik.face_observability` with 618 of 654 frames on the club-head triad — so `python -m scripts.same_input_bundle export` states it instead of leaving it to be measured by hand: `provenance["face_observability"]` carries the run's audit and `provenance["face_baseline"]` the angles the emitted reference reads, from `reference_face_degrees` and `face_baseline_disclosure` in `src/shared/python/motion_matching/same_input/reference.py`.

Measured on the committed `driver_v2_bundle.npz` at the receipt's impact time (1.3230 s): `address_deg` +5.51 (the A2 neutral address guarded in #14721), `impact_deg` +21.95, `square_time_s` 1.3427 (19.7 ms after the impact sample), `min_deg` / `max_deg` -138.33 / +128.34. The rollout enters the 5 deg square band (`SQUARE_FACE_BAND_DEG`) about 20 ms after the recorded impact, where the observed Drake `q_track` reads +11.68 deg; it no longer reads the -58 deg unobserved roll that opened this issue. Angles are the open-positive horizontal face angle of the rendered `Clubhead` normal (OSV-8, #11755). `tests/unit/motion_matching/same_input/test_reference_face_baseline_14727.py` pins the address reading and keeps the impact reading inside the observed band, so a regenerated bundle that loses the face fails there rather than in a render.

## Stills Face Record (#14727)

The stills are the acceptance evidence #14727 asked for, so `receipt.json` now states the face next to the PNG hashes rather than leaving it to be measured by hand. `face_record` in `render_trunk_visuals_evidence.py` measures `driver_v2_bundle.npz` through the same shared API and writes `face.per_event_deg` (the angle at each `event_frames` sample), the `face.baseline` disclosure, the bundle and spec hashes the angles came from, and `face_observability`. `tests/unit/scripts/test_trunk_visuals_face_record_14727.py` re-derives the committed numbers from the bundle, so an edited figure fails there.

The committed record reads `address` +5.51, `top` +96.12 and `impact` +18.20 deg. The impact figure differs from the +21.95 deg above because the two are sampled 2 ms apart and the face closes at about 2 deg/ms near delivery: it is the same motion at different samples, not drift. Quote a face angle with its sample time.

`face.stills_match_bundle` is `false` on the committed receipt: the PNGs render spec `4063705f`, while `driver_v2_bundle.npz` embeds `66ec06cb` from the #15670 recalibration, so those angles describe the bundle and not the pixels. Re-render with the command above when GL is available; a fresh render stamps the flag `true`.