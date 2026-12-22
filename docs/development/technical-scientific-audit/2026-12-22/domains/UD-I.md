# UD-I: Motion Capture, Signal Processing, Force Plates, Pose Estimation and Capture Rig

Findings in this domain: 21 (4 High, 17 Medium).

## Auditor Summary

_Written before independent verification. Where a count or severity here differs from the findings table, the table governs._

The slice turns recorded motion (C3D, TRC, BVH, OpenSim tables, 2-D/3-D pose-estimator output, multi-camera
video) into marker/joint trajectories, filters and resamples them, derives joint angles and swing analytics,
and feeds scaling, inverse kinematics and inverse dynamics. It also holds the vertical force-plate package,
the engine-neutral pose interchange layer, the camera reconstruction kernels and several QC gates.

Quality is very uneven. The newer packages (`force_plates`, `motion_capture/reconstruct` geometry and gates,
`qc`, `tools/qc_gates`, `pose_interchange` conversions) are carefully written, fail closed, and held up under
reading and spot checks. The older `motion_pipeline` ingestion and preprocessing layer, the `pose_estimation`
angle code and the `data_io` importers contain defects that produce wrong numbers silently on ordinary input:

- a marker that drops out for a few frames is never gap-filled, corrupts its measured neighbours by tens of
  centimetres when filtered, and re-appears at the lab origin flagged as measured when resampled;
- a standard BVH file is read with the root translation as a rotation and every joint's angles shifted by one
  joint; a TRC row with blank fields shifts coordinates to the wrong marker;
- "joint angles" returned by the MediaPipe/OpenPose estimators are computed in normalised or pixel-plus-score
  coordinates and are wrong by tens of degrees;
- the Python and Rust preprocessing kernels are different algorithms for Kalman smoothing and gap filling,
  and a parity test hides this;
- the anthropometric "scaling" stage is a no-op that reports success by default.

21 findings: 1 Critical, 9 High, 11 Medium. 18 are reproduced by scripts kept in the work directory (three
of them against the compiled Rust crates), 3 are confirmed by reading.

## Coverage Ledger

**Read in full**

- `src/shared/python/motion_pipeline/preprocessing/`: `filter.py`, `_filter_pure_python.py`, `_frame_arrays.py`,
  `pipeline.py`, `gap_fill.py`, `_gap_fill_pure_python.py`, `resample.py`, `_resample_pure_python.py`, `apply.py`,
  `__init__.py`
- `src/shared/python/motion_pipeline/sources/`: `c3d_adapter.py`, `trc_adapter.py`, `bvh_adapter.py`,
  `_unit_contracts.py`; `scaling/anthropometric.py`; `orchestrator.py` (lines 60–580)
- `rust_core/upstream-mocap-io/src/`: `c3d.rs`, `trc.rs`, `lib.rs`, `bindings.rs`; `tests/golden_smoke.rs`
- `rust_core/upstream-mocap-preproc/src/`: `filter.rs`, `gap_fill.rs`; `tests/parity_filter.rs`,
  `tests/generate_parity_filter.py`
- `src/shared/python/force_plates/`: `__init__.py`, `conversion.py`, `model_frame.py`, `alignment.py`,
  `events.py`, `contracts.py`, `placement.py`, `interpolation.py`, `readings.py`
- `src/motion_capture/reconstruct/`: `geometry.py`, `lens.py`, `cameras.py` (1–220), `gated_triangulation.py`,
  `multiview_triangulation.py`, `triangulation_confidence_gate.py`, `temporal.py`, `analytics.py`,
  `intrinsics.py`; `src/motion_capture/rig/sync.py`; `src/motion_capture/reference/registration.py`
- `src/shared/python/pose_interchange/`: `se3.py`, `wrench_transform.py`, `adapters/pinocchio.py`,
  `adapters/_base.py` (60–160), `adapters/mujoco.py` (55–160, 240–335), `dynamic_maps.py` (1–140),
  `services/simscape.py`, `services/_mock.py`
- `src/shared/python/pose_estimation/`: `joint_angle_utils.py`, `validation_metrics.py`,
  `mediapipe_estimator.py` (1–345), `openpose_estimator.py` (130–200)
- `src/shared/python/data_io/`: `c3d_loader.py`, `marker_mapping.py` (20–360), `swing_capture_import.py` (150–600)
- `src/shared/python/qc/`: `gate.py`, `keyframes.py`, `report.py`; `src/tools/qc_gates/grf_cop_contact_gate.py`
- Docs: `docs/motion_pipeline/README.md`, `formats.md`, `troubleshooting.md`; ADR-0041 coordinate section
- Tests (to judge detection power): `tests/unit/motion_pipeline/preprocessing/test_rust_parity.py` (1–230),
  `test_kalman_vectorize_parity.py` (1–80), `tests/integration/motion_pipeline/test_loader_golden_roundtrip.py`

**Swept (grep / partial read)**

- `motion_pipeline/matching/inverse_dyn_pinocchio.py` (finite-difference kernel and model provenance),
  `sources/sto_mot_adapter.py`, `rust_core/upstream-mocap-io/src/bvh.rs`, `rust .../resample.rs` (first 80 lines)
- `src/tools/qc_gates/physics_conservation_gate.py` (1–140), `driver_impact_and_tee_gate.py` (validators)
- `src/shared/python/motion_datasets/canonical.py` (frame and unit tables), `pose_interchange/adapters/drake.py`
  (grep of quaternion handling), `src/tools/capture_rig/**` (grep for calibration and reprojection code)
- ADR-0007 (directory listing only)

**Not examined**

- `src/shared/python/shadow_tracker/**` (16.5k LOC) and `src/tools/shadow_tracker/**`
- `src/tools/capture_rig/**` beyond the grep above (28.9k LOC, mostly Qt), `src/tools/video_analyzer/**`,
  `hmr2_sidecar/**`, `freemocap_sidecar/**`
- `src/motion_capture/`: `rig/` other than `sync.py` (incl. `wrist_imu`), `opencap_ingest/`, `freemocap_ingest/`,
  `reference/` other than `registration.py`, `reconstruct/` `bundle.py`, `fit.py`, `initialize.py`,
  `skeleton.py`, `clean.py`, `analytics2d.py`, `ball.py`, `club_*.py`, `model/**`, `pipeline.py`
- `force_plates/comparison.py`, `overlay.py`, `open_fp_format/**`
- `pose_interchange/`: `canonical.py`, `canonical_state.py`, `pose_io.py`, `cir_bridge.py`,
  `adapters/{drake,opensim,myosuite,simscape,pinocchio_reference}.py`, `services/{drake,mujoco,myosuite,opensim,pinocchio}.py`
- `motion_pipeline/`: `preprocessing/normalize.py`, `ik/**`, `matching/` other than the swept file,
  `sources/` JSON/CSV/DeepLabCut/Pose2Sim/OpenCap/HMR2 adapters, `scaling/{marker_maps,opensim_scale}.py`, `api.py`
- `pose_estimation/keypoint_offsets.py`, `observations.py`, GUI modules; `motion_datasets/**` other than the
  swept tables; `qc_gates/{pixel_flicker_gate,strict_wiring,production_harness,trajectory_v2_qualification_gate}.py`
- 2-D-to-3-D lifting scale ambiguity (HMR2 path) and rolling-shutter handling were not reached.

**Executed checks** (all scripts in `<audit-workdir>/UD-I/scripts/`;
run as `. scripts/env.sh && timeout 100 $PY scripts/<name>`; the Rust wheels are not importable in this
environment, so Python results are from the pure-Python fallbacks unless stated)

| Script                                            | What it checks                                                             | Result                                                                      |
| ------------------------------------------------- | -------------------------------------------------------------------------- | --------------------------------------------------------------------------- |
| `r01_filter_cutoff.py`                            | zero-lag Butterworth gain at nominal cutoff, clamp above Nyquist           | gain 0.5 at fc; −3 dB at 0.805 fc (UD-I-11)                                 |
| `r02_dropout_pipeline.py`                         | key-absent marker drop-outs through gap fill, filter, resample             | 0.403 m error on measured samples (UD-I-01)                                 |
| `r03_gapfill.py`                                  | linear/cubic fill values, resample occlusion and confidence                | wrong anchors; cubic == linear (UD-I-06, -12, -13)                          |
| `r04_trc_blank.py`                                | TRC row with blank fields, Python parser                                   | column shift (UD-I-03)                                                      |
| `r05_make_c3d.py` + `rs_probe/`                   | ezc3d-written C3D/TRC files read by the compiled `upstream-mocap-io` crate | float analog scale, unit tokens, TRC shift, events (UD-I-03, -05, -16, -17) |
| `r06_temporal_uncertainty.py`                     | smoother posterior std at T = 2000 vs 2001                                 | 5.5× drop (UD-I-14)                                                         |
| `r07_hand_speed_bias.py`                          | peak hand speed under joint noise                                          | +0.8 m/s bias at 5 mm, 240 fps (UD-I-15)                                    |
| `r08_pose_angles.py`                              | `compute_joint_angles` on normalised / (x, y, score) keypoints             | 90° → 58.7°; X-factor 60° → 0° (UD-I-04)                                    |
| `r09_mp_kalman_lag.py`                            | MediaPipe estimator Kalman lag                                             | 51 px at 30 fps; noted under UD-I-04                                        |
| `r10_marker_fit.py`, `r15_marker_fit_proposed.py` | rigid marker fit outlier rule; prototype of proposed rule                  | 5 of 6 good markers rejected (UD-I-08)                                      |
| `r11_swing_capture_import.py`                     | marker → "joint angle" importer                                            | occluded sample → 0 rad (UD-I-09)                                           |
| `r12_scaling.py`                                  | anthropometric scaling                                                     | default scale 1.000 for any stature (UD-I-10)                               |
| `r16_validation_metrics.py`                       | pose validation "jitter" grade                                             | smooth motion graded poor; empty input excellent (UD-I-18)                  |
| `r13_bvh.py`                                      | standard BVH through `BVHAdapter`                                          | translation read as rotation (UD-I-02)                                      |
| `r14_kalman_rust_vs_python.py` + `rs_probe2/`     | compiled Rust `kalman_1d` vs Python production path                        | 25.5 ms lag vs 0 (UD-I-07)                                                  |

## Verified Correct

- `preprocessing/filter.py` `_kalman_filter_python`: steady-state Riccati root `0.5(−q + sqrt(q² + 4qr))`, forward
  gain and Rauch–Tung–Striebel backward gain are algebraically correct for a scalar random walk; output is
  zero-phase (0.0 ms measured lag in `r14`).
- `rust .../filter.rs` Butterworth design and `filtfilt` padding mirror SciPy (per the crate's own parity
  fixtures; not re-run). The cutoff convention is the subject of UD-I-11; the arithmetic is not at fault.
- `rust .../gap_fill.rs` `linear_fill_1d` and `cubic_fill_1d` use each channel's own gap neighbours and a real
  natural cubic spline.
- `force_plates` (files listed above): unobserved shear and free moment are NaN, never zero; CoP is NaN below
  the load threshold and never interpolated across an unloaded sample; net CoP is the load-weighted mean and is
  checked to 1e-4 m; placement is a proper yaw-only rotation; readings refuse extrapolation; the
  interpolation-bias term is labelled an estimate and its validity limit (under-sampled impact) is stated.
- `reconstruct/geometry.py`: DLT rows `u·P3 − P1`, `v·P3 − P2`, `P = K[R_cw | −R_cw c]`; degenerate two-view
  geometry is refused; leave-one-out view rejection; first-order covariance `σ²(JᵀJ)⁺` with the correct pinhole
  Jacobian. `triangulation_confidence_gate.py` admission, 15° ray-angle and coverage tiers behave as documented.
- `reconstruct/lens.py`: distortion handled through OpenCV with an explicit round-trip check (1e-5 px) and a
  guard against double correction; skew handled consistently on both directions.
- `reconstruct/temporal.py`: second-difference prior scaling `1/(σ_a² dt⁴)`, white-noise estimate
  `MAD(Δ²z)·1.4826/√6`, and the exact posterior path (T ≤ 2000) agree with a simulation (reported 1.94 mm vs
  1.63 mm actual RMS in `r06`).
- `reference/registration.py` `canonical_z_up_to_adr0041_world` (x, z, −y) is a proper rotation and is the exact
  inverse of `motion_datasets/canonical.py` `Y_UP_RH`; `CAM_OPTICAL_RH` is also proper; `lbf` and inch factors exact.
- `pose_interchange/se3.py`: `Rx·Ry·Rz` composition and its decomposition (including the gimbal branch),
  Hamilton product, `quat_exp`/`quat_log`, scalar-first `quat_to_matrix`. `adapters/_base.py`
  `euler_xyz_deg_to_quat_wxyz` equals `qx⊗qy⊗qz`. `dynamic_maps._euler_rate_matrix` matches the derived body
  angular velocity for XYZ Euler rates. Pinocchio (xyzw) and MuJoCo (wxyz) base quaternion orders are handled
  explicitly.
- `data_io/marker_mapping.py` `_fit_rigid_transform`: Kabsch with correct reflection handling (flip last row
  of `Vt` when `det < 0`). The defect in UD-I-08 is the outlier loop around it.
- `qc/gate.py`, `qc/report.py`, `tools/qc_gates/grf_cop_contact_gate.py`: unreported or non-finite measurements
  fail, unset budgets report `UNCONFIGURED` and block certification, tolerances can only be tightened.
- `matching/inverse_dyn_pinocchio.py`: three-point non-uniform second derivative is the correct second-order
  formula; the sphere-inertia fallback model is labelled `synthetic_point_mass`, `production_ready: False`.
- `rig/sync.py`: offsets are recorded as evidence with a one-frame-interval uncertainty per camera and are not
  applied to frame timestamps, as ADR-0041 requires.

## Prior-Review Status

| Prior ID                                                                             | Title                                                                         | Status now                                                                                                         | Evidence                                                                                                                                                                                                                                                                                                  |
| ------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| #8865 (remediation ledger `docs/development/adversarial_review_remediation_9410.md`) | Four C3D readers; GUI upload bypasses the motion pipeline                     | Still residual: at least five independent C3D read paths remain                                                    | `src/shared/python/motion_pipeline/sources/c3d_adapter.py:246`; `src/shared/python/data_io/swing_capture_import.py:281`; `src/shared/python/validation_pkg/data_fitting.py:405`; `src/shared/python/motion_matching/tour_capture_contract.py:406`; `src/shared/python/sidekick/lab/bio/c3d_reader.py:791` |
| #8876 (same ledger)                                                                  | `SimscapeKinematicsService.get_link_transforms` returns `{}` live             | Still residual: returns an empty dict even with a live engine                                                      | `src/shared/python/pose_interchange/services/simscape.py:121-127`                                                                                                                                                                                                                                         |
| #8922 (same ledger)                                                                  | Mocap IK `mj_forward` per marker                                              | Recorded as landed; not re-verified (outside what was read)                                                        | —                                                                                                                                                                                                                                                                                                         |
| F-UD-017 (`docs/development/adversarial-review/2026-10-16/README.md`)                | Target resampling extrapolates by constant hold; non-monotonic C3D timestamps | Adjacent, different module; not re-examined. UD-I-17 covers a different C3D timing defect (time origin and events) | —                                                                                                                                                                                                                                                                                                         |
| F-UD-019 (same)                                                                      | GRF angular impulse about world origin; free moment never integrated          | Outside this slice; not re-examined                                                                                | —                                                                                                                                                                                                                                                                                                         |

No finding below repeats an item from either prior review.

## Findings

| ID                                                                                             | Severity | Category            | Confidence           | Size | Title                                                                                              |
| ---------------------------------------------------------------------------------------------- | -------- | ------------------- | -------------------- | ---- | -------------------------------------------------------------------------------------------------- |
| [`UD-I-01`](../issues/UD-I-01-treat-dropped-out-markers-as-missing-through-gap-fill-filter.md) | High     | implementation-bug  | Confirmed-Reproduced | L    | Treat Dropped-Out Markers as Missing Through Gap Fill, Filter and Resample                         |
| [`UD-I-02`](../issues/UD-I-02-parse-bvh-channels-and-offsets-instead-of-assuming-three-xyz.md) | High     | implementation-bug  | Confirmed-Reproduced | M    | Parse BVH Channels and Offsets Instead of Assuming Three XYZ Rotations per Joint                   |
| [`UD-I-03`](../issues/UD-I-03-preserve-blank-fields-when-splitting-trc-data-rows-python-an.md) | Medium   | implementation-bug  | Confirmed-Reproduced | S    | Preserve Blank Fields When Splitting TRC Data Rows (Python and Rust)                               |
| [`UD-I-04`](../issues/UD-I-04-compute-pose-estimator-joint-angles-from-metric-coordinates.md)  | High     | scientific-accuracy | Confirmed-Reproduced | M    | Compute Pose-Estimator Joint Angles From Metric Coordinates and Stop Using Confidence as Depth     |
| [`UD-I-05`](../issues/UD-I-05-make-the-rust-readers-scale-every-unit-token-that-the-python.md) | Medium   | units               | Confirmed-Reproduced | S    | Make the Rust Readers Scale Every Unit Token That the Python Gate Trusts                           |
| [`UD-I-06`](../issues/UD-I-06-fill-each-marker-s-gap-from-its-own-neighbours-not-from-the.md)  | Medium   | numerical-method    | Confirmed-Reproduced | M    | Fill Each Marker's Gap From Its Own Neighbours, Not From the Union Window                          |
| [`UD-I-07`](../issues/UD-I-07-make-the-rust-kalman-kernel-a-zero-phase-smoother-like-the-p.md) | Medium   | numerical-method    | Confirmed-Reproduced | S    | Make the Rust Kalman Kernel a Zero-Phase Smoother Like the Python Path, and Test Parity Against It |
| [`UD-I-08`](../issues/UD-I-08-replace-the-residual-spread-outlier-rule-in-the-rigid-marker.md) | Medium   | numerical-method    | Confirmed-Reproduced | M    | Replace the Residual-Spread Outlier Rule in the Rigid Marker Fit and Let the Fit Fail              |
| [`UD-I-09`](../issues/UD-I-09-stop-reporting-three-point-marker-angles-as-named-joint-rota.md) | High     | scientific-accuracy | Confirmed-Reproduced | M    | Stop Reporting Three-Point Marker Angles as Named Joint Rotations in SwingCaptureImporter          |
| [`UD-I-10`](../issues/UD-I-10-make-the-anthropometric-scaling-stage-fail-instead-of-return.md) | Medium   | scientific-accuracy | Confirmed-Reproduced | M    | Make the Anthropometric Scaling Stage Fail Instead of Returning Scale 1.0                          |
| [`UD-I-11`](../issues/UD-I-11-correct-the-zero-lag-butterworth-cutoff-for-the-second-pass.md)  | Medium   | numerical-method    | Confirmed-Reproduced | S    | Correct the Zero-Lag Butterworth Cutoff for the Second Pass and Reject Cutoffs Above Nyquist       |
| [`UD-I-12`](../issues/UD-I-12-implement-cubic-gap-filling-in-the-python-path-or-stop-label.md) | Medium   | docs-vs-code        | Confirmed-Reproduced | S    | Implement Cubic Gap Filling in the Python Path or Stop Labelling Linear Output as Cubic            |
| [`UD-I-13`](../issues/UD-I-13-add-an-anti-alias-filter-to-down-sampling-and-stop-copying-f.md) | Medium   | numerical-method    | Confirmed-Reproduced | M    | Add an Anti-Alias Filter to Down-Sampling and Stop Copying Frame-0 Flags Into Every Output Frame   |
| [`UD-I-14`](../issues/UD-I-14-compute-the-smoother-s-posterior-variance-exactly-for-takes.md)  | Medium   | numerical-method    | Confirmed-Reproduced | S    | Compute the Smoother's Posterior Variance Exactly for Takes Longer Than 2000 Frames                |
| [`UD-I-15`](../issues/UD-I-15-remove-the-upward-bias-from-peak-hand-speed-and-tie-its-unce.md) | Medium   | scientific-accuracy | Confirmed-Reproduced | M    | Remove the Upward Bias From Peak Hand Speed and Tie Its Uncertainty to the Data                    |
| [`UD-I-16`](../issues/UD-I-16-apply-channel-scale-general-scale-and-offset-to-float-stored.md) | Medium   | units               | Confirmed-Reproduced | S    | Apply Channel Scale, General Scale and Offset to Float-Stored C3D Analog Data in the Rust Reader   |
| [`UD-I-17`](../issues/UD-I-17-carry-the-c3d-time-origin-events-and-force-platform-geometry.md) | Medium   | implementation-bug  | Confirmed-Reproduced | M    | Carry the C3D Time Origin, Events and Force-Platform Geometry Through Both Reader Paths            |
| [`UD-I-18`](../issues/UD-I-18-redefine-the-pose-jitter-metric-so-that-smooth-motion-passes.md) | Medium   | validation-gap      | Confirmed-Reproduced | S    | Redefine the Pose "Jitter" Metric so That Smooth Motion Passes and Empty Input Does Not            |
| [`UD-I-19`](../issues/UD-I-19-reject-unknown-gap-fill-and-filter-names-in-pipeline-configu.md) | Medium   | implementation-bug  | Confirmed-By-Reading | S    | Reject Unknown Gap-Fill and Filter Names in Pipeline Configuration                                 |
| [`UD-I-20`](../issues/UD-I-20-bring-the-motion-pipeline-user-documentation-in-line-with-th.md) | Medium   | docs-vs-code        | Confirmed-By-Reading | M    | Bring the Motion-Pipeline User Documentation in Line With the Code                                 |
| [`UD-I-21`](../issues/UD-I-21-report-real-dynamic-residuals-from-the-inverse-dynamics-back.md) | Medium   | validation-gap      | Confirmed-By-Reading | M    | Report Real Dynamic Residuals From the Inverse-Dynamics Backend Instead of a Self-Comparison       |

## Open Questions

1. **C3D event clock.** UD-I-17 item 1 assumes event times are on the trial clock where frame 1 is t = 0
   (the behaviour of the common C3D toolkits). This was not checked against a real cropped export; the audit
   fixture's events were not parsed at all by the Rust reader. A real cropped file with a known event should
   be added as a fixture before the time-origin change is merged.
2. **DEC-format C3D.** Whether any DEC (`0x55`) file reaches the Rust reader in practice, and whether it then
   errors (falling back to ezc3d) or returns garbage, was not tested.
3. **World-frame label.** `triangulation_confidence_gate.py` requires the string `"z_up_rh"`;
   `reconstruct/cameras.py` documents the ADR-0041 frame (x to target, y up, z right) and
   `reconstruct/analytics.py:40` hard-codes `UP = [0, 1, 0]`. The label is compared as a string only; no
   geometric check ties a rig to its declared frame. Is there a code path that feeds z-up gated landmarks
   into the y-up analytics without `registration.canonical_z_up_to_adr0041_world`? Not traced.
4. **STO/MOT angle units.** `sources/sto_mot_adapter.py` treats a missing `inDegrees` header as "no"
   (radians). OpenSim `.mot` files written by older tools omit the header and are in degrees. Intended?
5. **Mock kinematics services.** `pose_interchange/services/_mock.py` answers under the requested engine's
   name with transforms from shared Python forward kinematics. Can a production path receive a mock service
   when the engine import fails, and is the result labelled as mock to the caller? Not traced.
   (`SimscapeKinematicsService.get_link_transforms` still returns `{}`; see prior item #8876.)
6. **Intrinsic calibration acceptance.** `reconstruct/intrinsics.py` accepts a calibration on at least 8
   frames and training RMS ≤ 1.0 px. There is no check of image-area coverage or board-tilt diversity, and no
   held-out reprojection error. Is coverage enforced elsewhere (capture-rig UI)?
7. **Differentiation without smoothing.** The inverse-dynamics backend double-differentiates joint angles by
   finite differences; the orchestrator's default preprocessing list appeared to be empty. Is a filter step
   required by contract before inverse dynamics, or is unfiltered double differentiation reachable by default?
8. **Other Python/Rust divergences noted but not demonstrated:** short-signal behaviour of `filtfilt`
   (`filter.rs:267` falls back to an unpadded pass where SciPy raises), and the PCA gap-fill rank threshold.
9. **Not reached:** 2-D-to-3-D lifting scale ambiguity (HMR2 sidecar), rolling-shutter and exposure handling
   in the capture rig, `shadow_tracker`, wrist-IMU fusion, and the remaining `reconstruct/` modules listed in
   the Coverage Ledger.

---

`<audit-workdir>` was a temporary directory. Only the scripts and output that an issue cites were kept; they are in [evidence/UD-I](../evidence/UD-I/).
