# UD-H: Motion Matching Pipeline, Club-Only Matching, Loaders and Matching Tools

Findings in this domain: 17 (3 High, 10 Medium, 4 Low).

## Auditor Summary

_Written before independent verification. Where a count or severity here differs from the findings table, the table governs._

The slice turns motion-capture files (C3D, Excel workbook, `.mat`, JSON, CMU) into `ClubTarget` /
`BodyTarget` objects, runs the full-body matching pipeline (IK reference, smoothing, tracking replay,
receipts), hosts the club-only matching contract layer, and feeds six desktop tool packages. The pipeline kernel
that was read (`pipeline/reference.py`, `release_cutoff.py`, `fd_phase.py`, `receipt*.py`) is careful:
sample rates come from timestamps, impact is located from the calibrated face centre, unavailable
quantities are reported as `None` with a reason, and receipts hash the real inputs. The weak points are at
the edges. The loaders disagree with each other about time origin, index base and rotation layout: a body
target loaded "on the club's clock" is in fact shifted 33–67 ms (0.18–0.37 m wrist-marker error at impact) on
the repository's own two captures, and the `.mat` loader returns the transpose of the rotation that the
Excel loader and the Pinocchio adapter read from the same nine columns. Two tools show wrong results to
the user: the Motion Matching tool prints `PASSED` for all 28 committed receipts it can read (18 of them
say `REJECTED`, 10 carry no acceptance block), and the Starting Pose Matcher indexes a 0.3 s resampled window with
whole-capture event sample numbers, so its Address/Top/Impact frames are all within 50 ms of impact.
Several "fail-closed" gates fail open on missing data (job service, report-package manifest, club-only
acceptance). None of the launch-monitor quantities named in the brief (face angle, path, attack angle,
dynamic loft) are computed inside this slice, so their sign conventions could not be audited here.

## Coverage Ledger

- Read in full:
  - `src/shared/python/motion_matching/loaders/` — all 15 modules (≈3,400 LOC).
  - `src/shared/python/motion_matching/club_only/{observation,acceptance,profiles,ambiguity,path_impact_gate,phase_alignment}.py` (≈2,000 LOC).
  - `src/shared/python/motion_matching/pipeline/{__init__,constants,reference,fd_phase,release_cutoff,replay_post_impact,receipt,receipt_provenance}.py` (≈2,500 LOC).
  - `src/shared/python/motion_matching/historical_fit/{assessment,camera}.py` (≈330 LOC).
  - `src/shared/python/motion_matching/jobs/{service,recovery}.py` (≈490 LOC).
  - `src/tools/swing_report_package/{manifest_verify,bundle_phases}.py`; `src/tools/tour_matching_viewer/force_inspection.py`.
- Read in part (the computational sections):
  - `pipeline/lane.py` (constructor, impact split 674–709, release-cutoff selection, rate property 789–791, phase diagnostics and acceptance 1085–1176); `pipeline/dynamics.py` 1–370.
  - `club_only/{calibration_and_phase,club_frame_residual,fast_matching,impact_badge_gate}.py` (calibration fit, residual, cache/checkpoint keys, impulse audit).
  - `historical_fit/{solver,contracts,shaft_row_timing}.py` (residual, RMS, row-timing contract).
  - `jobs/{checkpoint,contracts}.py`; `diagnostics/clubhead_trace.py` 1–300; `visualization/simulation_viewer.py` 45–70; `dataset/sweep.py` 95–140.
  - `src/tools/starting_pose_matcher/{core,gui_source_panel,gui_render_mixin,gui_main_widget,session_schema}.py` (loader call sites, event mapping, residuals).
  - `src/tools/tour_matching_viewer/core.py` 318–836; `src/tools/motion_matching/pipeline.py` 86–118, 455–530 and `gui.py` 955–1003; `src/tools/swing_report_package/{regenerate_and_loadback,phases}.py`; `src/tools/matched_swing_browser/model.py` 1–60.
  - Outside the slice, only to follow a call: `motion_matching/{club_target,body_target,_series_interp,load_body_target,multi_source_target,tour_capture_contract}.py`, `model_appearance/club_face.py` 48–93, `estimation/residuals.py` 203–243, the Tools C3D reader, the legacy `mocap_data_loader.py`, the Pinocchio `club_target_adapter.py`, `ClubDataGUI_v2.m`.
- Swept (search/structural read): every file of `pipeline/`, `club_only/`, `historical_fit/`, `diagnostics/`, `jobs/`, `dataset/`, `visualization/` and the six tool packages for `except`, `fallback`, `synthetic`, `placeholder`, `mock`, `stub`, `RATE_HZ`, `allow_pickle`, `9.81`, and the launch-monitor names `attack_angle|face_to_path|dynamic_loft|face_angle|lie_angle`.
- Not examined (time): `pipeline/{address,address_feet,address_club,bundle_adjustment,bundle_stage,centroidal_filter,cli,finish_feasibility,gaze_*,swing_placement,turn_split,weld_projection,trajectory_optimiser,receipt_components,receipt_dynamics,receipt_schema,plant}.py` and `pipeline/plants/*` beyond the sweeps; `club_only/{canonical_v2_*,control_replay,body_candidates,matrix_qualification,seeds,ui_integration,reproduction,workbook_identity,retrieval,priors,pendulum_match,constrained_ik,nullspace_proposals}.py`; `historical_fit/{shaft_geometry,shaft_residuals,shaft_observations,shaft_fragment_diagnostics,spline_*,contact_schedule,capture}.py`; `diagnostics/{forward_kinematics,initial_state_diff,observability_receipts,reference_pose,body_target_video}.py`; `jobs/{portable,benchmarks,io_atomic,process_guard}.py`; `dataset/{synthetic,_validate}.py`; `src/tools/necromatcher/*`; `src/tools/swing_report_package/{runner,composite,catalog,gpu_multiplexer,registry_docs}.py`; Qt layout code everywhere. Real Excel workbook and `.mat` captures are not in the checkout (moved to a private repository), so those two loaders were exercised only on constructed inputs.
- Executed checks (all under `timeout 120`, private venv, no test suite run):
  - `t01_load.py` — both C3D fixtures through the club and body loaders (units m, 360/359 Hz, 654/657 frames).
  - `t02_desync.py` — body-versus-club clock offset and index base on the shared-clock path (UD-H-01).
  - `t03_gaps.py` — NaN runs, speed profile around impact and cluster rigidity on both fixtures (UD-H-10).
  - `t04_markerset.py` — the four GUI marker-set labels through `load_body_target` (UD-H-05).
  - `t05_tob.py` — top-of-backswing time on both fixtures against the hard-coded 0.83 s (UD-H-14, UD-H-13).
  - `t06_pathgate.py` — club path gate on an analytic circle, a velocity step and both fixtures at 240/360/1000 Hz (UD-H-09).
  - `t07_cachekey.py` — `target_content_hash` on two observations that differ by 0.25 m (UD-H-12).
  - `t08_jobs.py` — job service with a `None` return and with an `IndexError` (UD-H-06).
  - `t09_spm_events.py` — workbook event sample numbers against the resampled DataFrame, array-level version of `t15` (UD-H-03).
  - `t10_dircos.py` — one direction-cosine row through the `.mat` loader, the Excel loader, the Pinocchio adapter and the matcher's writer (UD-H-04).
  - `t11_manifest.py` — report-package manifests with no artifacts and with a missing output (UD-H-07).
  - `t12_verdict.py` — tool verdict against `receipt.acceptance.status` on every committed `receipt.json` under `docs/development/full_body_models/evidence/` (UD-H-02).
  - `t13_event.py` — `_resolve_alignment_index` with a re-zeroed loader clock (UD-H-08).
  - `t15_xlsx_e2e.py` — a workbook in the legacy sheet layout through `load_mocap_xlsx`, `read_event_header` and `load_club_target_excel`, clean and with one blank row (UD-H-03, UD-H-10).
  - `t14_filter.py` — magnitude response of `butter(4)` + `filtfilt` at the nominal 12 Hz (UD-H-16).

## Verified Correct

- **Y-up to Z-up map.** `loaders/_marker_clusters.y_up_to_z_up` (`:103`) maps `(x, y, z) → (x, −z, y)`, a proper rotation (determinant +1) about +x; checked by reading.
- **Cluster pose.** `loaders/_marker_clusters.pose_from_cluster` is a standard Kabsch fit with a reflection guard. On the fixtures the clubhead cluster is rigid: side lengths 0.0924 / 0.0959 / 0.0520 m (driver) with standard deviation ≤ 0.5 mm over the capture (`t03_gaps.py`).
- **Units and rates of the committed captures.** The reader reports metres and 360 Hz (driver, 654 frames) / 359 Hz (iron, 657 frames); `pipeline/lane.py:789-791` derives the rate from the timestamps (`rate_from_times`), so the 359 Hz capture is not processed at the 360 Hz constant. `RATE_HZ` in `pipeline/constants.py` is only the default of `render_playback` (`pipeline/reference.py:525`).
- **Peak-speed impact heuristic on these captures.** Clubhead-cluster speed is 50.4, 50.8, 46.1, 38.7 m/s over raw frames 474–477 (driver) and peaks at 39.5 m/s before dropping to 35.9 and 30.1 m/s (iron), so `detect_impact_index` returns the last pre-contact frame on both (`t03_gaps.py`).
- **Reference smoothing across impact.** `pipeline/reference.smooth_reference` filters the pre- and post-contact halves separately with a shared impact sample, validates `0 < cutoff < Nyquist`, and `release_cutoff.release_preserving_cutoff` chooses the pre-contact cutoff from the reference alone (never from the capture speed). The selection criterion (peak time within one sample, last pre-contact segment speed within 1 %) is implemented as documented.
- **Impact from the face centre, not a guessed frame.** `pipeline/lane.Lane.set_impact_split` (lines 674–709) records `unavailable: <reason>` and leaves `impact_index = None` when the club triad cannot be observed; `fd_phase.fd_phase_report` reports an unavailable comparison with a reason and `None` values rather than zeros.
- **Receipt hashes cover the real inputs.** `pipeline/receipt.py:172-182` hashes the final spec bytes (raw and canonical), the candidate bytes and the C3D file bytes; `receipt_provenance.validate_receipt_provenance_chain` recomputes base, final and de Leva table digests from the files.
- **Reprojection RMS.** the fit's `rms` (`historical_fit/solver.py:277-278`) is `sqrt(Σ r² / Σ w)` with residuals pre-multiplied by `sqrt(confidence)` (`estimation/residuals.py:216-217`), i.e. a correctly weighted RMS; per-marker distances divide the squared weighted residual by the confidence again (`solver.py:553-558`).
- **Cubic Hermite extrema.** `historical_fit/assessment._stationary_fractions` uses `a = 2q0 − 2q1 + h(v0 + v1)`, `b = −3q0 + 3q1 − h(2v0 + v1)` and derivative `3a s² + 2b s + h v0`; re-derived by hand from the Hermite basis and found correct.
- **1-based club impact index respected in the trace diagnostic.** `diagnostics/clubhead_trace._shift_for_alignment` uses `t[int(target.impact_idx) - 1]`, consistent with `club_target.py:132` (`1 <= impact_idx <= n`).
- **Impulse audit algebra.** `club_only/impact_badge_gate.audit_impact_impulse_interval`: with `J = m(v⁺ − v⁻)` the work term `J·(v⁻ + v⁺)/2` equals `ΔKE`; both are tested against `ENERGY_EPS_J`.
- **Report-package phases are detected, not assumed.** `swing_report_package/bundle_phases.py` takes impact from `native_viewer_export.overlay.detect_impact_time_s` and the top from `club_face.top_of_backswing_index`; anchor phases carry `residual = None`, not zero.
- **No hard-coded gravity.** A search for `9.81` and `9.80665` over the slice's eight library packages and six tool packages returns nothing.

## Prior-Review Status

| Prior ID                                                                                                       | Title                                                                                         | Status now                   | Evidence                                                                                                                                                                        |
| -------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- | ---------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| F-UD-017 (`docs/development/adversarial-review/2026-10-16/`)                                                   | `resample_target` holds the end values outside the raw time span and returns no validity mask | Still present                | `src/shared/python/motion_matching/loaders/_align.py:96-98` still calls `interp_xyz_series` / `slerp_series` and returns five values with no mask (`:104`); extended by UD-H-10 |
| F-UD-030 (same review)                                                                                         | Security item                                                                                 | Withheld (security)          | In the owner's private write-up                                                                                                                                                 |
| `docs/development/adversarial_review_remediation_9410.md`, `docs/assessments/adversarial_review_2026-04-22.md` | —                                                                                             | No entry concerns this slice | searched for `motion_matching`, `club_only`, `historical_fit`, `loaders`                                                                                                        |

## Findings

| ID                                                                                             | Severity | Category            | Confidence           | Size | Title                                                                                     |
| ---------------------------------------------------------------------------------------------- | -------- | ------------------- | -------------------- | ---- | ----------------------------------------------------------------------------------------- |
| [`UD-H-01`](../issues/UD-H-01-put-the-body-target-on-the-club-s-raw-clock-and-fix-the-impa.md) | High     | implementation-bug  | Confirmed-Reproduced | M    | Put the Body Target on the Club's Raw Clock and Fix the Impact Index Base                 |
| [`UD-H-02`](../issues/UD-H-02-read-the-receipt-s-acceptance-block-instead-of-defaulting-th.md) | High     | validation-gap      | Confirmed-Reproduced | S    | Read the Receipt's Acceptance Block Instead of Defaulting the Tool Verdict to PASSED      |
| [`UD-H-03`](../issues/UD-H-03-map-workbook-event-samples-onto-the-time-base-the-starting-p.md) | High     | implementation-bug  | Confirmed-Reproduced | M    | Map Workbook Event Samples Onto the Time Base the Starting Pose Matcher Actually Displays |
| [`UD-H-04`](../issues/UD-H-04-make-every-loader-read-the-direction-cosine-columns-the-same.md) | Medium   | scientific-accuracy | Confirmed-Reproduced | M    | Make Every Loader Read the Direction-Cosine Columns the Same Way                          |
| [`UD-H-05`](../issues/UD-H-05-translate-the-marker-set-label-to-marker-names-before-loadin.md) | Medium   | implementation-bug  | Confirmed-Reproduced | S    | Translate the Marker-Set Label to Marker Names Before Loading a Body Capture              |
| [`UD-H-06`](../issues/UD-H-06-make-the-matching-job-service-fail-closed-on-untyped-results.md) | Medium   | validation-gap      | Confirmed-Reproduced | S    | Make the Matching Job Service Fail Closed on Untyped Results and Unlisted Exceptions      |
| [`UD-H-07`](../issues/UD-H-07-require-the-report-package-manifest-to-account-for-its-jobs.md)  | Medium   | validation-gap      | Confirmed-Reproduced | S    | Require the Report-Package Manifest to Account for Its Jobs and Artifacts                 |
| [`UD-H-08`](../issues/UD-H-08-compare-c3d-event-times-with-file-time-not-the-loader-s-re-z.md) | Medium   | implementation-bug  | Confirmed-Reproduced | S    | Compare C3D Event Times With File Time, Not the Loader's Re-Zeroed Clock                  |
| [`UD-H-09`](../issues/UD-H-09-express-the-club-path-gate-s-continuity-limits-as-physical-r.md) | Medium   | numerical-method    | Confirmed-Reproduced | S    | Express the Club Path Gate's Continuity Limits as Physical Rates                          |
| [`UD-H-10`](../issues/UD-H-10-refuse-or-mask-missing-samples-instead-of-bridging-and-zero.md)  | Medium   | validation-gap      | Confirmed-Reproduced | M    | Refuse or Mask Missing Samples Instead of Bridging and Zero-Filling Them                  |
| [`UD-H-11`](../issues/UD-H-11-fail-the-club-only-acceptance-gates-when-their-inputs-are-mi.md) | Medium   | validation-gap      | Confirmed-By-Reading | S    | Fail the Club-Only Acceptance Gates When Their Inputs Are Missing or Infinite             |
| [`UD-H-12`](../issues/UD-H-12-hash-the-observation-data-in-target-content-hash.md)             | Medium   | implementation-bug  | Confirmed-Reproduced | S    | Hash the Observation Data in `target_content_hash`                                        |
| [`UD-H-13`](../issues/UD-H-13-stop-presenting-fixed-fraction-frames-as-top-and-impact-in-t.md) | Medium   | scientific-accuracy | Confirmed-By-Reading | M    | Stop Presenting Fixed-Fraction Frames as Top and Impact in the Tour Matching Viewer       |
| [`UD-H-14`](../issues/UD-H-14-evaluate-the-receipt-s-top-of-backswing-posture-at-the-detec.md) | Low      | scientific-accuracy | Confirmed-Reproduced | S    | Evaluate the Receipt's Top-of-Backswing Posture at the Detected Top                       |
| [`UD-H-15`](../issues/UD-H-15-use-the-canonical-motion-file-unit-handling-in-the-tour-view.md) | Low      | units               | Confirmed-By-Reading | S    | Use the Canonical Motion-File Unit Handling in the Tour Viewer's `.mot` Loader            |
| [`UD-H-16`](../issues/UD-H-16-state-the-real-filter-cutoff-and-correct-three-method-descri.md) | Low      | docs-vs-code        | Confirmed-Reproduced | S    | State the Real Filter Cutoff and Correct Three Method Descriptions                        |
| [`UD-H-17`](../issues/UD-H-17-honour-require-hipcal-document-when-no-hip-calibration-path.md)  | Low      | validation-gap      | Confirmed-By-Reading | S    | Honour `require_hipcal_document` When No Hip-Calibration Path Is Given                    |

## Open Questions

1. **Direction-cosine convention of the private `.mat` data (UD-H-04).** The column reading is supported
   by the Excel loader, the Pinocchio adapter and the MATLAB viewer, but no real `.mat` file is in the
   checkout. One real file and the check in UD-H-04 step 4 would settle it.
2. **Meaning of `ClubTarget.butt` and `.clubhead` from C3D.** In the cluster path both are cluster
   centroids (centroid-to-centroid distance 0.787 m on the driver and 0.580 m on the iron capture,
   `t03_gaps.py`), not the butt end and the face centre. The pipeline lane applies its own face-centre
   calibration; whether other consumers of `ClubTarget` (cost function, Starting Pose Matcher shaft
   length check, trace diagnostics) assume physical club points was not traced.
3. **X negation in the Starting Pose Matcher.** `gui_render_mixin._mocap_pos_for` negates the X
   coordinate of workbook positions (a mirror reflection, not a rotation) before comparing with the
   skeleton. Whether the workbook frame is left-handed or this mirrors a right-handed swing was not
   determinable without the workbook's frame definition.
4. **Synthetic calibrated observations.** `club_only/observation.build_calibrated_observation_fixture`
   returns synthetic data carrying `MEASURED` masks and real trial identifiers and is imported by
   `matrix_qualification`, `body_candidates`, `seeds` and `ui_integration`. It is labelled a
   software-contract fixture; whether any user-visible output presents results built on it as measured
   was not traced (those modules are in "Not examined").
5. **Launch-monitor conventions.** Face angle, club path, attack angle, dynamic loft and lie are not
   computed in this slice (only a string key `face_angle` in `matched_swing_browser/output_status.py:21`),
   so their sign conventions must be audited where they are computed (Tools impact/flight runtime).
6. **Impact definition.** The loaders define impact as the clubhead-speed maximum. On both committed
   captures this is the last pre-contact frame, but with a tee'd ball or a late release the speed maximum
   can precede contact. The pipeline lane uses a separate face-centre impact split; whether the two
   definitions are reconciled anywhere was not established.
7. **`replay_post_impact.py` patches `dynamics.replay_dt_s` with `unittest.mock.patch` in production
   code** to change the integration step. It works single-threaded; whether concurrent lanes can run in
   one process (thread-unsafe global patch) was not established.
8. **Pinned Tools version.** `vendor/ud-tools` is empty here, so the C3D reader exercised is the Tools
   working tree at `<checkouts>/Tools`, not necessarily the pinned commit.
