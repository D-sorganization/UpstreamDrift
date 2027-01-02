# Shared Infrastructure Directory (Part 3/3)

## Swing Lesson PDF

`src/shared/python/reporting/swing_report/lesson_pdf.py` (#17693) prints selected
plot pages for the desktop dialog and CLI via `ReportViewModel.export_handout`.
The [handout guide](../../motion_capture/swing_lesson_pdf.md) describes
eligibility and the difference between this file and a technical package.

Part of the [Shared Infrastructure Directory](../shared-infrastructure.md) index.

## Stance-Relative Waist Paths

`src/shared/python/motion_matching/waist_motion.py` (#17606) projects waist
marker midpoints in the address frame using the shared segment translation
calculator. `waist_report.waist_html` provides linked replay, print and CSV.
See [Waist Motion From Address](../../motion_capture/waist_motion.md).

## AffineDrift Comparison Fixtures

`src/shared/python/affine_drift/` (#15800) owns the public AffineDrift replay data. `fixture_exporter.export_affinedrift_fixture` publishes two impact-aligned runs as the allowlisted `affinedrift-compare/v1` fixture (<300 KB, no simulation archive references) and `validate_affinedrift_fixture` gates it. `viewer_fixture.to_viewer_fixture` derives the `affinedrift_compare.v1` data the React `AffineDriftCompareViewer` reads from a validated export, so every time, angle, joint and event it draws is an exported value; labels and the trunk-angle channel come from `viewer_fixture_settings.json`. `validate_viewer_fixture` refuses everything the viewer's TypeScript parser throws on, and `write_viewer_fixture` writes the converted file under the same ceiling. Checks raise `FixtureSchemaError` (a `ValueError`) and survive `python -O`. Do not hand-author viewer fixtures or add a second converter.

## Paired Turn Comparisons

`src/shared/python/swing_comparison/separation_report.py` (#17589) compares
upper-trunk and shoulder-girdle separation at the same event using existing
`TurnMetrics`. Use `separation_plot.separation_pages` for paginated figures.
See [Comparing Trunk and Shoulder Separation](../../motion_capture/separation_report.md)
for the Python API, matching rules and interpretation.

## Support Polygon Geometry

`src/shared/python/humanoid_character_builder/core/support_polygon.py` (#16997) owns the one finite XY coordinate contract (`require_xy`) shared by direct `SupportPolygon` construction, the footprint hull factory (`SupportPolygon.from_points`) and query points, plus the named `SupportState` (`SUPPORTING`, `DEGENERATE`, `NO_VERIFIED_HULL`) and the signed-margin queries. Construction is the hull builder: both entry paths store only the ordered convex hull, so an unordered set cannot masquerade as a polygon. A hull Qhull rejects splits by what the fallback can measure: when the SVD rank probe answers that the set is flat — second singular value at or below `_COLLINEAR_RANK_RTOL` (1e-12) times the first, on coordinate-scaled points — the canonical sorted flat list is kept and the state is `DEGENERATE`, a numerical rank decision under a named tolerance rather than a proof of exact collinearity; otherwise the result is an empty unsupported polygon carrying a typed `HullFailure` (`qhull_rejected`, `invalid_points`, or `rank_probe_failed` when the probe itself cannot run) rather than anonymous `[]` or an escaping `LinAlgError`. `contains` is exactly `distance_to_edge(point) >= 0.0` (the boundary is closed), and an outside margin is the explicit `-1.0` sentinel rather than an implied precision. The finiteness, containment and distance rules come from `model_generation.core._support_geometry`; do not add a second copy. `humanoid_character_builder.core.model` re-exports `SupportPolygon` for existing importers.

## Downswing Coordination

`src/shared/python/motion_matching/turn_replay.py` (#17596) owns the local `downswing-turns/1` projection. Reuse `capture_turn_inputs` for native-world events and `marker_turn_lines` with zero body gap filling. The Motion Capture viewer checks this projection in `ui/src/components/analysis/coordination/trajectory.ts`. See `docs/motion_capture/downswing_turns.md` for example regeneration and clock conventions.

## CI Runner Routing Evaluator

`scripts/ci/runner_routing.py` resolves a workflow job's `runs-on` value to the concrete runner label GitHub would pick, for the expression subset the CI routing uses (`!`, `&&`, `||`, `==`, `!=`, string literals, `github.event.repository.private`, `vars.CI_RUNNER_MODE`). Tests assert on the resolved label instead of on the expression text, so a green assertion states which runner a job actually gets; anything outside that subset raises `ExpressionError` rather than passing vacuously. The closed sets of opt-in-hosted, sensitive-local, owner-pinned and vendored jobs are named in `tests/ci/test_fleet_runner_routing_offload.py`. Hosted execution is an explicit `vars.CI_RUNNER_MODE == 'hosted'` opt-in; publication, incident-reporting, credentialed and owner-pinned jobs stay on the local fleet lane.

## Measured Prediction Loop

`src/shared/python/prediction_validation/` (#17175, [ADR-0065](../../adr/0065-measured-prediction-loop-contract.md)) owns the headless contract for predicting the change in measurable outcomes under a declared intervention and scoring it against held-out measurements. `InterventionSpec` (`intervention.py`) declares the baseline and intervention conditions; `predict_intervention` (`prediction.py`) runs them through an injected `PredictionPlant` (`plant.py`) and returns a `PredictionReceipt` (`receipt.py`), which is `blocked` and carries no numbers when a requirement is unmet. `preregistration.py` pins the rules before held-out data is read, `split.py` builds seeded calibration and held-out plans and refuses leaks, and `scorecard.py` applies the gates and emits the tier decision. New what-if or prediction features must emit receipts through this package rather than inventing a parallel format. Engines and data sources are injected; do not import `src.engines` or `src.api` from it. For the paired study, `study_evidence.py` (`PairedStudyInputs`, `StudyEvidence`) holds what a paired scorecard rests on and derives its units from the records; `study_predictions.py` makes the predictions and checks a seal by making them again; `study_baseline.py` fits the sealed kinematic regression; `study_noise.py` takes the noise from the null changes of the repeat blocks; and `bench_conditions.py` checks each shaft's condition against its bench record. `scorecard_gates.py` holds the gates and the result of one quantity, `scoring_records.py` the metric result records, and `open_data/reading_log.py` logs every reading of held-out outcomes by the open-data rung.

Further modules of the paired study:

- `bench_sheet.py`: the CSV sheet from which a shaft bench record is written.
- `fill_in.py`: the strict reader of the CSV files a person types numbers into.
- `study_shot_files.py`: the fill-in sheets of a study, one row per planned shot.
- `study_collection.py`: the data manifest, from the collection log and the raw exports.
- `study_drafting.py`: the unsigned study plan, from the description a person gives.
- `study_seal_inputs.py`: the shaft conditions and fit settings that `seal` reads.
- `signer_names.py`: what a name in a sign-off block must look like.
- `canonical.py`: rebuilds a record from its own document before anything is decided.
- `log_lock.py`: lets one process at a time change a log of held-out readings.
- `noise_ceilings.py`: where the registered noise ceilings come from (pilot or by hand),
  which of them can never bind, and how they are shown.
- `sealed_rules.py`: which ceilings and features each seal of a study used, and what was
  changed between two seals.
- `noise_basis.py`: what the noise of a paired study is made of, and when it is above
  the registered ceiling.
- `plausible_values.py`: registered bounds of what a study file may hold and how noisy
  it may be.

## Speed Peak Sensitivity

`src/shared/python/biomechanics/peak_sensitivity.py` (#17580) compares raw and time-averaged speed maxima on a fixed event clock. `peak_sensitivity_plot.plot_peak_sensitivity` draws the figure. See [peak timing](../../motion_capture/peak_sensitivity.md) for the measurement contract and export example.

## Closed-Form Weld Reference

`src/shared/python/simulation_backends/analytic_weld_reference.py` (`TiltedClubOnHub`) is the independently derived Newton-Euler reference for the ZTCF/ZVCF hand-on-club split (#15685). Test-only software reference, not a golfer or club model.

## Swing Repeatability

`src/shared/python/biomechanics/swing_band.py` (#17571) computes event-relative scalar quartiles for a set of `GolfMetrics` recordings, with sample counts and timing discrepancies. Reuse `swing_band_plot.band_html` for the standalone report. See [measurement assumptions](../../motion_capture/swing_repeatability.md).

## Twelve-Sensor RW3 Inverse Kinematics

Use `src.engines.physics_engines.mujoco.python.rw3_sensor_ik.RW3SensorIK`
for [calibrated pose residuals](../../motion_pipeline/rw3_ik.md) with
the shared club-frame covariance and Huber calculation.

## Tool Contract

`src/shared/python/tool_contract/` (#17271) is the one Qt-free, versioned description of a tool that schema-driven tool pages render: inputs as JSON Schema, `UiHints` (groups and field controls) and `ResultHint` viewers. Inconsistent contracts raise `ValueError` naming the tool or field. `ordered_fields` gives the render order, with inputs that have no hint last; `validate_against_manifest` rejects a `tool_id` that is not a launcher tile. `ToolContractRegistry` (#17282) holds the served contracts and refuses duplicate ids and ids that are not a launcher tile (from `launcher_manifest.json` or `models.yaml`); a tool's own contract lives in its package (`src/tools/<tool>/tool_contract.py`), or beside the API route whose request models it derives from (`src/api/routes/cross_engine_tool_contract.py`, #17330), and `src/api/routes/tool_contracts.py` registers and serves them read-only. `validate_inputs` (`inputs.py`, #17328) checks input values against a contract without running anything: it fills in defaults, returns the inputs in render order, and raises `InvalidToolInputsError` with every error keyed by field; `input_digest` is the SHA-256 that identifies the result. `POST /tool-contracts/{tool_id}/validate` serves both. `schemas/tool-contract-v1.json` is generated and byte-checked; regenerate it with `python3 -c "from src.shared.python.tool_contract import render_tool_contract_schema as r; print(r(), end='')" > schemas/tool-contract-v1.json`.

## Angular Travel Timing

`src/shared/python/biomechanics/rotation_timing.py` (#17604) integrates a
`GolfMetrics` angular speed channel on its native clock. Use `rotation_timing`
for central travel intervals, `timing_csv` for export and
`rotation_timing_report.timing_html` for selectable offline reports.
See [Rotation Timing](../../motion_capture/rotation_timing.md).

## Impact-Aligned Coaching Sheet

`src/shared/python/swing_comparison/coach_report.py` renders a single offline
HTML document from the existing `ComparisonReport`. Use `report.to_html()`
or the package function `comparison_to_html`. The sheet uses each swing's
estimated impact time and suppresses comparisons across different thorax
proxies. See the [usage and timing conventions](../../motion_capture/coach_report.md).

## Matched-Swing Partition Isolation

Use `src.shared.python.matched_swing.partition_isolation` (#18022) for fail-closed
partition scopes (`PartitionScope`, `build_partition_scope`), non-overlapping
store-root and namespace enforcement (`PartitionedSwingStore`), pinned safe path
resolution (`resolve_safe_path`), domain-separated dedup keys
(`scoped_dedup_key`), mandatory ancestry checks, and authoritative public-build
gating (`assert_public_build_eligible`, holding `CMU`, `GolfPose`, and private
tenants out of public builds).

## Grip Load Reports

Use `src.shared.python.reporting.swing_report.hub.hub_report(manifest, samples)`
for optional grip loads. The [input contract and reversal calculation](../../research/grip_hub_reference_frames/README.md#optional-grip-load-report)
cover the shared capture clock, units and unresolved crossings.

## Swing Report Capture Manifest

Use `src.shared.python.reporting.swing_report.validate_manifest(document)` to
read [capture manifest v1](../../../schemas/swing-report-manifest-v1.json).
Add `clock.impact_offset_ms` to each elapsed time for impact-relative plots.
All metrics reference one event table. Wrist sign pairs are ordered by flexion
then ulnar deviation. A missing channel carries units, a reason and an explanation.
Call `to_dict()` for an independent JSON copy. Cross-engine publication still
requires the separate `validate_swing_report` contract and its withholding rules.

## Optical Club Studies

Use `src/shared/python/motion_matching/cluster_observations.py` to validate the
clock and marker triangles and fit both clusters to their first shared
observation with the existing pose solver. Each cluster keeps its own missing
observations.

Related studies in the same package are tracked separately. The relative
motion study (#17655, `cluster_motion.py`) measures offsets in the moving
grip frame and reports both fit errors. The component study (#17660,
`club_rotation.py`) projects centered angular velocities onto the line
between the two centroids. Its offline report uses `club_rotation_report.py`
and `club_rotation_view.html` for pinning, CSV and print.

## Direct RW3 Wrist Angles

Use `src.shared.python.anatomical_angles.rw3_wrist` for calibrated YZX
inference and the separate CMU forearm-marker ablation. See the
[calculation reference](../../motion_pipeline/rw3_wrist.md).

## Unified Mocap Coordinate Frames

Use `src.shared.python.motion_pipeline.coordinate_frame` (#17949) for
right-handed `CoordinateFrameSpec` resolution, anatomical `up_axis` /
`target_axis` inference overriding missing or contradictory `POINT:Y_SCREEN`,
verified SO(3) conversion to canonical `+Z` up and Three.js `+Y` up, truthful
C3D `X_SCREEN`/`Y_SCREEN`/`UNITS` export metadata, and SwingLab
`ViewerFrameState` gating.

## Synthetic Club Builds

Use [club_fitting.club_build](../../../src/shared/python/club_fitting/club_build.py)
for versioned SI shaft, grip and head specifications, trim instructions and
[synthetic driver and iron fixtures](../../research/club_build.md).

## Shaft Replay Sweeps

Use `src.shared.python.club_fitting.replay_sweep` for grid or Latin hypercube
designs, fixed-motion caching and `ShaftFitRecord` exchange. Use
`src.shared.python.club_fitting.pareto.rank_fits` for paired N=4 and N=12
Pareto fronts, uncertainty ties and report rows. See
[Replay Sweep Assumptions](../../research/shaft_replay.md).

## Pelvis and Chest Motion

Use `src.shared.python.biomechanics.compute_center_kinematics` for signed
sway, thrust, lift, sway gap and projected endpoints in either stance.
See the [calculation reference](../../motion_pipeline/center_kinematics.md).

## Matched-Swing Manifest

Use `motion_datasets.matched_manifest.MatchedSwingManifest.model_validate_json`
for a strict `matched_swing_v1` trial snapshot. Each SHA-256 identifies bytes
within the authorized partition. MultiSenseGolf requires a separate native
10 Hz insole object alongside 96 Hz C3D. Other sources without insoles use
explicit null. Missing IK or FD states also use null. Body showcase eligibility
requires body IK and C3D round-trip passes. Verify bytes, rights and each
requested output independently before use.

## Showcase Package Regeneration

`fleet_render.showcase_regenerator` stages nine presets through an injected runner,
verifies SHA-256 digests, and replaces a dedicated single-writer package directory.

## Zero-Feedback Shooting Audit

See [Single-Shot Forward Dynamics](../../development/full_body_models/SHOOTING_AUDIT.md)
for the native same-input comparator and frozen thresholds (#18050).

## Capacity-Weighted Inverse Dynamics

[IDOptions](../../../src/shared/python/motion_matching/id_regularization.py) selects
the actuated metric and capacity model for the [affine inverse](../../../manuals/upstreamdrift/chapters/16-same-input-parity.qmd) in #18079.

## Parametric Hosel Delivery

Use [physics.shaft_contact](../../../src/shared/python/physics/shaft_contact.py)
for [parametric hosel delivery and contact](../../research/shaft_contact.md).

## Measured Force-Plate GRF Injection

`motion_matching.measured_grf_injection` provides the exclusive `GRFSource` enum,
SE(3) dual-plate wrench transform, strict in-window linear resampling of the world
wrench (never of CoP and force separately), and canonical SHA-256 provenance
verification covering the total and per-foot wrenches for KKT RHS assembly (#18081).
Masked numeric entries and non-real NumPy scalars raise `GRFPayloadError`; fill or
drop missing samples before injection. Roles, plate IDs, frame and units must be
plain nonblank `str` values (not `str` enums or NumPy strings), and the verifier
rejects metadata of any other type.

## Bounded Wrist Tracking

Use [wrist_fd](../../../src/shared/python/motion_matching/wrist_fd.py) for
[hold limits and grip intervals](../../physics/wrist_fd.md) in FD matching.

## Double-Pendulum Equations-of-Motion Report

[eom_report](../../../src/shared/python/eom_report/__init__.py) derives closed-form
Lagrange, Newton-Euler and Kane equations for the planar double pendulum from one
SymPy tree and renders text, LaTeX and PDF with every section labelled derivation,
algorithm or restatement. Every printed equation is the expression the algorithm
lambdifies. The harness fails on a changed mass, a flipped Coriolis sign and a
workless error. Parameters are synthetic; flexible shaft, contact and muscle
actuation are not covered. See [Equations-of-Motion Report](../../development/eom_report.md) (#18302).

## Report Library Core

`reporting.report_library` is the headless core for report-library WP1
(#18326): versioned package-manifest and ledger-entry schemas under
`schemas/`, a public feature registry (`list_features`/`get_feature`), and
one `dispatch` operation surface (list, validate-options, build, verify,
status, read-ledger) shared by the thin CLI in `report_library.cli`.
API/MCP adapters are the next ordered step of #18328 and call `dispatch`
unchanged; the GUI render-request preset schema (#18327) is separate.

## Shoulder Girdle at Address

Use [address_girdle](../../../src/shared/python/motion_matching/address_girdle.py)
to measure bilateral hub-to-shoulder angles in thorax axes and check the
neutral forward kinematics and shoulder attachments before regularizing IK.
