# Shared Infrastructure Directory (Part 2/3)

Part of the [Shared Infrastructure Directory](../shared-infrastructure.md) index.

### Sidekick (AI Chat / Agentic Assistant)

Sidekick is the cross-shell AI chat surface. Two host implementations
consume one shared design-token contract:

- **React/Tauri shell:** [`ui/src/pages/Chat.tsx`](../../../ui/src/pages/Chat.tsx)
  routes at `/chat`; the panel itself is
  [`ui/src/components/ui/ChatPanel.tsx`](../../../ui/src/components/ui/ChatPanel.tsx)
  and binds its surface palette to `var(--sidekick-color-*)` /
  `var(--sidekick-space-*)` CSS variables (declared in
  [`ui/src/index.css`](../../../ui/src/index.css)).
- **PyQt launcher panel:**
  [`src/shared/python/ai/gui/assistant_panel.py`](../../../src/shared/python/ai/gui/assistant_panel.py)
  (`AIAssistantPanel`, window title "Sidekick"). The launcher
  embeds it both as a splitter pane
  (`src/launchers/launcher_ui_setup.py`) and as a registered
  [embeddable tool](#launcher-embedding--cross-tool-ipc) so users can
  open it via right-click → "Launch in Tab" / "Launch in Dock".

Shared infrastructure:

- **Design tokens:**
  [`src/shared/python/theme/sidekick_tokens.py`](../../../src/shared/python/theme/sidekick_tokens.py)
  maps active launcher theme colors onto canonical `sidekick.color.*` /
  `sidekick.space.*` / `sidekick.radius.*` / `sidekick.font.*` keys. The
  TypeScript mirror is
  [`ui/src/api/themeClient.ts`](../../../ui/src/api/themeClient.ts); both maps are
  pinned in lock-step by
  [`tests/unit/theme/test_sidekick_parity.py`](../../../tests/unit/theme/test_sidekick_parity.py).
- **Embeddable adapter:**
  [`src/tools/sidekick/_embed_adapter.py`](../../../src/tools/sidekick/_embed_adapter.py).
  Self-registers via
  [`src/launchers/embedded_tool_bootstrap.py`](../../../src/launchers/embedded_tool_bootstrap.py)
  and exposes the tile through
  [`src/config/models.yaml`](../../../src/config/models.yaml).
- **Chat context bridge:**
  [`src/shared/python/ai/chat_context.py`](../../../src/shared/python/ai/chat_context.py)
  — thread-safe ring buffer (`record_event`, `get_chat_context`) with
  redaction of `password` / `token` / `secret` / `api_key` / `/home/` /
  `C:\` patterns and a 4 KB dump cap. The WebSocket handler in
  [`src/api/routes/chat_ws.py`](../../../src/api/routes/chat_ws.py) injects the
  payload as a `system` message when populated; gate with
  `UPSTREAMDRIFT_SIDEKICK_CONTEXT=0` to disable.
- **Agentic tools:** new analytical surfaces register through the existing
  AI tool registry. The current cross-engine example is
  [`src/shared/python/ai/tools/sidekick_analytics.py`](../../../src/shared/python/ai/tools/sidekick_analytics.py)
  (`summarize_simulation_run`). The system prompt in
  [`src/shared/python/ai/system_prompts.py`](../../../src/shared/python/ai/system_prompts.py)
  advertises registered tools to the assistant.
- **Agent action layer (epic [#5967](https://github.com/D-sorganization/UpstreamDrift/issues/5967), ADR-0017):**
  [`src/shared/python/sidekick/agent/`](../../../src/shared/python/sidekick/agent)
  — the single audited choke-point for every agentic action. New
  Sidekick actions register through `SidekickActionService`; the
  planner translates LLM tool calls into validated `PlannedStep`s; an
  access policy gates writes and destructive actions; an audit sink
  records every call. Host integrations (launcher, Pose Studio, ...)
  implement `HostActionPort` — sidekick never imports them. See
  [`docs/sidekick/agent.md`](../../sidekick/agent.md) for the worked
  example of adding a new action.

When extending Sidekick — adding a tool the assistant can call,
extending the chat context bridge, or restyling the panel — reuse these
surfaces rather than forking new color/spacing constants or new event
buses. For anything the assistant should _do_ (not just compute),
register a new `ActionDescriptor` via `SidekickActionService` rather
than wiring a one-off `ai.tools.*` module.

**If you need a standalone Sidekick app, use `sidekick.standalone.*`; do not
write a new shell.** The standalone package
([`vendor/ud-tools/src/shared/python/sidekick/standalone/`](../../../vendor/ud-tools/src/shared/python/sidekick/standalone))
provides:

- `sidekick.standalone.runner` — headless `sidekick run --calculator <name>`
  dispatcher (no GUI or display required).
- `sidekick.standalone.preferences` — typed preference surface backed by an
  injectable `SessionStore`.
- `sidekick.standalone.onboarding` — first-run sentinel + 3-step state machine.
- `sidekick.standalone.session_store` — `InMemorySessionStore` (tests) and
  `FileSessionStore` (production).

These modules are canonically owned by Tools. Never recreate or edit them under
`src/shared/python/sidekick/`; make changes in Tools, merge them, and repin the
exact `vendor/ud-tools` gitlink. UpstreamDrift-only Sidekick extensions must be
classified in
[`scripts/config/shared_python_ownership_exceptions.yaml`](../../../scripts/config/shared_python_ownership_exceptions.yaml);
startup exposes only those exact module names and fails closed on unclassified,
unresolved, or newly conflicting files.

See [`docs/sidekick/standalone.md`](../../sidekick/standalone.md) for the user-
facing guide and [ADR-0018](../../adr/0018-standalone-sidekick.md) for design
rationale (issues #5984, #5985, #5986, #5987).

### Rust Kernels

- `rust_core/upstream-physics/` — RK4 integrator, aerodynamics, contact,
  swing-plane fit. Built via `maturin develop`; consumed by Python
  via `src/shared/python/physics/rust_kernel.py` (which falls back to
  pure Python if the Rust wheel isn't installed). See section F for
  when to write Rust.

## Shared Model and Video Analysis

- `motion_capture.coaching.reference_distances` uses registered sampling for
  metric point/plane readouts; missing motion remains unavailable.
- `motion_capture.coaching.native_geometry.NativeGeometryRenderer` submits
  scene-bound reference meshes through the existing `fsp_renderer.Viewport`
  protocol. The world frame is explicit. Pose Studio supplies the qualified
  native adapter; use shared geometry rather than another plane generator.
- `tools.capture_rig.geometry_controls.GeometryControls` edits the same
  immutable document in comparison, model analysis and Pose Studio.
- `motion_capture.reference.trace_import` reads bounded Trace v2 marker motion
  into the existing reference importer. See the Trace metadata contract in
  `docs/motion_capture/reference_model_fitting.md`; do not infer FK from q-only
  traces or duplicate the shared Trace reader.

The [Shared Analysis Contracts](../../architecture/SHARED_ANALYSIS_CONTRACTS.md)
record units, frames, ownership, failure behavior and tests across these providers
and consumers. Use the existing capability registry as the product map authority.

## Native Simscape Marker Frames

The MATLAB `motion_matching/shared/build_golf_kinematics.m` factory resolves the loaded golf model's coordinate identities and body frames. `intrinsic_xyz_to_rotm.m` converts its intrinsic XYZ rotation outputs into world-from-body matrices; `project_body_markers.m` applies fixed body-local marker offsets in metres. Use these with native solved states and the current geometry snapshot. Kinematic solves do not establish forward-dynamics agreement. `simulate_with_coefficients.m` remains the sole production forward-simulation entry point. The frame schema deliberately leaves Hip's direct log source empty because `HipGlobalPosition` measures the fixed joint base.

`configure_capture_velocity_targets.m` returns a cleanup guard that holds the native independent velocity priorities for a fit session. Keep it alive across all forward replays, then clear it to release Fast Restart and restore target settings. Native tests cover repeated cold/warm replays and exception cleanup. Per-call SimulationInput mask overrides are not a substitute: they failed restoration during Fast Restart. No source model is saved, and simulate_with_coefficients remains the sole simulation entry point.

`golf_marker_velocity_map.m` maps the schema's independent native rates to all joint rates and marker-major XYZ velocities for fixed body offsets. It uses explicit SI units and the native [frame-velocity conventions](https://www.mathworks.com/help/sm/ref/simscape.multibody.kinematicssolver.addframevariables.html): linear in base/world axes, angular in follower/body axes. Its angular column is tested against native pose differencing. Position and velocity seeding share `dependent_coordinates` in the native schema. Final forward initialization must separately satisfy the requested rates.

`fit_golf_pose_seed.m` fits native frame proxies or optional fixed body-local marker offsets with fixed geometry and a weak pose prior. Repeated frame names support multiple attachments; it reuses the native rotation conversion and marker projector. Its local optimum is not a global kinematic lower bound. It resets the supplied KinematicsSolver roles and requires final native targets and constraints to hold. Its explicit Euclidean proxy RMS avoids confusion with per-coordinate RMS. This is pose seeding only; geometry identification and final forward dynamics require separate evidence.

`simulate_golf_markers.m` connects the sole native forward wrapper to fixed marker attachments. It maps original logged joint states through the qualified kinematic snapshot before interpolating Cartesian positions; canonical interpolated joint angles must not be used as closed-chain poses. The shared Python `prefix_fit.fit_prefixes` accepts an optional relative finite-difference step for solver-resolved sensitivity calculations.

`src/engines/Simscape_Multibody_Models/python/tour_fit_state.py::qualified_fit_identity` validates and copies a qualified native SI q/qd state, inch geometry and fixed attachments for a capture and prefix horizon. The checkpoint reader requires exact declared identity equality. The runner verifies the state again in native forward dynamics before fitting.

`tour_fit_state.py::transfer_prefix_candidate` reuses a completed torque candidate for a fresh longer-prefix objective after verifying fixed native state/attachments and effort units. The shared `bernstein_to_simscape` converter accepts 1–7 control values per joint and retains a seven-coefficient native output, allowing constant/linear profiles before unlocking higher degrees. Polynomial transfer supports degree zero through six: De Casteljau interval transformation followed by degree elevation preserves the existing physical-time curve, with extrapolated control bounds checked before simulation. Native higher-degree fitting still needs qualification. `prefix_fit.py::bernstein_effort_range` computes numerical endpoint/interior-stationary extrema for reporting actual profile ranges separately from Bernstein control bounds. `motion_matching/rigidity.py::rigid_attachment_residuals` reuses the existing Kabsch helper to quantify a conditional fixed-attachment residual floor with independent body poses; it must never replace native forward replay. `enable_revolute_actuator_log.m` adds the native revolute effort sensor without replacing existing signals; the instrumented reference supports all 27 actuator channels. `audit_saved_golf_candidate` requires 27 by default, with explicit 22-channel legacy mode.

`audit_golf_actuator_torques.m` compares native polynomial commands against the 16 explicit scalar ActuatorTorque logs on their own timestamps. It reports the remaining coordinates as unlogged, rejects missing logs, and never substitutes reaction forces/torques. Use it on retained raw output to qualify the observable actuator paths.

The root Bushing Joint also exposes six actuator-sensing channels under HipLogs.TranslationForce[XYZ]Input and HipTorque[XYZ]Input. Despite the legacy suffix, these are sensor outputs. Translation polynomial commands are world-resolved; sensed forces are in the fixed hip base and require transpose(Rx(PlaneTilt)) before comparison. `audit_golf_actuator_torques` schema 2 requires this explicit rotation and separates N from Nm. The source trace is in the tour-matching evidence directory; the [Bushing Joint sensing reference](https://www.mathworks.com/help/sm/ref/bushingjoint.html) distinguishes primitive actuator outputs from composite reactions.

`select_capture_marker_frame.m` selects validity-flagged finite observations in requested label order from the tour capture payload and returns attachment indices. It distinguishes a valid origin from missing zero placeholders. `attached_pose_probe.m` uses it for connected-pose diagnostics.

`pose_estimation.estimate_keypoint_offset` is reused by the Simscape `calibrate_pose_attachments.py` reproduction command for confidence-weighted fixed local marker attachments from verified native body frames. Preserve its proper-rotation checks, covariance/scatter reporting and valid-observation selection; fitted attachment candidates require fresh forward-state qualification.

`tour_fit_state.verify_native_initial_state` requires declared q/qd and native kinematic marker projection to agree with a forward replay, while reporting nonzero capture residual independently. This allows calibrated geometry/attachments without falsely requiring perfect initial marker fit or relaxing physical-state verification.

## Historical Research Fit Jobs

The optional `motion_matching.pipeline.MarkerLinearizationPlant` capability
creates a `MarkerLinearizer` returning immutable `MarkerLinearization` world
points and native-coordinate derivatives. It does not extend the required
`MatchingPlant` protocol. Historical fitting combines this owner-provided
derivative with `CameraProjection.project_jacobian`; unsupported providers
retain finite differences and malformed advertised providers fail closed.
See [Analytic Marker Derivatives](../../development/necromatcher-analytic-marker-derivatives.md).

The workspace facade exports `NativeRefitOptions` and `start_native_refit` for
immutable source-bound historical refits. Reuse `motion_matching.jobs` for owned
job execution, cancellation, manifests and recovery. `MatchingWorkOutcome`
retains explicit rejection after computational success and serializes publication
against cancellation. The native worker uses canonical image evidence and Hermite
MAP fitting with immutable warm-start samples; source PTS and unqualified camera
assumptions cannot certify physical derivatives or joint efforts. See the
[Necromatcher Native Fitting Procedure](../../development/necromatcher-native-fit.md).

The canonical estimation facade exports `initialize_authored_hermite` and its immutable receipt DTOs. Historical fitting exports `initialize_image_trajectory` for explicit seed authoring without optimization; `fit_image_trajectory` shares preparation/result assembly while preserving original priors and pixels. Reuse `NativeFitBinding.authored_coordinate_bounds()` for captured definition/XML/unit-bound authored radian ranges; compiled joint limits remain disabled. See [Authored Initialization](../../development/necromatcher-authored-initialization.md) and [Authored Ranges](../../development/necromatcher-authored-ranges.md).

`historical_fit.ImageSplineStart` and the optional exact start on `fit_image_trajectory` preserve physical Hermite coefficients, native model/order identities and the original knot clock. Reuse `workspace.necromatcher_spline.preserved_fit_spline` for SDK-free plan/worker recall, and `refit_plan.baseline_config` for complete canonical recipes across both hosts. See [Saved-Spline Restart](../../development/necromatcher-saved-spline-restart.md).

### Repository Python Worker Environments

`core.repo_python_environment(repo_root, base=None)` is the public, pure
repository-worker environment builder shared by Capture Rig and Necromatcher.
Run module commands with cwd set to repo_root. It prioritizes repo_root/src for
bare package imports, preserves SDK/runtime settings and does not mutate the
parent mapping. Regression tests cover absent PYTHONPATH, duplicate source
roots, idempotence and real native workers launched by a fresh Qt parent.

### Historical Research Refit Controls

workspace.NativeRefitSession owns bounded live handles over MatchingJobService
and reopens canonical run manifests for history. submit/view/cancel/close are
shared by the native modeless dialog and local-client HTTP routes. refit_plan
returns verified coordinate/sample choices and recorded priors. It does not
invent missing scales. project_store.validate_workspace_id exposes the existing
identity contract for early admission before native work. UI request types are
generated from the strict RefitRequest schema.

### Historical Research Video Captions

`workspace.CaptionOverlayOptions` is the SDK-free, versioned display recipe
owned by `workspace/necromatcher_caption.py`. Pass its optional `caption_overlay`
keyword to `workspace.export_fit_video` or `workspace.NativeVideoSession.submit`
to reuse measured compact research captions in the existing exporter/worker.
Omitted options preserve legacy captions; enabled manifests authenticate source
dimensions, rational PTS, qualification and complete semantic/layout records.
See [Compact Research Captions](../../development/necromatcher-compact-captions.md).

### Historical Authored Generalized Efforts

workspace.AuthoredEffortProfile and NecromatcherLibrary.load_effort_profile
preserve exact model/fit bindings and ordered N/N\*m channels for declared m/rad
coordinates. Import and export reuse canonical PiecewisePolynomialTorque with
strict JSON validation and bounded finite evaluation. Native units and source
physical timing remain separate qualification requirements. See the
[Authored Effort Procedure](../../development/necromatcher-effort-profiles.md).

### Compiled Historical Model Resources

workspace.load_native_fit_binding returns one NativeFitBinding over the canonical
MatchingPlant factory. MuJoCo exposes compiled coordinate_units through the
optional ScalarCoordinateUnits protocol, with slide m and hinge rad units in
named order. Projection and native refitting reuse this resource; efforts checks
exact model/fit hashes, ordered units and authored timing before native command
mapping. Scientific acceptance remains independent. See the
[Native Resource Procedure](../../development/necromatcher-native-resources.md).

### Bounded Hermite Coordinate Domain

`src.shared.python.estimation.HermiteBoundsDomain` represents a conservative C1 whole-segment bound through Bernstein controls. `MapEstimatorOptions.trajectory_domain` preserves physical callback/saved coefficient contracts while the existing single-trial MAP solver optimizes bounded internal positions/slopes. `ImageFitConfig.coordinate_bounds` binds immutable named native limits; unsupported names or infeasible seeds fail before solving. Reuse this domain instead of clipping stored trajectories or introducing another fitting scheduler. Active branch ties use an explicitly documented generalized derivative; bounds do not qualify nonlinear grip/contact or dynamics. See [Hermite Bounds Procedure](../../development/necromatcher-hermite-bounds.md).

### Authored Source Contact Phases

Reuse `historical_fit.ContactPinSchedule` / `ScheduledConstraintOptions` for exact source-clock phase-dependent normal-height pins. Legacy native options, stable residual rows and unilateral nonpenetration remain canonical. `workspace.necromatcher_contacts.contact_schedule_binding` validates capture/hash, exact original boundary PTS and reviewed decoded-frame hashes before native optimization. Phase assumptions do not infer no-slip contact or physical forces. See [Contact Phase Procedure](../../development/necromatcher-contact-phases.md).

### Explicit Fitting Coordinates and Stored Overlay Recall

Reuse public `historical_fit.expand_image_spline_coordinates` and `SplineCoordinateExpansion` to expand a checked Hermite decision selection without changing geometry or old coefficients. Added coordinates remain constant before optimization, with a detached reference-pose receipt and changed decision identity. Reuse `workspace.build_native_fit_payload` for canonical worker/derived-seed serialization; expansion-only records cannot inherit optimized/converged metadata. Strict initializer and native authored-range extraction remain authoritative. See [Coordinate Expansion Procedure](../../development/necromatcher-coordinate-expansion.md).

`NativeVideoSession.stored_runs(fit_id)` and `view_for_fit(fit_id, run_id)` reuse canonical status and current parent binding checks for durable native recall. The dialog selector submits no new job. Guarded downloads/transfer remain shared; successful research exports remain rejected. Unreadable unpublished run directories are logged and omitted, while selected binding corruption is rejected. No full video hashing is added to polling.

### Raw Shaft Fragment Derivative Diagnostics

Reuse the curated `motion_matching.historical_fit.FragmentDerivativeOptions`,
`FragmentDerivativeCheck`, `FragmentDerivativeAssessment`,
`assess_fragment_derivatives` and `optional_fragment_derivatives`. The pure core
uses canonical `CameraProjection` and public `MarkerLinearizer` data; no native
state, FK, solver or renderer is duplicated. Results are immutable raw px/rad
checks with strict order/units and explicit unavailable/bound-limited nulls.
Source/model/clock authentication remains in canonical workspace admission.
See [Procedure](../../development/necromatcher-shaft-fragment-diagnostics.md).

### Authenticated Replay Impact and Local Research Golf

Reuse public `workspace.NativeImpactSession` for bounded authored replay-impact
jobs, verified saved-run recall and checked four-file exports. The public
`workspace.load_replay_impact_receipt` authenticates companion state against
exact retained trajectory bytes; portable receipt loading does not freshly
authenticate Library parents. `workspace.load_research_impact_shot` performs
Library admission and returns an immutable `ResearchImpactShot` with exact saved
velocity/spin, parent/receipt hashes, assumptions and authored-clock limits.
Declared proper aim rotations use the existing spatial transformation owner.

`GolfSessionService.prepare_research_shot` explicitly admits unverified
`MODEL_CONTACT` only to the actual connected `LocalReferenceAdapter`. Reuse its
ordinary arm, cancel and submit lifecycle and `get_local_trajectory_record` for
detached confirmed local samples. Ordinary qualified-contact admission and
external delivery gates remain unchanged. This creates a new local-default
flight, separate from the original retained impact flight and environment;
local session results are not claimed as restart-persistent. Native avatar,
course feedback, physical source time and historical qualification remain open.

Both hosts reuse these owners; future players should supply persistent Library
records and explicit declarations rather than another physics or lifecycle
implementation. See [Replay Impact Procedure](../../development/necromatcher-replay-impact.md)
and [Local Research Golf Procedure](../../development/necromatcher-local-research-golf.md).

### Golf View Presets and Bundle Overlay Provider

`golf_view_presets` holds the four golf camera presets (face-on, down-the-line,
overhead, oblique) in the Z-up spec frame (golfer faces -X, target line -Y) with
adapters for MuJoCo, Drake MeshCat, meshcat-python (Rx(-90 deg) scene transform)
and the simbody visualizer. `force_overlay.bundle_provider` builds
ForceTorqueFrame series from same-input bundles (efforts to joint-torque arcs,
the shared contact law to per-foot GRF at the CoP, weight at the CoM); the
MuJoCo `overlay_source` supplies its contact and kinematics. Epic #11673.

### Lift Pack Parity Audit

`src/shared/python/lifting/pack_audit/` loads the OpenSim, MuJoCo, Drake and Pinocchio lift model packs behind one `EngineAdapter` (canonical frame, FK, CoM, closure), and reduces the receipt to tables and gap rules (`analysis.py`, `gaps.py`, `report.py`). Reuse it for same-input lift parity (LIFT-2 onward) instead of writing another per-engine loader. Entry point: `scripts/lifting/run_pack_parity_baseline.py`; record: `docs/development/lifting/PACK_PARITY_BASELINE.md`.

`src/shared/python/lifting/barbell_bushing.py` (`BarbellBushingPlant`, `Barbell`) wraps any same-input `VectorPlant` with a rigid barbell held at both hands by the OSV-7 grip bushing (shared law, stiffness and modal damping design), coupled two-way through each engine's own kinematics; `BushingSample.grip_analysis()` gives the GCV-7 per-hand reduction. `barbell_runs.py` holds a pose, builds a loaded bundle and measures cross-engine parity. Record: `docs/development/lifting/BARBELL_BUSHING.md` (LIFT-4, #11744).

## Native OpenSim Marker Geometry

`tour_matching/native_marker_geometry.py` supplies explicit native body-attached
frame poses and station positions for `OpensimMatchingPlant` and existing shared
calibration/trajectory IK. It validates actual native assembly and all source
coordinate ranges; it does not supply dynamics or grip closure. Reuse the existing
`full_body_ik.solve_full_body_ik_trajectory` optional finite `coordinate_bounds`
for bounded TRF. See canonical chapter26 and #11903; do not reintroduce metadata
placeholders or revive the retired OpenSim IK backend.

## Optical Club Registration

`src/shared/python/motion_matching/cluster_observations.py` validates the two measured marker triangles and fits each with the existing cluster pose solver. Both reports use the same observed clock, shared reference and independent missing-data masks (#17655, #17660).

## Segmental Spine

Epic #12735. Conventions: [ADR-0055](../../adr/0055-segmental-spine-kinematics-and-loads.md)
(ISB X anterior, Y cranial, Z right; per-level ZXY; loads on the superior body
by the inferior body in the inferior frame, compression `+F_y`). Manual chapter
`manuals/upstreamdrift/chapters/66-segmental-spine.qmd` (continued in
`68-segmental-spine-loads-and-studies.qmd`); research reference
`docs/research/segmental_spine/segmental_spine.tex`; user guide and study CLI in
[`docs/research/segmental_spine/README.md`](../../research/segmental_spine/README.md#how-to-run-a-study).
Couplers prescribe kinematics only. Every result is scientifically unqualified.

Engine-independent contract, `src/shared/python/spine/`:

- `levels` — `SpinalLevel` (17 levels L5-S1 to T1-T2, caudal first), `SpinalRegion`, `levels_between`, `parse_level`.
- `segmental` — `LevelTransform` (`T_i = T_i0 · T(R_ZXY(θ), d)`), `SegmentalPose.compose` (caudal first, angles never add), `SegmentalKinematicsSeries` with `distribution_source`.
- `loads` — `LoadObservable`, `SpinalLoadSeries` (ADR-0055 sign contract, provenance, body-weight normalisation, peaks), `from_wrench_in_frame`, `SpinalAxialLoadProvider` (tension `= -F_y`).
- `coupling` — linear, state-dependent and polynomial `CouplingLaw`s, `from_joint_coupling` (MyoFullBody adapter), `restrict_to_levels`, `regional_fraction`, `level_rotations`.
- `coupling_data` — cited laws from `src/config/spine_coupling_laws.json` (`bruno2015_regional`, `fujii2007_lumbar`, `uniform_reference`; pending laws refuse to build).
- `distribution` — geodesic least-squares distribution of a pelvis-to-terminal rotation over levels with analytic Jacobian, residual and observability report; law never altered.
- `golf_terms` — versioned golf-term registry (`evaluate`, JCS X-factor, lateral flexion, extension, legacy ids) and path-dependent `segmental_contributions`.
- `context_bands` — Hosea 1990 and Lim 2012 golf load bands beside model peaks; `is_acceptance` is always false.
- `fidelity` — `compare_published`: per-task absolute error of reproduced against published model outputs under a tolerance declared before the run; missing inputs are `UNQUALIFIED`, and correlation never decides a status.
- `movement_variants` — rotation-space perturbations of the pelvis-to-thorax series through one golf term (five shipped variants, seeded parameter sampling).
- `viz_data` — pure-data angle-contribution stack and load heatmap with `to_tension_positive`; `plots` — Agg-only static figures titled with the scientific status.

OpenSim engine layer, `src/engines/physics_engines/opensim/python/spine/` (import OpenSim lazily):

- `assets` — SHA-256 admission of owner-supplied SimTK spine models against `src/config/spine_model_assets.json`.
- `fixture_model` — invented synthetic segmental OpenSim fixture (no SimTK data); `fixture_coupling` — fixture couplers, massless driver and lumped trunk muscles.
- `inventory` — native level inventory, neutral offsets and ISB axis check against `src/config/spine_model_level_maps.json`.
- `coupler_extraction` — reads a model's `CoordinateCouplerConstraint`s into a `CouplingLaw`.
- `golf_input` — reads a matched `golf_humanoid` swing into the pelvis-to-thorax rotation (`GolfTrunkInput`, SLERP `resample`).
- `drive` — distributes the golf trunk rotation over a segmental model's levels and exports a `.mot`; `read_kinematics` — the inverse, `.mot`/IK table to `SegmentalKinematicsSeries`.
- `inverse_dynamics` — per-level generalized effort and pelvis residual budget (couplers and muscles off).
- `static_optimization` — trunk static optimisation, cost exponent 2 or 3, declared reserves and flags.
- `joint_reactions` — per-level joint reaction with static-optimisation muscle forces.
- `study` — hash-pinned `SpineStudyRequest` to `SpineStudyReceipt` CLI; `study_stages` (stage runner) and `study_receipt` (frozen deterministic receipt records).
- `study_aggregation` — per-level peak and impulse tables from verified `pass` receipts, variant comparison.
- `variant_inputs` — movement variants as golf trunk inputs and model coordinate range checks.
- `distribution_sensitivity` — one request per shipped law, spread and robust/sensitive report, CLI.
- `cross_model_comparison` — pairwise lumbar deltas between model arms from `pass` receipts, attributed only when one factor differs.

Shared beside the spine packages:

- `src/engines/physics_engines/opensim/python/static_opt_core.py` — model-independent static-optimisation numerics shared by the leg and trunk solvers.
- `src/shared/python/injury/spinal_load_providers.py` — `SpinalLoadProvider` seam: labelled `heuristic_v1` screening provider and pass-through `ModelSpinalLoadProvider` (heuristic risk bands never applied to model loads).

## Club Rotation Components

`src/shared/python/motion_matching/club_rotation.py` resolves measured angular velocities around and across the moving centroid line. The same package provides `club_rotation_report.py` and `club_rotation_view.html` for a standalone C3D report, sample pins, CSV and print (#17660). See `docs/motion_capture/club_rotation.md`.

## Vertical Force Plates

`src/shared/python/force_plates/` (epic #13061, OF-01 #13065) holds engine-neutral contracts for vertical-only two-plate force data, such as the open-fp plates. Calculation reference: `docs/research/force_plate_contract/force_plate_contract.tex`.

- `VerticalPlateTrial` stores per-foot normal load, per-foot and net centre of pressure in the stance frame (metres) and handedness. It also carries force events, the declared sensing-plane depth, `PlateProvenance` and a declared `PlateUncertainty` with no defaults. It checks the source rules on construction: CoP is NaN exactly below threshold, and the net CoP equals `loaded_net_cop`.
- `PlatePlacement` is the ground-aligned (yaw-only) stance-to-world transform. It rejects tilt and reflection. `placement_for_target(handedness, TargetFrame, origin_m=...)` (OF-03 #13083) derives it from a model's declared target frame: the stance target (`-x` for RH, `+x` for LH) is turned onto `target_dir` by a proper yaw, a handedness mismatch is refused rather than mirrored, and the result records the frame id.
- `to_ground_reaction_series` returns an `ObservedGroundReaction`: a `GroundReactionSeries` whose unobserved shear, free moment and centre-of-mass terms are NaN, never zero, plus the observability record.
- Device readers live in subpackages and depend on this package, never the reverse. open-fp is AGPL-3.0, so it is read only through its files and network API, never imported or copied (`tests/unit/force_plates/test_package_boundaries.py`).
- `open_fp_format` (OF-02 #13066) reads the documented open-fp swing files into a `VerticalPlateTrial`: `read_swing` (`<id>.json` + `<id>.npz`), `read_swing_csv` and `list_swings`. It fails closed (exact key sets, size caps, no symlinks or pickles, strict JSON, `lead_pct` cross-check) and converts CoP from mm to m. Uncertainty, sensing depth and capacity come from the required `PlateDeclarations`; trials are recorded as unqualified.
- `open_fp_format.OpenFpClient` (OF-06 #13085) is the read-only LAN client of the open-fp API: it issues only `GET /api/swings` and `GET /api/swings/{id}`, caps response bytes, and validates through the same builder as the file reader. The server rounds its JSON (t 1e-4 s, forces and CoP 0.1, `lead_pct` 0.01), so the trial uncertainty is widened by `widen_for_http_rounding` and `HTTP_TIME_QUANTUM_S` is exported for clock-skew budgets. Provenance is `open-fp-http-json` with the body SHA-256.
- `open_fp_format.LiveBridge` (OF-09 #13088) is the optional, receive-only relay of the board's 30 Hz Socket.IO `live` feed to realtime IPC channel `force_plate/open_fp/live` (high-frequency, `ws` transport, owner `ground_reaction_plots`). It validates each batch strictly (exact keys, equal-length finite series, increasing times, non-negative loads, CoP present exactly at or above the 20 N threshold with half-quantum rounding slack), converts mm to m, drops malformed batches with a logged reason and a `malformed` count, and drops the oldest queued batch on overflow (`dropped`). It never emits to the board; messages are marked `qualified: false`. Needs the `force-plate-live` extra (`python-socketio`, imported lazily); reconnects use capped exponential backoff (`backoff_delays`).
- `PlateTimeAlignment` maps plate-clock time to model time (`model = trial + offset_s`) with a common-mode `sigma_offset_s`, and `validates()` is false for the model a cross-correlation alignment was derived from. `reading_at(PlacedTrial, model_time_s, alignment, ReadingOptions)` returns a `PlateReading`: per-foot interpolated load and sensing-plane CoP, each with an effective sigma that adds the measurement sigma, a timing-skew term and a linear-interpolation bias _estimate_ (`bias / coverage`). The estimate is not a bound: it assumes the signal is band-limited well below the sample rate and misses under-sampled impact transients, which callers must exclude or bound separately. It refuses extrapolation, snaps clock rounding onto samples, carries CoP uncertainty to world axes, and returns `None` for a CoP unloaded at either bracketing sample (OF-05 #13069; reference `docs/research/force_plate_readings/force_plate_readings.tex`).
- The null-space side lives in `src/shared/python/loop_nullspace/`. `GroundObservation.from_vertical_plates` (OF-11 #13067) turns per-foot plate readings into exact load and CoP-moment rows about the sensing plane. `plate_provider.PlateObservationProvider` and `plate_screen.plate_consistency` (OF-12 #13070) feed them to the facade and screen a candidate across a swing with family-wise error control and a profiled clock offset.
- `force_event_markers(trial, alignment=None)` publishes plate events as `force.<name>` times (events without a time are omitted, never zero; model clock when an alignment is given via `PlateTimeAlignment.model_time`). `merge_event_markers(model_events, force_events)` refuses an unprefixed force key, a prefixed model key, any collision and non-finite times, so force events sit beside address/top/impact/finish without being mapped onto them (`max_trail` is not `top`). `impact_anchor(trial)` returns the sourced `impact` time or `None`; the shot/manual distinction is not retained, so callers declare the alignment kind (OF-04 #13084).
- `measured_overlay(placed, alignment, times_s, options)` and `overlay_on_series` (`force_plates/overlay.py`, OF-07 #13087) read a placed plate trial at the model times and attach `measured_<foot>_force_n` (shear `None`, load in `z`), `measured_<foot>_force_sigma_n` (that load's random 1-sigma, `FootSample.load_sigma_random_n`; the band-equivalent `sigma_load_n` is not a 1-sigma and is never plotted as one) `measured_<foot>_cop_m` and `measured_<foot>_cop_sigma_m` (the CoP's random 1-sigma: `x`/`y` per world axis from `FootSample.cop_sigma_random_xy_m`, `z` the worse axis `cop_sigma_random_m`) and `measured_<foot>_cop_cov_m2` (its exact random covariance in world axes, `FootSample.cop_cov_random_xy_m2` = `R_xy diag(stance var) R_xy^T`: `x` var_x, `y` var_y, `z` cov_xy) traces, `force.*` events, `measured_qualified`, `observability` and `measured_uncertainty_source` to a `GroundReactionPlotSeries`; uncovered frames are `None`, never extrapolated. `open_fp_format.overlay_swing_file` is the one file-to-overlay entry used by the PyQt tile (`load_plate_trial`) and `POST /api/analysis/ground-reaction/plate-overlay` (trial path relative to `UPSTREAMDRIFT_PLATE_TRIAL_ROOT`, symlinks refused); both surfaces show "Unqualified measurement" when `measured_qualified` is false, both shade the measured load by its 1-sigma band and ring at most `MAX_COP_MARKERS` sampled measured CoP points by their 1-sigma covariance ellipse, tilted with the plate (geometry in `plotting/renderers/_cop_ellipse.py`, mirrored by `covarianceEllipse`/`svgEllipse` in `groundReactionUncertainty.ts`), with a caption naming the declared uncertainty source.
- `open_fp_format.declared_import` (`DeclaredPlate.to_declarations()`, `DeclaredStance.to_placement(frame_label=...)`, `DeclaredReading.to_options(coverage)`, OF-07 follow-up #13087) turns plain declared plate facts, a stance origin, handedness and target line, and the channel timing skew with its CoP skew relation (`COP_SKEW_CHOICES`: `unknown`, `independent`, `common`; only `independent` sets `ReadingOptions.cop_skew_independent`) into `PlateDeclarations`, a `TargetedPlacement` and `ReadingOptions`. The plate-overlay API and the ground reaction tile's Plate Trial Declarations dialog (`ground_reaction_plots/plate_import_form.py`, physical facts required and never defaulted) both build through it.
- `compare_vertical(model_series, PlacedTrial, alignment, ComparisonOptions)` (OF-08 #13086) reports per-foot load and sensing-plane CoP residuals in sigma units (the model CoP is projected by `c - h F_t/F_z` first) and the lead-fraction 0.5 crossing with its uncertainty. A delta within `k sigma` is reported as unresolved, results stay labelled unqualified until OF-HW, and validation against a self-derived alignment is refused.

## Putting Analytics

`src/shared/python/putting_analytics/` (epic #14168) is the physics-agnostic decision layer for putting. Ball physics comes in through the `PuttOutcomeModel` protocol (`simulate(distance_ft, action, n, seed) -> PuttOutcomes`); it never imports `putting_dynamics` (#14141).

- `expected_putts.solve_expected_putts` and `optimize.optimal_expected_putts` give a player's own expected-putts curve E(d) by solving `(I - M) E = 1` exactly over every leave sample (no mean-leave Jensen bias); the second also returns the best `PuttAction` (aim, pace) per distance by policy iteration.
- `optimize.evaluate_actions` scores candidates on common random numbers with standard errors; `best_action(..., "sg" | "must_make")` picks fewest expected strokes or highest make rate. `strokes_gained(d, outcomes, player, tour)` returns `sg_player` (against the player's own E(d), 0 for their best action) and `sg_tour` (against a reference field), each using one curve for both start and leave.

## Grip Modelling (GripSpec, Procedural Builder, Contact and Preview)

Epic #15122 (HRG-GB) is spread over several packages. Find the layer you need here before adding a module. Physics attachment status per engine is in `docs/development/full_body_models/HANDS_AUDIT.md`; the decision record is `docs/adr/0057-hrg-hx5-articulated-hand-option.md`.

Authoring contract, `src/shared/python/grip_spec/` (GB-1 #15123, engine-free):

- `types.GripSpec` / `HandGripSpec` / `HandSize` are the versioned per-hand spec. `GripSpec.to_grip_pose()` (`projection`) projects onto the legacy `model_appearance.grip_pose.GripPose`, which existing consumers still read.
- `defaults` holds the named geometry defaults. Force and contact numbers never sit on the spec: they come from `providers` (`GripForceProvider`, `ContactParameterProvider` and their registries). `tests/unit/grip_spec/test_grip_spec_literals_guard.py` blocks literal force values.
- `shaft_roll` (GB-1b #15138), `landmarks`, `overlap` presets and `wrist_set` (#16113) cover roll about the shaft, stature-normalised landmarks and the wrist-set prior. `serialization` gives canonical JSON plus a SHA-256; `config` loads CLI and config overrides.

Procedural build, `src/shared/python/grip_build/` (GB-2 #15124 and GB-3 #15125, engine-free and deterministic):

- `builder.FlatHandCurlBuilder` / `build_grip` curl the lead fingers to contact in `finger_order`. `full_builder` and `stages_gb3` add the palm wrap, the thumbs (`thumb`) and the trail-hand link.
- `hand_chain`, `club_sdf` (tapered grip SDF), `geometry` and `contact_protocol` are the kinematics and distance models. `registry` makes builders and contact models swappable by name.
- `receipt` holds the versioned `BuildReceipt` and `BuildStatus`. `goldens` checks against `docs/development/full_body_models/evidence/grip_builder/grip_builder_goldens.json`.
- `src/shared/python/grip_contact/hand_chain.py` (#16296) is a second, standalone lead-hand curl-to-contact chain with its own `hc-0.1.0` receipt. See the 2026-12-06 entry in `docs/operations/cartographer-suggestions.md` before extending either chain.

Preview: `src/tools/grip_build_preview/` (GB-4 #15126) is a headless CLI (`python3 -m src.tools.grip_build_preview`, not a launcher tile). It turns builder output into frames (`stage_timeline`, `frame_plan`, `render`) and writes GIF, MP4 or stills (`export`). For static mesh previews use `model_appearance.grip_preview_matplotlib`.

Contact, margin and grip loss, `src/shared/python/grip_contact/`:

- `contact_topology` holds the one canonical `GripStyle` (overlap, interlock, ten-finger) and its sites and pairs. `pad_layout`, `pad_contact`, `pair_contact` and `palm_thumb_pad` are the pad laws. `bushing_law` is the engine-agnostic bushing used by MuJoCo and Pinocchio. `interface` and `parameters` describe the hand–club interface.
- `grip_geometry` is the one source of club grip sizes. `grip_force_limit` holds the per-hand `grip_force_limit_n` (HX4), and `friction_band` the cited friction regimes.
- `grip_margin` and `grip_margin_swing` give the Coulomb margin over a swing. GB-5b (#15128) is the offline slip and release predictor: `grip_loss_loads` → `grip_loss_state` (hysteretic breakaway) → `grip_loss_evaluator`, configured by `grip_loss_config`.
- `capability_inventory` (data in `src/config/grip_capability_inventory.json`) and `binding` connect each engine's hand-bearing models to the topology.
- `src/shared/python/grip_control/` (GB-7 #15131) is the pluggable per-finger clamp controller: `FingerClampController` protocol, name registry (`constant_squeeze`, `pd_closure`, `impedance`, `mujoco_pd`), and provider-resolved per-segment force limits (default `"unlimited"`). See `docs/development/grip_clamp_controller.md`.

Visual hands, `src/shared/python/model_appearance/`: `grip_pose` (legacy pose), `grip_hand_mesh` and `grip_hands` (the analytic curled capsule hand), and `hand_backends/` (registry of capsule, skinned human, Shadow and MyoHand backends, with their own contact and finger solvers such as `contact_solver` and `procedural_finger_solve`). Grip roll convention: `motion_matching.grip_roll`, enforced by `grip_roll_guard` (`src/config/grip_roll_guard.json`). Fitted grip from capture: `motion_matching.grip_fit`, `grip_fit_modes` and `grip_contract`.

Engine side, MuJoCo first (`src/engines/physics_engines/mujoco/python/`): `grip_efc` (weld wrench), `grip_bushing`, `grip_contact_sim`, `grip_hold_calibration` (μ_crit), and the `grip_lab_adapter` Shadow and Allegro fixture (not a qualified golfer). No non-weld swing clamp (GB-6 #15129) exists on `main` yet; the per-finger clamp controller (GB-7 #15131) ships in `grip_control/` with a MuJoCo reference implementation, and the weld stays the default everywhere.

## Motion Datasets (Canonical Swing Schema and `ud-swing` Inspector)

`src/shared/python/motion_datasets/` is the SI Z-up interchange layer for the MultiSenseGolf (#16344) and NYCU GolfPose (#16430) integrations. `canonical.CanonicalSwingTrajectory` (schema `canonical_swing_v1`) is the one canonical form: metres, seconds, radians, newtons and kilograms in a right-handed Z-up world frame, with strict stream shapes, finite samples, strictly increasing time bases, ordered swing landmarks inside the recorded span, and gravity pinned to -Z at 9.80665 m/s^2. Native sources convert explicitly through `frame_to_z_up_rh`, `length_to_metres`, `angle_to_radians` and `force_to_newtons` -- nothing is inferred. `canonical_json()` is sorted-key compact JSON and `canonical_sha256()` fingerprints it for regression pinning.

`inspect_html` renders a deterministic, dependency-free HTML inspector (inline CSS and SVG only, every interpolated value escaped, no network assets), and `cli` exposes it as the `ud-swing inspect` console script: validate a trajectory JSON, derive `MDS-I*`/`MDS-W*` findings, and write `<stem>.inspect.html` atomically. Raw dataset frames never enter the report; exit codes are 0 success, 1 input/schema error, 2 usage and 3 policy (`--fail-on`).

## Capture Evidence Integrity

`src/shared/python/evidence_integrity/` is the fail-closed gate for committed capture evidence (Top-25 Part C #24, panel `th_5bd525af6bbb`). `errors.CaptureEvidenceIntegrityError` is the base of the EVID rule subclasses (`EmptyCaptureError`, `EmptyFileDigestError`, `MachineLocalWaiverPathError`, `MissingCaptureEpochError`, `EpochZeroFallbackError`, `CaptureManifestSchemaError`). `validators` rejects 0-byte captures and boolean sizes, the empty-file SHA-256 (`e3b0c442...`, full or truncated prefix), machine-local or unanchored waiver paths, and serializes relative offsets only from an explicit timezone-aware epoch at or above `2000-01-01T00:00:00Z`; `relative_only` timelines carry no UTC strings at all. `schema` holds the frozen `capture_evidence_v1` records (`CaptureArtifactEvidenceV1`, `EvidenceWaiverEntryV1`, `CaptureTimelineRecordV1`, `EvidenceManifestV1`). `scripts/ci/validate_committed_evidence.py` scans `evidence/capture_evidence/` manifests and the evidence waiver registry, and exits non-zero on any violation.

## Two-Schema Angular-Speed and Energy-Transfer Reporting

`src/shared/python/biomechanics/two_schema_reporting.py` (#16739, panel `th_2bfb9bb4448c`) is the canonical ingress for peak-speed and transfer receipts, so a MuJoCo, Pinocchio or Drake report cannot quietly mix frames or mint energy. `validate_record` enforces both closed key sets: Schema A (`angular_speed_schema`) separates the inertial `z_up_rh` frame from the body-fixed `segment_local_rh` one and allows an `axis` only for `quantity` `signed_component`, Schema B (`energy_transfer_schema`) closes the target work-energy balance per record. `canonical_sha256` fingerprints a record with signed zero normalised, `verify_body_world_angular_frame_parity` and `absolute_norm_bounds` gate an SO(3) claim, `validate_energy_ledger` closes the source side across a chain (role precedence: a segment's own outgoing record carries its authoritative external work), and `assess_energy_transfer_claim` fails closed on kinematic peak ordering, which proves sequencing rather than transfer (#16735). Guarded offline by `tests/unit/biomechanics/test_two_schema_parity_16739.py`.

## Viewport Rendering Parity Contracts

`src/shared/python/rendering/` holds the DbC contracts the Graphics, Shapes & Rendering audit plan (#16692) puts in front of any headless-offscreen vs interactive viewport comparison. `rendering/geometry.py` is the canonical shared home for perspective-projection matrices (`perspective_projection`) and area-weighted vertex normals (`area_weighted_vertex_normals`); `playback.camera_perspective`, the `model_appearance` mesh helpers and the parity contracts all delegate there. `viewport_parity.CameraFrustumSpec` is the single frozen frustum record (pixel extent, vertical FOV, near/far planes with a bounded plane ratio) and derives `aspect`, `fov_x_rad` and an OpenGL-style `projection_matrix`; `verify_camera_frustum_parity` fails closed with relative tolerances on aspect, FOV, plane or matrix drift between the two capture paths. `sanitize_mesh_vertex_normals` returns unit, area-weighted float64 vertex normals, rejects non-finite geometry and gives degenerate (zero-area or isolated) vertices the deterministic fallback normal `(0.0, 0.0, 1.0)`. All violations raise `RenderingParityError`. Slice 2 (PBR factor clamping and the 5-keyframe gate) extends this package; until it lands, do not add a parallel parity helper elsewhere.

## Verification Runs Protocol

`src/shared/python/physics/verification_runs_protocol.py` (Panel `th_2bfb9bb4448c`, tracking #16735, queued runs #16738) defines engine-independent, pure-Python Design by Contract records and acceptance gates for MuJoCo verification Runs 2, 4, and 5: `NoiseFloorLock` (locked before sweep inspection, immutable `MappingProxyType` bounds, `N_rep >= 5`), `Run2TrialRecord` and `validate_run2_acceptance` (orthogonal plane/force-line offsets, finite friction utilization and scales, per-observable effect > `max(0.05*|Q_scale|, noise_floor)`), `Run4TransferRecord` and `validate_run4_acceptance` (<= 1% mechanical closure, damped dissipation strictly above noise floor vs ideal at or below noise floor, metabolic cost excluded from closure), and `Run5PairedRobustnessResult` / `validate_run5_paired_robustness` (>= 2 distinct finite positive cutoffs, signed FSP-normal >= 0.95 gate with `|omega|` context only and never a fallback).

## Flight and Rollout Unit Gate

`src/shared/python/core/contracts/flight_rollout_unit_gate.py` (#15443) is the fail-closed SI ↔ imperial boundary for flight and rollout results. `admit_si_flight_rollout` admits only `unit_system="SI"` mappings and returns a frozen float64 `SiFlightRolloutRecord` (club/ball speed, launch, back/side spin, carry, roll, total, smash factor); its envelope rejects booleans, non-finite values and un-converted imperial leaks (mph in m/s, degrees in radians, rpm in rad/s, totals past 450 m) and enforces `total = carry + roll` within 1e-9. `project_to_imperial_display` and `reconstruct_si_from_imperial_display` convert exactly (rtol 1e-12) with factors reused from `core.physics_constants`. Errors raise `DimensionalGateError` (a `ValueError`); checks survive `python -O`. Wiring the pipeline and exporters through it is a later slice; do not add a second conversion helper.
