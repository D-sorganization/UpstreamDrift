# Development Log — UpstreamDrift

State table for every feature in flight in this repository. Update entries
**in place**; never append dated sections. One entry per feature, from proposal
to ship. See the `development-logs` section of `AGENTS.md` for the binding rules
and `shared_scripts/development_log.py` for the validator.

- **Portfolio:** golf
- **WIP limit:** 8
- **Last audited:** 2026-09-12 by claude
- **Current metadata review:** Last verified commit identifiers below bind path inventory only to e68baeabde8ff639f846a167ca7703ace43bd0a9; no tests or native runs were performed. Full original row text before narrative condensation is retained in [the pre-compression snapshot](evidence/devlog_reconciliation_11935_20261011/DEVELOPMENT_LOG_PRE_COMPRESSION_20261011.md.snapshot). Prior verification wording and per-path Git blob identities are preserved in [the source metadata audit](evidence/devlog_reconciliation_11935_20261011/DEVELOPMENT_LOG_CURRENT_SOURCE_METADATA_AUDIT_e68_20261011.json).

## States

`proposed` → `in_progress` → `in_review` → `shipped`, with `parked` reachable
from any live state and `abandoned` from `parked`. `shipped` never returns to
`in_progress`; open a new entry instead.

## Active

### DL-#17543 · NeuralMotionRunner.Prepare Now Rejects Bool for the Int Hyperparameters Epochs and Batch_Size; Previously Isinstance(True, Int) Admitted Epochs=True and Silently Trained a Single Epoch (#17543).

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #17543
- **Branch:** feat/upstreamdrift-17543-live
- **PR:** #17544
- **Paths:** src/shared/python/training/runtime/adapters/neural_motion.py,tests/unit/training/test_neural_motion_runner_nm11.py
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`368c0175`; collated from changes/17543-neuralmotionrunner-prepare-now-rejects-b.md)
- **Summary:** NeuralMotionRunner.prepare now rejects bool for the int hyperparameters epochs and batch_size; previously isinstance(True, int) admitted epochs=True and silently trained a single epoch (#17543).
- **Next step:** Independent exact-head review by a non-Qwen lane; then arm via safe_arm_pr.py.

### DL-#17497 · Reject Oversized Elevation Grids and Unsafe Terrain Engine Inputs; Build Terrain Off the Event Loop

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #17497
- **Branch:** fix/repair17497terrain-postmerge-repair
- **PR:** #17526
- **Paths:** see #17526
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`fc5360b9`; collated from changes/17497-terrain-postmerge-repair.md)
- **Summary:** Reject oversized elevation grids and unsafe Terrain Engine inputs; build terrain off the event loop
- **Next step:** Independent non-Claude exact-head review and CI

### DL-#17485 · Restore Active Dev-Log Coverage for Claimed Issue #12769 Named by the Fleet Stagnation Digest

- **State:** in_progress
- **Owner:** muse-cli
- **Issue:** #17485
- **Branch:** feat/upstreamdrift-17485-live
- **PR:** #17490
- **Paths:** changes/12769-restore-active-dev-log-coverage-for-clai.md
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`181f02c8`; collated from changes/17485-restore-active-dev-log-coverage-for-clai.md)
- **Summary:** Restore active dev-log coverage for claimed issue #12769 named by the fleet stagnation digest
- **Next step:** Independent exact-head review, then merge queue; collate folds the #12769 fragment into DEVELOPMENT_LOG.md. #12690 keeps its shipped entry per terminal_transition rule

### DL-#17484 · Simulate MuJoCo Torque Rollout and Compare Reference Against Simulated Trajectory

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #17484
- **Branch:** feat/upstreamdrift-17484-live
- **PR:** #17487, #17525
- **Paths:** src/shared/python/motion_pipeline/matching/torque_mujoco.py,tests/unit/motion_pipeline/matching/test_torque_mujoco.py
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`d4a2ef3c`; collated from changes/17484-torque-only-motion-matching-pinocchio-in.md)
- **Summary:** Simulate MuJoCo torque rollout and compare reference against simulated trajectory
- **Next step:** Review and merge PR

### DL-#17412 · Propagate UnverifiedRW3SchemaError Through Orchestrator StageResult to HTTP 422 and Unify Source_Format Description With All Registered Adapters

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #17412
- **Branch:** fix/17412-api-cold-import-source-formats
- **PR:** #17433, #17422, #17414, #17432, #17423, #17513, #17454, #17545, #17542, #17473, #17475, #17431, #17415, #17430, #17428
- **Paths:** see #17433
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`ad54fab1`; collated from changes/17412-sink-registry-trc-writer.md)
- **Summary:** Propagate UnverifiedRW3SchemaError through orchestrator StageResult to HTTP 422 and unify source_format description with all registered adapters
- **Next step:** After #17416 merges, add ConversionProvenanceReport, dual-encoded C3D sink, and convert_mocap CLI atop motion_pipeline.sinks

### DL-#17362 · Guard FigureCanvasQTAgg and MplCanvas Against Mid-Draw Deletion During Qt Teardown.

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #17362
- **Branch:** fix/qt-canvas-teardown-flake
- **PR:** #17362
- **Paths:** see #17362
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`6f5f6432`; collated from changes/17362-guard-qt-canvas-mid-draw-deletion.md)
- **Summary:** Guard FigureCanvasQTAgg and MplCanvas against mid-draw deletion during Qt teardown.
- **Next step:** Independent exact-head review after Verify SPEC.md freshness passes.

### DL-#17354 · Gate 66 Real-Qt Test Modules Behind Optional-Collection Rules so Scheduled Heavy Integration Runs Stop Aborting With Collection Errors (#17354).

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #17354
- **Branch:** feat/upstreamdrift-17354-slice-12242259
- **PR:** #17364, #17382, #17385
- **Paths:** see #17364
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`e49b8597`; collated from changes/17354-scheduled-cause-attribution.md)
- **Summary:** Gate 66 real-Qt test modules behind optional-collection rules so scheduled Heavy Integration runs stop aborting with collection errors (#17354).
- **Next step:** Next scheduled runs (Heavy 2026-12-27, CI Standard 2026-12-28) verify whether the merged fixes clear both streaks; the weekly Heavy per-package ratchet still judges the shard union against full-suite floors (measured optimization 1.9% vs floor 49.9% on run 51513273497)

### DL-#17351 · Require Measurable Scapula Motion Before Accepting a Shoulder Skin Follow Sweep.

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #17351
- **Branch:** fix/17351-scapula-follow-motion
- **PR:** #17363
- **Paths:** see #17363
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`999d32cb`; collated from changes/17351-require-measurable-scapula-motion-before.md)
- **Summary:** Require measurable scapula motion before accepting a shoulder skin follow sweep.
- **Next step:** Independent exact-head review.

### DL-#17349 · Expose All Five Anatomical Trunk and Clavicle Masses in kg Under the Volume Audit Keys and Report Both Shoulders Individually.

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #17349
- **Branch:** feat/upstreamdrift-17349-slice-12242259
- **PR:** #17357
- **Paths:** see #17357
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`9e953bb8`; collated from changes/17349-shoulder-mass-audit.md)
- **Summary:** Expose all five anatomical trunk and clavicle masses in kg under the volume audit keys and report both shoulders individually.
- **Next step:** Wait for CI and merge.

### DL-#17332 · Headless Runner Registry for Contracted Tools: Fail-Closed Registration and Terminal Run Records (B6e Slice 1).

- **State:** in_review
- **Owner:** qwen
- **Issue:** #17332
- **Branch:** feat/upstreamdrift-17332-slice-12242313
- **PR:** #17378, #17495
- **Paths:** src/shared/python/tool_contract/runners.py
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`7ffbbe55`; collated from changes/17332-tool-contract-runs-api.md)
- **Summary:** Headless runner registry for contracted tools: fail-closed registration and terminal run records (B6e slice 1).
- **Next step:** Generic run routes and the perturbation runner land after #17330 merges.

### DL-#17307 · Resume Stored Web ChatPanel Sessions With Draft-Preserving Expired Fallback, Call_Id Tool Tracking, and Typed Host Context

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #17307
- **Branch:** feat/upstreamdrift-17307-slice-12242113
- **PR:** #17377, #17320
- **Paths:** see #17377
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`7038e818`; collated from changes/17307-web-chat-shows-tool-calls-with-their-res.md)
- **Summary:** Resume stored web ChatPanel sessions with draft-preserving expired fallback, call_id tool tracking, and typed host context
- **Next step:** Review and merge PR closing #17307

### DL-#17305 · AIAssistantPanel Attaches the Launcher Sidekick Action Service, Declares Its Actions on the Real Send Path and Runs the Tool Calls the Model Makes; Three Panel-Wiring Unit Tests Retired From the Gate Quarantine

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #17305
- **Branch:** feat/upstreamdrift-17305-slice-12242113
- **PR:** #17379, #17312
- **Paths:** see #17379
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`eb9f9605`; collated from changes/17305-launcher-sidekick-action-service-is-defa.md)
- **Summary:** AIAssistantPanel attaches the launcher Sidekick action service, declares its actions on the real send path and runs the tool calls the model makes; three panel-wiring unit tests retired from the gate quarantine
- **Next step:** Verify the bounded panel tool loop through independent review and CI.

### DL-#17136 · Recompute Warm-Start Telemetry Verdicts at Verification and Scale the Closure, Overflow and Interpolation Guards

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #17136
- **Branch:** lane/e2e-17136-warm-start-telemetry
- **PR:** #17138
- **Paths:** src/shared/python/impact_optimization/warm_start_telemetry_gate.py,tests/unit/impact_optimization/test_warm_start_telemetry_gate_17136.py
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`36b40835`; collated from changes/17136-warm-start-telemetry-verifier-recompute.md)
- **Summary:** Recompute warm-start telemetry verdicts at verification and scale the closure, overflow and interpolation guards
- **Next step:** Merge PR; D1 joint sealing lands separately in #17135.

### DL-#17132 · Add Read-Only Fleet Stagnation Digest Generator: Pure Snapshot->Digest Classifier With S1 Held-Claim Quietness (24 H Fleet-Rule), S2 Lease Heartbeat (Degrades to S1 When No Registry), S3 Idle-Capacity Conjunction, S4 Growing/Draining/Frozen Queue States, Optional S5 Quiet PRs; Deterministic Sorted Rendering, Unknown as First-Class State, Named Source_Errors; 22 Pinned Unit Tests.

- **State:** in_progress
- **Owner:** unassigned
- **Issue:** #17132
- **Branch:** feat/upstreamdrift-17132-slice-12231313
- **PR:** #17169, #17299, #17224
- **Paths:** src/shared/python/workspace/fleet_stagnation_digest.py,tests/unit/workspace/test_fleet_stagnation_digest_17132.py
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`fc28a51d`; collated from changes/17132-stagnation-digest-verifier.md)
- **Summary:** Add read-only fleet stagnation digest generator: pure snapshot->digest classifier with S1 held-claim quietness (24 h fleet-rule), S2 lease heartbeat (degrades to S1 when no registry), S3 idle-capacity conjunction, S4 growing/draining/frozen queue states, optional S5 quiet PRs; deterministic sorted rendering, unknown as first-class state, named source_errors; 22 pinned unit tests.
- **Next step:** Independent exact-head review, then arm via safe_arm_pr.py

### DL-#17131 · Test(Physics): Make Spatial Survivor-Guard Module Skip Cleanly When Src Package Import Fails on Uninitialized Worktrees

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #17131
- **Branch:** feat/upstreamdrift-17131-slice-12231344
- **PR:** #17247, #17233
- **Paths:** see #17247
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`f25b50d3`; collated from changes/17131-test-physics-pin-spatial-gate-public-s.md)
- **Summary:** test(physics): make spatial survivor-guard module skip cleanly when src package import fails on uninitialized worktrees
- **Next step:** Merge after #16900 lands; module skips on cold main (runtime absent) and executed 34 passed against staged #16900 runtime, normal and -O; per-guard neuters kill 6/2/6/2/4 tests

### DL-#17110 · Harden ZVCF Null-Space Solver Tolerances (Accept Zero ZVCF Target, Pinned Box) and Pin Guard/Validation Coverage

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #17110
- **Branch:** feat/upstreamdrift-17110-slice-12221917
- **PR:** #17137
- **Paths:** see #17137
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`27d8f121`; collated from changes/17110-pin-zvcf-null-space-validation-coverage.md)
- **Summary:** Harden ZVCF null-space solver tolerances (accept zero ZVCF target, pinned box) and pin guard/validation coverage
- **Next step:** CI green; merge after prerequisite ZVCF optimizer PR #16882

### DL-#17077 · Count Startup_Failure Runs as Failures and Repeated Run Ids Once in the Scheduled Failure Streak Watcher

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #17077
- **Branch:** feat/upstreamdrift-17077-slice-12220039
- **PR:** #17099, #17158, #17078, #17219, #17091
- **Paths:** see #17099
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`f8fb35a1`; collated from changes/17077-skip-real-engine-unit-tests-when-pydrake.md)
- **Summary:** Count startup_failure runs as failures and repeated run ids once in the scheduled failure streak watcher
- **Next step:** Review watcher fix

### DL-#17071 · MuJoCo Inverse Dynamics Uses the Caller's Qacc and External_Forces; Drake Drift/ZTCF Include Joint Damping and Spring Force Elements

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #17071
- **Branch:** agy-lane-17071/fix-17071-id-ztcf-zvcf
- **PR:** #17072
- **Paths:** src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/_id_core.py,src/engines/physics_engines/drake/python/drake_forces.py,src/engines/physics_engines/drake/python/drake_physics_engine.py,tests/unit/engines/mujoco/test_inverse_dynamics.py,tests/engines/drake/test_drake_drift_passive_forces.py,tests/fixtures/models/double_pendulum_damped.urdf,docs/adr/0062-canonical-zvcf-v2-affine-decomposition.md
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`515e7eef`; collated from changes/17071-fix-inverse-dynamics-and-drake-drift-pas.md)
- **Summary:** MuJoCo inverse dynamics uses the caller's qacc and external_forces; Drake drift/ZTCF include joint damping and spring force elements
- **Next step:** UD-Q-02 (gravity holding torque served as ZVCF across Drake/Pinocchio/MuJoCo) is not covered by this change and still needs its own PR

### DL-#17058 · WP-3 Publication Requires an Acquisition Receipt

- **State:** in_progress
- **Owner:** unassigned
- **Issue:** #17058
- **Branch:** lane-17058/acquisition-receipt
- **PR:** #17060
- **Paths:** src/motion_capture/reconstruct/acquisition_receipt.py,src/motion_capture/reconstruct/publication_projection.py,src/motion_capture/reconstruct/gated_triangulation.py,src/motion_capture/reconstruct/triangulation_confidence_gate.py,tests/motion_capture/reconstruct/test_acquisition_receipt_17058.py
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`5ee9704c`; collated from changes/17058-bind-publication-eligible-to-a-verifiabl.md)
- **Summary:** Bind publication_eligible to a verifiable acquisition/rig receipt and screen capture identifiers for restricted benchmark tokens
- **Next step:** Receipt now seals its own fields and the take detections; exact-head re-review

### DL-#17056 · Add the 14-Day Pip-Audit Waiver for CVE-2026-137940 (Transitive Pillow 13.0.0, No Fixed Release)

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #17056
- **Branch:** chore/17056-pip-audit-waiver-cve-2026-137940
- **PR:** #17057, #17387, #17213
- **Paths:** scripts/config/pip_audit_waivers.json,tests/unit/test_pip_audit_waiver_cve_2026_137940.py
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`45e50f4d`; collated from changes/17056-guard-the-pip-audit-waiver-expiry-evalua.md)
- **Summary:** Add the 14-day pip-audit waiver for CVE-2026-137940 (transitive pillow 13.0.0, no fixed release)
- **Next step:** Independent exact-head review.

### DL-#16988 · Bound Caller-Supplied Rtol/Atol_Kgm2 at the Opensim Inertia Verifier Entry Point so an Oversized Tolerance Cannot Bless a Forged Bundle

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16988
- **Branch:** fix/ud-16988-tolerance-clamp
- **PR:** #16998
- **Paths:** see #16998
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`fd1c9fba`; collated from changes/16988-bound-caller-supplied-rtol-atol-kgm2-at.md)
- **Summary:** Bound caller-supplied rtol/atol_kgm2 at the opensim inertia verifier entry point so an oversized tolerance cannot bless a forged bundle
- **Next step:** CI green; coordinator squash-merges to close #16988

### DL-#16982 · Accept Exact Triangle Equality for SPD Planar Laminae Within Tolerance

- **State:** in_review
- **Owner:** ud-16982-triangle-equality
- **Issue:** #16982
- **Branch:** feat/ud-16982-triangle-equality
- **PR:** #16992
- **Paths:** src/shared/python/motion_matching/opensim_inertia_gate.py,tests/unit/motion_matching/test_opensim_inertia_gate_13991.py
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`0d832b53`; collated from changes/16982-accept-spd-planar-lamina-inertia-tensors.md)
- **Summary:** Accept exact axisymmetric-planar and flat-plate (SPD planar lamina) inertia tensors by rejecting only triangle-inequality deficits beyond the numerical tolerance in the opensim inertia gate
- **Next step:** Merge this slice; symmetry tolerance remains with #16983

### DL-#16969 · Add Recomputed-Digest Forgery Verifier for RosterReplayReadinessReceiptV1 With Forged-Record Tests

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16969
- **Branch:** feat/upstreamdrift-16969-slice-12201816
- **PR:** #17142
- **Paths:** see #17142
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`c8b71736`; collated from changes/16969-add-recomputed-digest-forgery-verifier-f.md)
- **Summary:** Add recomputed-digest forgery verifier for RosterReplayReadinessReceiptV1 with forged-record tests
- **Next step:** Independent exact-head review, then arm via safe_arm_pr.py

### DL-#16965 · Reject String-Subclass Frame IDs in Target Deviation Ledger

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16965
- **Branch:** fix/16965-reject-str-subclass-frame-id
- **PR:** #16980
- **Paths:** src/shared/python/impact_optimization/_ledger_validation.py,tests/unit/impact_optimization/test_target_deviation_ledger_14559.py
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`f1de29bd`; collated from changes/16965-reject-str-subclass-frame-id-values-in-r.md)
- **Summary:** Reject str-subclass frame_id values in _require_frame_id so spoofed __eq__ cannot seal or verify a bogus target-deviation ledger frame
- **Next step:** Await external review and CI on PR

### DL-#16943 · Harden Stage2 Disposition Ledger

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16943
- **Branch:** feat/ud-16943-tdd-3062
- **PR:** #16952
- **Paths:** see #16952
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`f46e754c`; collated from changes/16943-harden-stage2-disposition-ledger.md)
- **Summary:** Harden stage2 disposition ledger
- **Next step:** CI and merge queue

### DL-#16942 · P1-1 Forged-Segment Recomputation, P1-2 Complex/Bool Rejection Coverage, P1-3 GrfCopContractError Consistency in Grf_Cop_Filtering

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16942
- **Branch:** feat/upstreamdrift-16942-slice-3063
- **PR:** #16949
- **Paths:** see #16949
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`c5224d84`; collated from changes/16942-p1-1-forged-segment-recomputation-p1-2-c.md)
- **Summary:** P1-1 forged-segment recomputation, P1-2 complex/bool rejection coverage, P1-3 GrfCopContractError consistency in grf_cop_filtering
- **Next step:** CI and merge queue

### DL-#16925 · Replace the Private Reusable PR Body Lint Call With a Vendored Base-Commit Caller That Reports One Typed Policy Result and Bounds Its Own Diagnostics

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16925
- **Branch:** feat/upstreamdrift-16925-slice-3044
- **PR:** #16960
- **Paths:** see #16960
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`ca279624`; collated from changes/16925-bump-pr-body-lint-reusable-pin-and-enabl.md)
- **Summary:** Replace the private reusable PR body lint call with a vendored base-commit caller that reports one typed policy result and bounds its own diagnostics
- **Next step:** The closes-link modules are vendored in this PR; after merge a real pull_request run must report typed verdicts (including a negative case) from the base tree before #16925 closes, and the owner-gated flip to required follows the measured baseline.

### DL-#15270 · Headless Palm-Wrap Receipt: Measures the Existing Palm Fold Against the 0.50 Median Thumb Wrap Bound and Records It, Failing Closed; Never a Qualification

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15270
- **Branch:** claude/15270-palm-wrap-receipt
- **PR:** #17018
- **Paths:** see #17018
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`a779e40c`; collated from changes/15270-headless-palm-wrap-receipt-measures-the.md)
- **Summary:** Headless palm-wrap receipt: measures the existing palm fold against the 0.50 median thumb wrap bound and records it, failing closed; never a qualification
- **Next step:** Owner panel: eight-view visual scoring and fold disposition

### DL-#15185 · Cap-Aware Grip Gap Measures: Segment, Facing/Open-Space and Bone Clearance Now Use the Butt-Capped Obstacle a Result Was Solved On

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15185
- **Branch:** feat/upstreamdrift-15185-slice-12231344
- **PR:** #17275, #17113, #17301, #17245, #17140, #17376, #17025, #17195, #17236
- **Paths:** see #17275
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`211d6ddd`; collated from changes/15185-the-grip-contact-measure-counts-the-butt.md)
- **Summary:** Cap-aware grip gap measures: segment, facing/open-space and bone clearance now use the butt-capped obstacle a result was solved on
- **Next step:** Flip grip.butt_cap after retuning the pair ratchets of #15278 to the capped pose

### DL-#13991 · Add Opensim_Inertia_Gate Mass-Inertia Scaling Consistency and Marker-Residual Gate With Failing-First Tests

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #13991
- **Branch:** feat/upstreamdrift-13991-slice-3119-muse
- **PR:** #16976, #16957
- **Paths:** see #16976
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`19e16b12`; collated from changes/13991-dbc-hardening-and-forged-record-verifier.md)
- **Summary:** Add opensim_inertia_gate mass-inertia scaling consistency and marker-residual gate with failing-first tests
- **Next step:** Independent non-Qwen exact-head PASS, then merge queue; #13991 remains open for remaining ADR-0060 slices

### DL-#13757 · Grip_Fit DbC Hardening and Neutral-Receipt Verifier

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #13757
- **Branch:** feat/upstreamdrift-13757-slice-3071
- **PR:** #16956
- **Paths:** src/shared/python/motion_matching/grip_fit.py,tests/unit/motion_matching/test_grip_fit_dbc_13757.py
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`5d7eebf7`; collated from changes/13757-grip-fit-dbc-hardening-and-neutral-recei.md)
- **Summary:** grip_fit DbC hardening and neutral-receipt verifier
- **Next step:** CI and merge queue; epic #13757 remains open for remaining HX follow-ons

### DL-#12769 · SPN-14a: Distribution Sensitivity Within One Model

- **State:** in_progress
- **Owner:** claim:gemini
- **Issue:** #12769
- **Branch:** claim:gemini
- **PR:** #17490, #17206
- **Paths:** see #12769
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`f20b40e6`; collated from changes/12769-spn-14a-quantify-17-level-os-9-thoracolu.md)
- **Summary:** Restore active dev-log coverage for claimed SPN-14a distribution-sensitivity issue (#17485 O6/I2)
- **Next step:** Gemini claim holder continues SPN-14a work and updates this entry at its next checkpoint

### DL-#16752 · The CI Engine Models Drake URDF Drift Gate Now Materialises the Pinned Tools Tree via Fetch-Pinned-Tools Instead of Relying on Leftover Submodule Content in a Reused Runner Workspace; Adds a Workflow-Contract Regression Test

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16752
- **Branch:** fix/16752-ci-engine-models-pinned-tools
- **PR:** #16753
- **Paths:** .github/workflows/ci-engine-models.yml,tests/ci/test_ci_infrastructure.py
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`0ae23692`; collated from changes/16752-ci-engine-models-pinned-tools.md)
- **Summary:** The CI Engine Models drake URDF drift gate now materialises the pinned Tools tree via fetch-pinned-tools instead of relying on leftover submodule content in a reused runner workspace; adds a workflow-contract regression test
- **Next step:** Independent exact-head review by a non-Qwen provider, then merge queue (not self-armed)

### DL-#16695 · Salvage Unique NaN/Inf Reduced-Mass and Zero-Approach Impulse Tests From Duplicate PR #16695 After #16691 Landed the COR DbC Fix for #16687 on Main

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16695
- **Branch:** ct-muse-ud16695-closeout
- **PR:** #16698
- **Paths:** see #16698
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`7086e7ae`; collated from changes/16695-salvage-unique-nan-inf-reduced-mass-and.md)
- **Summary:** Salvage unique NaN/inf reduced-mass and zero-approach impulse tests from duplicate PR #16695 after #16691 landed the COR DbC fix for #16687 on main
- **Next step:** Independent exact-head review; then close duplicate #16695

### DL-#16689 · RNEA DbC Invariants and Finite-Difference Parity Tests

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16689
- **Branch:** feat/rnea-dbc-fd-parity
- **PR:** #16690
- **Paths:** see #16690
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`563db96e`; collated from changes/16689-add-dbc-invariants-and-finite-difference.md)
- **Summary:** Add DbC invariants and finite-difference Lagrangian parity tests to RNEA so invalid models and non-finite state are rejected and multi-DOF torques match an independent reference.
- **Next step:** Open the PR, watch CI, and address review findings.

### DL-#16687 · Bound the Rigid-Body Clubhead-Ball COR Kernel With Design-by-Contract Preconditions (COR in [0, 1], Positive Reduced Normal Mass, Approaching Contact) and a Finite, Non-Negative Normal-Impulse Postcondition, With Failing-First Pytest Coverage.

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16687
- **Branch:** fix/impact-cor-dbc-bounds
- **PR:** #16691
- **Paths:** see #16691
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`64270ad6`; collated from changes/16687-impact-cor-dbc-bounds.md)
- **Summary:** Bound the rigid-body clubhead-ball COR kernel with Design-by-Contract preconditions (COR in [0, 1], positive reduced normal mass, approaching contact) and a finite, non-negative normal-impulse postcondition, with failing-first pytest coverage.
- **Next step:** Independent exact-head review

### DL-#16684 · Run the Divergence Inventory Check on Pull Requests

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16684
- **Branch:** fix/16684-divergence-inventory-pr-tier
- **PR:** #16700
- **Paths:** see #16700
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`bb7fabd3`; collated from changes/16684-run-the-committed-divergence-inventory-c.md)
- **Summary:** Run the committed divergence inventory check on pull_request as well as merge_group so PR authors see stale inventory before queue admission.
- **Next step:** Watch the PR-tier seam-drift-gate on this PR's own head.

### DL-#16671 · Pin Blade-Head Bounds Edge Contracts: Family Type Checks on Nominal/Validate, Blank Unit Rejection, Equal Limits, NaN Containment, Read-Only Registry, Round-Trip Validation.

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16671
- **Branch:** test/claude-sub-20261213-183402
- **PR:** #16699
- **Paths:** see #16699
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`ce32e9f8`; collated from changes/16671-blade-head-bounds-contract-tests.md)
- **Summary:** Pin blade-head bounds edge contracts: family type checks on nominal/validate, blank unit rejection, equal limits, NaN containment, read-only registry, round-trip validation.
- **Next step:** Independent exact-head review

### DL-#16604 · Downgrade Unsupported PRODUCTION-READY and Full Claims to Receipt-Backed States and Extend the Doc Truth Gate to Enforce Industrial-Readiness and Cross-Engine Receipt Parity.

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16604
- **Branch:** fix/16604-doc-claims
- **PR:** #16618, #16668
- **Paths:** see #16618
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`c3478913`; collated from changes/16604-enforce-repo-path-references-in-the-doc.md)
- **Summary:** Downgrade unsupported PRODUCTION-READY and Full claims to receipt-backed states and extend the doc truth gate to enforce industrial-readiness and cross-engine receipt parity.
- **Next step:** Open the PR to main and leave auto-merge off.

### DL-#16538 · Halve URDF Full Box Extents on MJCF Export so Golfer.Xml Carries True MJCF Half-Extents

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16538
- **Branch:** qwen-ud16538-tdd
- **PR:** #16651
- **Paths:** src/tools/model_converter/mjcf_exporter.py,src/engines/physics_engines/pinocchio/models/spec/golfer_canonical.yaml,src/engines/physics_engines/mujoco/models/generated/golfer.xml,src/config/engine_model_inventory.json,src/config/grip_bindings/mujoco_golfer.json,tests/unit/tools/model_converter
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`a2a498ab`; collated from changes/16538-halve-urdf-full-box-extents-on-mjcf-expo.md)
- **Summary:** Halve URDF full box extents on MJCF export so golfer.xml carries true MJCF half-extents
- **Next step:** Independent exact-head review by a non-Qwen provider; the author lane must not arm.

### DL-#16527 · Pin the Held Club-Swing Dataset Inventory so the Legal Hold Is Executable

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16527
- **Branch:** epic16527/rigor-slice
- **PR:** #16666, #16682, #16669
- **Paths:** see #16666
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`2dd551ea`; collated from changes/16527-spatial-inertia-dbc-guards.md)
- **Summary:** Pin the Held Club-Swing Dataset Inventory so the Legal Hold Is Executable
- **Next step:** Independent exact-head review, then merge queue (not self-armed)

### DL-#16383 · Add the Pyproject.Toml Side of the 16383 Rename-Prep Ledger: A Ruled-Surface Scanner Plus CI Gate That Inventories Every Package-Root Site in the Build, Packaging, Lint, Type and Test Configuration, Failing Closed on Any Surface or Value Shape That Has No Ruling.

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16383
- **Branch:** ogl-qwen/16383-config-root-refs
- **PR:** #16717, #16655, #17102
- **Paths:** see #16717
- **Started:** 2026-12-20
- **Last verified:** 2026-12-27 (`4926cde2`; collated from changes/16383-add-the-16383-package-root-migration-sca.md)
- **Summary:** Add the pyproject.toml side of the 16383 rename-prep ledger: a ruled-surface scanner plus CI gate that inventories every package-root site in the build, packaging, lint, type and test configuration, failing closed on any surface or value shape that has no ruling.
- **Next step:** Independent non-Codex exact-head review, then the apply and rollback writer slice inside the owner-opened post-v3.0-rc window

### DL-#16112 · Add the Amplitude-Thresholded Settled-Hold Chatter Gate for Unilateral Grip Contact

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16112
- **Branch:** feat/16112-procedural-grip
- **PR:** #16646, #16697
- **Paths:** src/shared/python/grip_contact/contact_acceptance.py,src/shared/python/grip_contact/__init__.py,tests/unit/grip_contact/test_contact_acceptance.py
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`4529507d`; collated from changes/16112-lead-hand-diagonal-curl.md)
- **Summary:** Add the amplitude-thresholded settled-hold chatter gate for unilateral grip contact
- **Next step:** Independent exact-head review of the PR-2 slice

### DL-#15837 · MuJoCo/Multi-Engine Best-Match Refinement: Engine-Qualified Tiger 2000 Candidates Only May Win

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15837
- **Branch:** ct-muse-ud15837/best-match-refinement
- **PR:** #16693, #16678
- **Paths:** see #16693
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`0ad6c619`; collated from changes/15837-pillar-1-tiger-2000-best-match-selection.md)
- **Summary:** MuJoCo/multi-engine best-match refinement: engine-qualified Tiger 2000 candidates only may win
- **Next step:** Independent exact-head review, then arm via safe_arm_pr.py; human held-out annotation freeze still gates any passed verdict

### DL-#15793 · Add the Track B Moco Tracking and Holdout Gate (Slice A6-2)

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15793
- **Branch:** claude/2332-15793-a6-2-moco-gate
- **PR:** #16795, #16870, #16899, #16810
- **Paths:** see #16795
- **Started:** 2026-12-20
- **Last verified:** 2026-12-27 (`363e0a49`; collated from changes/15793-add-track-b-rra-mass-and-residual-reconc.md)
- **Summary:** Add the Track B Moco tracking and holdout gate (slice A6-2)
- **Next step:** Merge the PR.

### DL-#15688 · Momentum and Energy Ledger Core: Fail-Closed Frame, Unit, and Conservation Contracts

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15688
- **Branch:** ud15688-ledger-tdd
- **PR:** #16656
- **Paths:** src/shared/python/physics/momentum_energy_ledger.py,tests/unit/analysis/test_momentum_energy_ledger_15688.py
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`4c690fa4`; collated from changes/15688-add-the-canonical-momentum-energy-ledger.md)
- **Summary:** Add the canonical momentum/energy ledger core with fail-closed frame, unit, and conservation residuals
- **Next step:** Independent exact-head review, then arm and merge; the author lane must not arm. Strict-JSON to_dict/from_dict roundtrip (TV-08) is deferred to a follow-up slice to keep this PR under the size gate

### DL-#15682 · Align Left-Handed Visual Club and Skinned Hands With the Mirrored-Spec Club-X Reflection (#15682)

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15682
- **Branch:** muse/15682-left-handed-physical-model
- **PR:** #16673, #16662
- **Paths:** see #16673
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`89bdb5d5`; collated from changes/15682-left-handed-current-model-revision.md)
- **Summary:** Align left-handed visual club and skinned hands with the mirrored-spec club-x reflection (#15682)
- **Next step:** Confirm the left-handed build's wrist placement against the skinned pair (#15682 acceptance xfail)

### DL-#15648 · Add Validated Golfer Backend Resolver and Strict Current-Model Guard to Golfer_Model_Versions; Route Hand/Body Consumers Through It

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15648
- **Branch:** muse/15648-pillar3-resolver
- **PR:** #16948, #16858
- **Paths:** see #16948
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`3348cd3d`; collated from changes/15648-model-explorer-demo-bundle-contract-gate.md)
- **Summary:** Add validated golfer backend resolver and strict current-model guard to golfer_model_versions; route hand/body consumers through it
- **Next step:** CI and review on PR

### DL-#15524 · Integration Test Chains Impact Audit, Playback Summary, Impact-Zone Window and Switchable Playback; the Playback Facade Now Exposes Media_Time_At.

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15524
- **Branch:** feat/15524-impact-zone-integration
- **PR:** #16758
- **Paths:** see #16758
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`ce43f330`; collated from changes/15524-integration-test-chains-impact-audit-pla.md)
- **Summary:** Integration test chains impact audit, playback summary, impact-zone window and switchable playback; the playback facade now exposes media_time_at.
- **Next step:** Open the PR and await exact-head review

### DL-#15329 · Add an Opt-In Smooth Wrist Weight Ramp to the Skinned Hand.

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15329
- **Branch:** feat/15329-trail-arch
- **PR:** #16592, #16820, #17163, #17019, #17043
- **Paths:** see #16592
- **Started:** 2026-12-20
- **Last verified:** 2026-12-27 (`0fc1d557`; collated from changes/15329-cuff-sections.md)
- **Summary:** Add an opt-in smooth wrist weight ramp to the skinned hand.
- **Next step:** Validate grip geometry and swing margins before promoting any seat.

### DL-#14756 · Add 6-Engine Cross-Engine Drift Ledger for Motion_Matching

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #14756
- **Branch:** agy-lane-3191/14756-cross-engine-drift-ledger
- **PR:** #16930, #16789, #16812
- **Paths:** see #16930
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`ec3c3574`; collated from changes/14756-optional-max-tolerance-pct-on-the-pointw.md)
- **Summary:** Add 6-engine cross-engine drift ledger for motion_matching
- **Next step:** Merge the PR.

### DL-#14563 · Animate a FlightSummary as an MP4 With the Impact Overlay, Reusing FrameSchedule and the Shared H.264 Mp4Writer, and Receipt the Off-Repo Video by SHA-256.

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #14563
- **Branch:** feat/14563-showpiece-video
- **PR:** #16706, #16860
- **Paths:** see #16706
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`79732a76`; collated from changes/14563-clubhead-face-so-3-frame-and-impact-laun.md)
- **Summary:** Animate a FlightSummary as an MP4 with the impact overlay, reusing FrameSchedule and the shared H.264 Mp4Writer, and receipt the off-repo video by SHA-256.
- **Next step:** Render the optimised showpiece swing once C5 (#14561) produces it.

### DL-#14556 · Harden ImpactTarget Pre-Coercion DbC Against Bool/Str/Overflow Measured and Target Values

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #14556
- **Branch:** feat/upstreamdrift-14556-slice-2921
- **PR:** #16940
- **Paths:** see #16940
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`561de5ef`; collated from changes/14556-harden-impacttarget-pre-coercion-dbc-aga.md)
- **Summary:** Harden ImpactTarget pre-coercion DbC against bool/str/overflow measured and target values
- **Next step:** CI and independent review; remaining SHOW-C children stay open

### DL-#12724 · NSX-95: Derive Campaign Implemented/Not-Evaluated Arms From CATALOGUE, Structured Not_Evaluated Export, DbC Against Available Campaigns Claiming Unevaluated Arms

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #12724
- **Branch:** feat/12724-nsx-strategy-report-slice
- **PR:** #16888, #16768, #17170, #17050
- **Paths:** see #16888
- **Started:** 2026-12-20
- **Last verified:** 2026-12-27 (`d0161a64`; collated from changes/12724-nsx-95-stability-verdicts-fail-closed-wh.md)
- **Summary:** NSX-95: derive campaign implemented/not-evaluated arms from CATALOGUE, structured not_evaluated export, DbC against available campaigns claiming unevaluated arms
- **Next step:** Owner spec-or-exempt ruling for S4,S6,S9,S11,S12 still blocked; do not arm this draft slice

### DL-#2894 · Remove the Placebo Pip Cache Restore From Unit-Test-Gate

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #2894
- **Branch:** ci/remove-placebo-pip-cache-unit-test-gate
- **PR:** #16520
- **Paths:** .github/workflows/ci-standard.yml,tests/ci/test_unit_gate_pip_cache.py
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`a6020867`; collated from changes/2894-remove-the-placebo-setup-python-pip-cach.md)
- **Summary:** Remove the placebo setup-python pip cache restore from unit-test-gate (Panel th_4a45cb84153f)
- **Next step:** Open the PR and merge after independent exact-head review.

### DL-#16632 · Fail-Closed Optimiser Input Contracts: ImpactTolerance and OptimiserConfig Reject Invalid Settings, Solve_Impact_Trajectory Rejects Non-Finite or Non-Increasing Inputs Before Rollout, the Trust-Region Optimiser Rejects an Unobservable Seed, and Impact_Optimization Exports the Acceptance Facade.

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16632
- **Branch:** fix/16632-optimiser-input-contracts
- **PR:** #16635
- **Paths:** src/shared/python/impact_optimization,tests/unit/impact_optimization
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`84dce3b1`; collated from changes/16632-optimiser-input-contracts.md)
- **Summary:** Fail-closed optimiser input contracts: ImpactTolerance and OptimiserConfig reject invalid settings, solve_impact_trajectory rejects non-finite or non-increasing inputs before rollout, the trust-region optimiser rejects an unobservable seed, and impact_optimization exports the acceptance facade.
- **Next step:** Independent exact-head review, then arm and merge

### DL-#16631 · Fail-Closed Weight-Provenance Audit and Swing-Window Trim for the Preview Seed

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16631
- **Branch:** fix/16631-weight-provenance-swing-window
- **PR:** #16636
- **Paths:** see #16636
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`f716b64c`; collated from changes/16631-fail-closed-weight-provenance-audit-and.md)
- **Summary:** Fail-closed weight-provenance audit and swing-window trim for the preview seed
- **Next step:** Wire the audited weights and trimmed seed into the browser quick-preview path

### DL-#16613 · Type Limiter.Limit With ParamSpec/TypeVar and Clear auth.py Type Debt Surfaced by the Touched-File Mypy Gate.

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16613
- **Branch:** fix/16613-limiter-typing
- **PR:** #16620, #16639
- **Paths:** see #16620
- **Started:** 2026-12-13
- **Last verified:** 2026-12-20 (`70331b81`; collated from changes/16613-mypy-error-count-ratchet.md)
- **Summary:** Type limiter.limit with ParamSpec/TypeVar and clear auth.py type debt surfaced by the touched-file mypy gate.
- **Next step:** Independent exact-head review, then merge queue (not self-armed)

### DL-#16612 · Quarantine Historical Inertia Constants and Define ADR-First de Leva Migration With Explicit Assembled-Model Baselines

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16612
- **Branch:** fix/16612-inertia-migration-plan
- **PR:** #16619
- **Paths:** see #16619
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`637fb385`; collated from changes/16612-quarantine-historical-inertia-constants.md)
- **Summary:** Quarantine historical inertia constants and define ADR-first de Leva migration with explicit assembled-model baselines
- **Next step:** Independent exact-head review; numerical migration remains under epic 16527

### DL-#16610 · Preserve the ImportError Cause and Missing Module Name in the MuJoCo Engine Loader; Enforce the Python 3.11-3.12 Preflight in Install.Sh and verify_installation.py; Promote PyYAML>=6.0.3 to Core Dependencies

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16610
- **Branch:** fix/16610-importerror-preflight
- **PR:** #16616
- **Paths:** see #16616
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`06e852df`; collated from changes/16610-preserve-the-importerror-cause-and-missi.md)
- **Summary:** Preserve the ImportError cause and missing module name in the MuJoCo engine loader; enforce the Python 3.11-3.12 preflight in install.sh and verify_installation.py; promote PyYAML>=6.0.3 to core dependencies
- **Next step:** Open PR targeting main and await exact-head review

### DL-#16605 · Resolve RScapInputX to One Elevation-Positive Sense Across the Sign Map, Wrist/Scapula ROM Label, Range Header, Address Norms and HRG Table; Add a Four-File Parity Test and a Compiled-Model FK Direction Check.

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16605
- **Branch:** fix/16605-rscap-sign-authority
- **PR:** #16626
- **Paths:** src/shared/python/motion_matching/wrist_scapula_rom.py,src/shared/python/motion_matching/range_of_motion.py,src/config/golf_address_joint_norms.json,tests/unit/motion_matching/test_issue_16605_rscap_sign_parity.py,docs/research/human_realistic_golfer/human_realistic_golfer.tex
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`84e25d72`; collated from changes/16605-resolve-rscapinputx-to-one-elevation-pos.md)
- **Summary:** Resolve RScapInputX to one elevation-positive sense across the sign map, wrist/scapula ROM label, range header, address norms and HRG table; add a four-file parity test and a compiled-model FK direction check.
- **Next step:** Run fleet gates on the PR; the R scapula range magnitude (-35..20 vs L -20..35) remains a separate ROM characterisation question.

### DL-#16596 · Harden ADR-0062 ZVCF Adapters: Pinocchio Identity-Actuation Check, SPD/Conditioning Mass Guards, Drake Zvbl Fail-Closed, OpenSim Force-Set Verification and Optional-SDK Skip Unification

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16596
- **Branch:** fix/16596-zvcf-hardening
- **PR:** #16598
- **Paths:** see #16598
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`76c3fc50`; collated from changes/16596-harden-adr-0062-zvcf-adapters-pinocchio.md)
- **Summary:** Harden ADR-0062 ZVCF adapters: Pinocchio identity-actuation check, SPD/conditioning mass guards, Drake zvbl fail-closed, OpenSim force-set verification and optional-SDK skip unification
- **Next step:** Post-merge audit findings AUD-16567-01..06 closed by PR

### DL-#16555 · Sim_Run Worker Runs Real Engine Physics and Fails Unsupported Engines

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16555
- **Branch:** fix/16555-sim-run-unsupported-engines
- **PR:** #16601
- **Paths:** see #16601
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`7a28073a`; collated from changes/16555-sim-run-worker-runs-real-engine-physics.md)
- **Summary:** sim_run worker runs real engine physics and fails unsupported engines
- **Next step:** Exact-head review, then arm via safe_arm_pr.py

### DL-#16551 · Route Every Advertised --Engine Flag (ENGINE_MODULES/WEB_ONLY_ENGINES Partition EngineType), Keep Feature_Registry --Json Parseable Under MUJOCO_GL=Egl, and Make API/MATLAB Availability Claims Runtime-Backed Probes.

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16551
- **Branch:** fix/16551-cli-engine-availability
- **PR:** #16597
- **Paths:** see #16597
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`88c192a5`; collated from changes/16551-route-every-advertised-engine-flag-engin.md)
- **Summary:** Route every advertised --engine flag (ENGINE_MODULES/WEB_ONLY_ENGINES partition EngineType), keep feature_registry --json parseable under MUJOCO_GL=egl, and make API/MATLAB availability claims runtime-backed probes.
- **Next step:** Open the PR and let review/CI run.

### DL-#16547 · Reject Visual-Only Contype=0 MJCF in Contact Runs; Report Driver Head Volume and Hull Protrusion

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16547
- **Branch:** fix/16547-contype0-contact
- **PR:** #16566
- **Paths:** see #16566
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`caed38bd`; collated from changes/16547-reject-visual-only-contype-0-mjcf-in-con.md)
- **Summary:** Reject visual-only contype=0 MJCF in contact runs; report driver head volume and hull protrusion
- **Next step:** Open non-draft PR; CI validates the contact guard and driver report

### DL-#16545 · Reconcile SpineInputX Lateral-Bend Capacity With Verified CIT-PAN-2025 (Left 71.3 Nm, Right 63.2 Nm); Document Nm Units, the 61-Man Seated Isometric MVC Population and Loading, Update the NSX-04 Status Counts to 60 Verified / 34 Unverified, and Add a Capacity Test.

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16545
- **Branch:** fix/16545-spineinputx-pan-citation
- **PR:** #16589
- **Paths:** src/config/loop_nullspace_registry.json,tests/unit/loop_nullspace/test_capacity.py,tests/unit/loop_nullspace/test_nsq04_verification_status_12553.py,docs/research/loop_nullspace/NSX-04_verification_status.md
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`3dff1dde`; collated from changes/16545-spineinputx-pan-citation.md)
- **Summary:** Reconcile SpineInputX lateral-bend capacity with verified CIT-PAN-2025 (left 71.3 Nm, right 63.2 Nm); document Nm units, the 61-man seated isometric MVC population and loading, update the NSX-04 status counts to 60 verified / 34 unverified, and add a capacity test.
- **Next step:** Independent exact-head review; reviewer arms the PR

### DL-#16544 · Preserve Missing Coordinates and Uncertainty Masks in Mocap Reconstruction; Split Observations_From_Views for Architecture Budget

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16544
- **Branch:** fix/mocap-16544
- **PR:** #16595
- **Paths:** see #16595
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`efdf5e77`; collated from changes/16544-preserve-missing-coordinates-and-uncerta.md)
- **Summary:** Preserve missing coordinates and uncertainty masks in mocap reconstruction; split observations_from_views for architecture budget
- **Next step:** Independent review and merge of PR #16595.

### DL-#16540 · Regenerate Golfer_Ik Shank Inertias and Add URDF Inertia Tensor Gate

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16540
- **Branch:** ogl-muse-ud-16540/urdf-shank-inertia-gate
- **PR:** #16564
- **Paths:** see #16564
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`250101cf`; collated from changes/16540-regenerate-golfer-ik-shank-inertias-and.md)
- **Summary:** Regenerate golfer_ik shank inertias and add URDF inertia tensor gate
- **Next step:** Merge PR 16564.

### DL-#16539 · Add Parameterized Assembled-Model CI Tests (9a Mass/Inertia, 9B Basis/Scapula, 9C Clubhead Manifest Normalization)

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16539
- **Branch:** muse/16539-assembled-model-ci
- **PR:** #16581
- **Paths:** tests/unit/engines/test_assembled_model_ci_16539.py,assets/club_heads/provenance.json,scripts/generate_club_head_assets.py,scripts/build_driver_head_460cc.py
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`a0c57d6c`; collated from changes/16539-add-parameterized-assembled-model-ci-tes.md)
- **Summary:** Add parameterized assembled-model CI tests (9a mass/inertia, 9b basis/scapula, 9c clubhead manifest normalization)
- **Next step:** Independent review and CI; do not self-arm from the author session.

### DL-#16535 · Remove Fake Pure-Python Fallback in Rust_Kernel/Ball_Simulator; Entry Points Raise RuntimeError Naming Maturin Rebuild When Rust Wheel Absent or Stale

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16535
- **Branch:** fix/16535-rust-kernel-fallback
- **PR:** #16578
- **Paths:** see #16578
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`e061ea6b`; collated from changes/16535-remove-fake-pure-python-fallback-in-rust.md)
- **Summary:** Remove fake pure-Python fallback in rust_kernel/ball_simulator; entry points raise RuntimeError naming maturin rebuild when Rust wheel absent or stale
- **Next step:** CI and review on PR; merge via safe_arm_pr after green

### DL-#16534 · Defer Optional H5py/Video/Analysis Imports so Engine Loaders Import Without the HDF5 Stack, and Only Advise Installing MuJoCo When Mujoco Itself Is Missing

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16534
- **Branch:** fix/16534-defer-optional-imports
- **PR:** #16558
- **Paths:** src/engines/loaders.py,src/shared/python/engine_core/base_physics_engine.py,src/shared/python/analysis/affine_drift_coupling.py,src/shared/python/motion_pipeline/sources/deeplabcut_adapter.py,src/shared/python/motion_matching/diagnostics/__init__.py,src/shared/python/motion_matching/loaders/_align.py,tests/unit/test_deferred_optional_imports.py
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`a21e4eb6`; collated from changes/16534-defer-optional-h5py-video-analysis-impor.md)
- **Summary:** Defer optional h5py/video/analysis imports so engine loaders import without the HDF5 stack, and only advise installing MuJoCo when mujoco itself is missing
- **Next step:** Review and merge the fix PR

### DL-#16533 · Fix Make Install to Install From the Checked-In Lock File and Make the Deprecated-Import Hygiene Guard AST-Based

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16533
- **Branch:** fix/16533-install-repo-hygiene
- **PR:** #16557
- **Paths:** Makefile,tests/unit/repo_hygiene/test_no_deprecated_imports.py
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`725b9ec1`; collated from changes/16533-fix-make-install-to-install-from-the-che.md)
- **Summary:** Fix make install to install from the checked-in lock file and make the deprecated-import hygiene guard AST-based
- **Next step:** Open the PR and address exact-head review

### DL-#16522 · Fix Trajopt_Drake Qd= to Qdot= and Forbid Extra Fields on JointStateFrame

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16522
- **Branch:** fix/16522-qdot-contract
- **PR:** #16524
- **Paths:** see #16524
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`da111682`; collated from changes/16522-fix-trajopt-drake-qd-to-qdot-and-forbid.md)
- **Summary:** fix trajopt_drake qd= to qdot= and forbid extra fields on JointStateFrame
- **Next step:** CI and independent review; do not self-arm

### DL-#16491 · Sync Removal of Retired Claude-3-* Defaults to Claude-Sonnet-4-5 Catalogue

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16491
- **Branch:** fix/16491-claude3-defaults
- **PR:** #16507
- **Paths:** see #16507
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`73745c43`; collated from changes/16491-sync-removal-of-retired-claude-3-default.md)
- **Summary:** Sync removal of retired claude-3-* defaults to claude-sonnet-4-5 catalogue
- **Next step:** CI and merge queue review

### DL-#16465 · Deterministic 1280X640 Social Preview PNG Generator From Checked-In LaTeX/Mathtext Source

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16465
- **Branch:** feat/16465-social-preview
- **PR:** #16473
- **Paths:** see #16473
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`1718633f`; collated from changes/16465-deterministic-1280x640-social-preview-pn.md)
- **Summary:** Deterministic 1280x640 social preview PNG generator from checked-in LaTeX/mathtext source
- **Next step:** Review and merge; upload generated PNG in GitHub Settings social preview

### DL-#16441 · Attribute Every Architecture-Budget Waiver to a Structured Tracking Issue and Pin the 2027-01-31 Cohort's Ledger Registration and Expiry Boundary

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16441
- **Branch:** chore/16441-architecture-budget-tracking
- **PR:** #16486, #16458, #16460
- **Paths:** see #16486
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`471c3c20`; collated from changes/16441-drop-a-stale-architecture-budget-excepti.md)
- **Summary:** Attribute every architecture-budget waiver to a structured tracking issue and pin the 2027-01-31 cohort's ledger registration and expiry boundary
- **Next step:** Merge the PR; clearing the remaining cohort rows continues through waiver PRs before 2027-01-31.

### DL-#16435 · Regenerate the V2 Divergence Inventory Base Header to the Live Vendor/Ud-Tools Pin C7cb0af68 and Compact Four Redundant Fragments so Main --Check Is Green

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16435
- **Branch:** fix/16435-divergence-inventory-tools-pin
- **PR:** #16436
- **Paths:** docs/shared_tools/divergence_inventory.v2.jsonl,docs/shared_tools/divergence_inventory.d
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`c57dddb2`; collated from changes/16435-repair-divergence-inventory-tools-pin.md)
- **Summary:** Regenerate the v2 divergence inventory base header to the live vendor/ud-tools pin c7cb0af68 and compact four redundant fragments so main --check is green
- **Next step:** Merge the PR; the post-merge Publish Divergence Inventory job verifies --check stays green.

### DL-#16390 · Add Club-Shaft 2-D Keypoint Tracking Core (Masked, Never Bridged) With Model_Scenario Provenance for the Keypoint-to-IK Pipeline

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16390
- **Branch:** feat/16390-keypoint-mocap
- **PR:** #16526, #16625, #16641, #16912, #16667, #16816, #16760, #16718, #16654, #16665, #16845, #16833, #16840, #16676, #16954, #17315, #17391, #17156, #17106, #17035
- **Paths:** see #16526
- **Started:** 2026-12-13
- **Last verified:** 2026-12-27 (`2495e5cc`; collated from changes/16390-wp3-gated-triangulation.md)
- **Summary:** Add club-shaft 2-D keypoint tracking core (masked, never bridged) with model_scenario provenance for the keypoint-to-IK pipeline
- **Next step:** Merge the PR, then feed gated joints into the WP-3 golfer IK adapter.

### DL-#16388 · Offline Forma + Trimesh Pipeline and Brand-Free Zero-Offset 460 Cc Driver Head Assets

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16388
- **Branch:** feat/ud16388-forma-driver
- **PR:** #16429
- **Paths:** scripts/cad/driver_head_460cc.forma,scripts/build_driver_head_460cc.py,tests/unit/model_appearance/test_driver_head_16388.py,assets/club_heads/driver-head-460cc.xml,assets/club_heads/driver-head-460cc.glb,assets/club_heads/provenance.json,docs/development/club_head_rendering/evidence/driver_head_460cc_qc
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`0608cb8f`; collated from changes/16388-forma-zero-offset-driver-head.md)
- **Summary:** Offline Forma + trimesh pipeline and brand-free zero-offset 460 cc driver head assets
- **Next step:** Review the five-angle MuJoCo and Three.js QC renders, then wire the head into the driver swing MJCF assembly.

### DL-#16387 · Stage Brand-Free 460 Cc Driver Candidates V2 and V3 for Owner Visual Review

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16387
- **Branch:** feat/ud16387-driver-460cc-v2-v3-staging
- **PR:** #16433, #16623, #16671, #16670, #16644
- **Paths:** assets/club_heads/candidates,tests/unit/assets/test_driver_460cc_candidates_16387.py
- **Started:** 2026-12-13
- **Last verified:** 2026-12-20 (`bf597890`; collated from changes/16387-stage-clean-room-sand-wedge-56-and-blade.md)
- **Summary:** Stage brand-free 460 cc driver candidates v2 and v3 for owner visual review
- **Next step:** Owner reviews both preview sheets; promote one head in a follow-up PR.

### DL-#16382 · Best-Match Model Features (GRF/CoP Glyphs, Shaft Deflection, Jump-to-Impact) Wired Into the Real Playback GUI

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16382
- **Branch:** claude/16382-best-match-real-gui
- **PR:** #16500, #16823, #17250, #16898
- **Paths:** see #16500
- **Started:** 2026-12-13
- **Last verified:** 2026-12-27 (`fe8eda18`; collated from changes/16382-startup-surfaces-fail-closed.md)
- **Summary:** Best-match model features (GRF/CoP glyphs, shaft deflection, jump-to-impact) wired into the real playback GUI
- **Next step:** Independent exact-head review of PR #16898

### DL-#16344 · Add MultiSenseGolf CC0 Shot-Outcome Adapter Importing Annotation Table Into Canonical SI Shots

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16344
- **Branch:** feat/16344-multisense-golf-adapter
- **PR:** #16446, #16452, #16509, #16640, #16674, #16652
- **Paths:** see #16446
- **Started:** 2026-12-13
- **Last verified:** 2026-12-20 (`6a81d987`; collated from changes/16344-reject-negative-and-unrepresentable-mult.md)
- **Summary:** Add MultiSenseGolf CC0 shot-outcome adapter importing annotation table into canonical SI shots
- **Next step:** Merge the PR.

### DL-#15829 · WP-3 Asset Governance: CC0/MIT SHA-256 Manifest, External Heavy-Asset Fetch, 512 KB Guard Under Ui/Assets

- **State:** in_progress
- **Owner:** unassigned
- **Issue:** #15829
- **Branch:** feat/15829-asset-governance
- **PR:** #16573, #16587, #16913, #16712, #17208, #17204, #17205, #17203, #17207
- **Paths:** see #16573
- **Started:** 2026-12-13
- **Last verified:** 2026-12-27 (`ef319e47`; collated from changes/15829-wp-8-shades-the-golfer-turf-and-clubs-wi.md)
- **Summary:** WP-3 asset governance: CC0/MIT SHA-256 manifest, external heavy-asset fetch, 512 KB guard under ui/assets
- **Next step:** independent exact-head review by a non-Qwen provider, then arm via safe_arm_pr.py

### DL-#15685 · Feedback-Tracked Kinetic Match (K1 Receipt + Tracked Bundle) Behind CLI, REST and MCP; Procedure Doc in Exporter README

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15685
- **Branch:** muse/15685-kinetic-match-ogl15685
- **PR:** #16574, #16584, #16787, #16892, #16909, #16924, #16773, #16663, #16808, #16866, #16686, #17193, #17173, #17155, #17039
- **Paths:** see #16574
- **Started:** 2026-12-13
- **Last verified:** 2026-12-27 (`fcbcd5ff`; collated from changes/15685-kinetic-match-tracked-receipts-bound-the.md)
- **Summary:** Feedback-tracked kinetic match (K1 receipt + tracked bundle) behind CLI, REST and MCP; procedure doc in exporter README
- **Next step:** K2 receipt and K4 null-space HUD note in a later PR

### DL-#14559 · SHOW-C3: The Spline_Trust_Region Backend Declares Its Facade and Fails Closed Instead of Reaching Scipy as an Unknown Method

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #14559
- **Branch:** feat/14559-show-c3-trust-region
- **PR:** #16590, #14687, #16832, #16714, #17108, #16927, #17458, #17171, #17424
- **Paths:** see #16590
- **Started:** 2026-12-13
- **Last verified:** 2026-12-27 (`650b1200`; collated from changes/14559-ztcf-zvcf-sensitivity-and-trust-region-p.md)
- **Summary:** SHOW-C3: the spline_trust_region backend declares its facade and fails closed instead of reaching scipy as an unknown method
- **Next step:** Merge the PR, then wire the envelope into the trust-region optimiser slice.

### DL-#16376 · Upgrade Quick-Xml 0.36 to 0.41 in Upstream-Urdf and Drop Its Two RustSec Waivers (Group 1 Of 3)

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16376
- **Branch:** claude/16376-quick-xml-0-41
- **PR:** #16392, #16396, #16398, #16401
- **Paths:** see #16392
- **Started:** 2026-12-08
- **Last verified:** 2026-12-08 (`8c5e61a8`; collated from changes/16376-bump-pyo3-to-0-29-and-numpy-to-0-29-to-c.md)
- **Summary:** Upgrade quick-xml 0.36 to 0.41 in upstream-urdf and drop its two RustSec waivers (Group 1 of 3)
- **Next step:** Review the PyO3 0.29 doc-comment refresh and merge.

### DL-#11161 — Capture Registry, Capture Export and Swing Comparison (Owner Swing vs Tour Average)

- **Next step:** Coordinate the separately tracked engine deliveries in #11165–#11169 and cross-engine comparison #11170; keep this parent active until its scoped acceptance is met.
- **PR:** not recorded in source
- **State:** in_review
- **Owner:** claude
- **Issue:** #11161
- **Branch:** `feat/capture-registry-11161`
- **Paths:** `data/capture_registry.json`, `src/motion_capture/capture_registry.py`, `src/motion_capture/capture_export.py`, `src/shared/python/swing_comparison/`, `src/shared/python/motion_matching/leaderboard.py`, `src/shared/python/motion_matching/pipeline/`
- **Started:** 2026-09-29
- **Last verified:** 2026-10-11 at e68baeabde8f (metadata/path inventory only; no tests or native runs; see evidence/devlog_reconciliation_11935_20261011/DEVELOPMENT_LOG_CURRENT_SOURCE_METADATA_AUDIT_e68_20261011.json)
- **Summary:** Capture-O parent coordinates a neutral capture registry/export and engine-independent swing comparison. Engine slices #11165 through #11169 and cross-engine comparison #11170 remain separately tracked.

### DL-#11421 · Dynamics-Informed Mocap Matching With ZTCF Prediction and Continuous Forward Replay

- **State:** in_progress
- **Owner:** antigravity
- **Issue:** #11421 (children #11422–#11430, #11434, #11435, #11437 closed; #11436 active)
- **PR:** #11436
- **Branch:** `feat/dime-11436-learned-initializers`
- **Paths:** `src/shared/python/estimation/dime_learned_initializers.py`, `src/shared/python/estimation/__init__.py`, `tests/unit/estimation/test_dime_learned_initializers.py`
- **Started:** 2026-10-04
- **Last verified:** 2026-10-11 at e68baeabde8f (metadata/path inventory only; no tests or native runs; see evidence/devlog_reconciliation_11935_20261011/DEVELOPMENT_LOG_CURRENT_SOURCE_METADATA_AUDIT_e68_20261011.json)
- **Summary:** Epic #11421: ZTCF drift prediction, kinematics-informed mocap matching, calibrated uncertainty weighting, uninterrupted forward simulation replay without frame-to-frame resetting.
- **Next step:** Create PR, verify CI Standard, squash-merge into origin/main.

### DL-#11313 · Necromatcher Video Export Force/Torque Layer

- **State:** in_review
- **Owner:** claude (Sonnet 5 CLI delegate)
- **Issue:** #11313; parent #11285
- **PR:** draft from `claude/issue-11313` (number on the PR; `Fixes #11313`)
- **Branch:** `claude/issue-11313`
- **Paths:** `src/shared/python/workspace/necromatcher_video_forces.py`, `src/shared/python/workspace/necromatcher_video.py`, `src/shared/python/workspace/necromatcher_video_worker.py`, `src/shared/python/workspace/necromatcher_video_jobs.py`, `src/api/routes/necromatcher.py`, `src/tools/necromatcher/video_dialog.py`, `ui/src/components/necromatcher/VideoExportControls.tsx`, `tests/unit/workspace/test_necromatcher_video_forces.py`
- **Started:** 2026-10-04
- **Last verified:** 2026-10-11 at e68baeabde8f (metadata/path inventory only; no tests or native runs; see evidence/devlog_reconciliation_11935_20261011/DEVELOPMENT_LOG_CURRENT_SOURCE_METADATA_AUDIT_e68_20261011.json)
- **Summary:** Off-by-default `force_layer {enabled, kinds, scale, segment_shading}` drawn through the shared FTO-8 renderer with the fit's camera; analytic v/a from the preserved spline (kinematic-only fits report the layer unavailable); legend states research-fit, not measured forces; manifest and per-frame receipts are deterministic.
- **Next step:** Frontier review of the draft PR, then rebase against paused draft #11359 (also edits `necromatcher_video.py`) before merge.

### DL-#11278 · COV-10 Model-Candidate Video Comparison

- **State:** in_progress
- **Owner:** claude
- **Issue:** #11278; parent #11268; blocked (real data) on #11165
- **PR:** not created (Refs #11278)
- **Branch:** `claude/issue-11278`
- **Paths:** `src/motion_capture/reference/model_candidate_source.py`, `tests/unit/motion_capture/test_cov10_model_candidate_source.py`, `docs/development/capture-o-video/procedure.md`
- **Started:** 2026-10-04
- **Last verified:** 2026-10-11 at e68baeabde8f (metadata/path inventory only; no tests or native runs; see evidence/devlog_reconciliation_11935_20261011/DEVELOPMENT_LOG_CURRENT_SOURCE_METADATA_AUDIT_e68_20261011.json)
- **Summary:** Python-only engine-generic path projecting any model candidate into video views and comparing it through the COV-7 L2 receipt; real Simscape evidence needs a stored `capture-O` candidate from #11165 and an R2025b host.
- **Next step:** After #11165 stores a candidate, run `compare_candidate_2d` on an R2025b host for every paired swing and record aggregate results on #11278.

### DL-#11268 · Capture-O Video Companion

- **State:** in_progress
- **Owner:** local
- **Issue:** #11268; children #11269–#11279; parent program #11161
- **PR:** #11502 (Closes #11271, Refs #11268)
- **Branch:** `feat/cov-3-protocol-decision-11271`
- **Paths:** `docs/development/capture-o-video/comparison-protocol.md`, `src/config/cov_comparison_profile.v1.json`, `src/config/cov_landmark_correspondence.json`, `tests/unit/motion_capture/test_cov3_protocol_and_correspondence.py`
- **Started:** 2026-10-04
- **Last verified:** 2026-10-11 at e68baeabde8f (metadata/path inventory only; no tests or native runs; see evidence/devlog_reconciliation_11935_20261011/DEVELOPMENT_LOG_CURRENT_SOURCE_METADATA_AUDIT_e68_20261011.json)
- **Summary:** Ratify comparison protocol L0-L3, frozen comparison profile, and landmark correspondence table.
- **Next step:** Merge PR for COV-3, complete Epic #11268.

- **PR:** #11499 (Closes #11272, #11274, #11275, #11276, #11277, #11279, Refs #11268)
- **Branch:** `feat/cov-benchmark-suite-11268`
- **Paths:** `src/motion_capture/reference/**`, `docs/development/capture-o-video/**`, `tests/unit/motion_capture/test_cov*`
- **Started:** 2026-10-04
- **Last verified:** 2026-10-11 at e68baeabde8f
- **Summary:** Complete implementation and verification of Capture-O Video benchmark suite spanning levels L0–L3, virtual camera projection, pairing confidence, marker-anchored subject scaling, 2D/3D residuals, and error budget reporting.
- **Next step:** Merge consolidated PR, close superseded individual draft PRs, and close Epic #11268.

- **PR:** #11416 (Closes #11270, Refs #11268)
- **Branch:** `feat/cov-2-register-sources-11270`
- **Started:** 2026-10-02
- **Last verified:** 2026-10-11 at e68baeabde8f
- **Summary:** Bring the owner's capture-session video album into the markerless, Necromatcher and engine-matching pipelines, compare against the `capture-O` marker capture at graded levels L0–L3, and publish a single-view reconstruction error budget. [Procedure](capture-o-video/procedure.md).
- **Next step:** Advance to COV-3 comparison protocol specification and level definitions (#11271).

- **PR:** #11413 (Closes #11269, Refs #11268)
- **Branch:** `feat/cov-1-acquisition-11269`
- **Started:** 2026-10-02
- **Last verified:** 2026-10-11 at e68baeabde8f
- **Summary:** Bring the owner's capture-session video album into the markerless, Necromatcher and engine-matching pipelines, compare against the `capture-O` marker capture at graded levels L0–L3, and publish a single-view reconstruction error budget. [Procedure](capture-o-video/procedure.md).
- **Next step:** Advance to COV-2 (#11270) video source registration and swing window grading.

- **PR:** #11417 (Closes #11273, Refs #11268)
- **Branch:** `feat/cov-5-runner-matrix-11273`
- **Started:** 2026-10-02
- **Last verified:** 2026-10-11 at e68baeabde8f
- **Summary:** Bring the owner's capture-session video album into the markerless, Necromatcher and engine-matching pipelines, compare against the `capture-O` marker capture at graded levels L0–L3, and publish a single-view reconstruction error budget. [Procedure](capture-o-video/procedure.md).
- **Next step:** Advance to COV-6 validation harness and error budget report (#11274).

### DL-#11095 — Qualify OpenSim Native Dual-Club Dynamics and Replay

- **Next step:** Native qualification remains unachieved. Run only on the corresponding pinned native lane with complete source-bound evidence; this metadata review did not run tests or native code.
- **Started:** not recorded in source
- **PR:** not recorded in source
- **Owner:** not recorded in source
- **State:** in_review
- **Issue:** #11095
- **Branch:** `feat/mmr-10o-opensim-dual-club-11095`
- **Paths:** `src/engines/physics_engines/opensim/python/native_qualification.py`, `tests/unit/engines/opensim/test_opensim_dual_club_qualification.py`, `docs/development/matched_swing_program/evidence/opensim/`
- **Last verified:** 2026-09-29 at d5dd606ffa6dafc11408614676a2576764a5e092 — 17 unit tests passed; red evidence recorded for the 7 new fail-closed tests against the pre-fix placeholder path; ruff check and format clean on changed files. Native OpenSim qualification NOT achieved: opensim bindings unavailable on all reachable hosts.
- **Summary:** OpenSim receipts now fail closed on missing runtime/evidence; fabricated marker metrics, unenforced tolerances and placeholder hashes were removed. Native qualification remains blocked without the pinned bindings.

### DL-#11096 — Qualify MyoSuite Native Dual-Club Dynamics and Replay

- **Next step:** Native qualification remains unachieved. Run only on the corresponding pinned native lane with complete source-bound evidence; this metadata review did not run tests or native code.
- **Started:** not recorded in source
- **PR:** not recorded in source
- **Owner:** not recorded in source
- **State:** in_review
- **Issue:** #11096
- **Branch:** `feat/mmr-10m-myosuite-dual-club-11096`
- **Paths:** `src/engines/physics_engines/myosuite/python/native_qualification.py`, `tests/unit/engines/myosuite/test_myosuite_dual_club_qualification.py`, `docs/development/matched_swing_program/evidence/myosuite/`
- **Last verified:** 2026-09-29 at 613b0e28ed88b5af4719ecccfe876d5d9db90419 — 19 unit tests passed; red evidence recorded for the 7 new fail-closed tests against the pre-fix placeholder path; ruff check and format clean on changed files. Native MyoSuite qualification NOT achieved: myosuite/MuJoCo unavailable on all reachable hosts.
- **Summary:** MyoSuite receipts fail closed on unavailable runtime and missing/invalid rollout, marker, derivative or quaternion evidence; fabricated metrics and unenforced tolerances were removed. Native qualification remains unavailable.

### DL-#11094 — Qualify Drake Native Dual-Club Dynamics and Replay

- **Started:** not recorded in source
- **PR:** not recorded in source
- **State:** in_review
- **Owner:** UDFixTrio10x
- **Issue:** #11094
- **Branch:** `feat/mmr-10d-drake-dual-club-11094`
- **Paths:** `src/engines/physics_engines/drake/python/native_qualification.py`, `tests/unit/engines/drake/test_drake_dual_club_qualification.py`, `scripts/ci/run_native_engine_lane.py`, `scripts/ci/run_native_engine_lane.sh`, `tests/scripts/test_run_native_engine_lane.py`, `docs/development/matched_swing_program/evidence/nightly/drake_receipt.json`, `docs/development/matched_swing_program/evidence/drake/`
- **Last verified:** 2026-09-29 at 3b23bd41502a7b7d028f291564997b6460f14cbc — 36 focused tests passed (test_drake_dual_club_qualification.py 16, test_run_native_engine_lane.py + test_native_lane_freshness.py 20); red evidence recorded for the 7 new fail-closed tests against the pre-fix placeholder path; ruff check and format clean on changed files. Native Drake qualification NOT achieved: pydrake unavailable on all reachable hosts.
- **Summary:** Drake receipts now fail closed on missing runtime/evidence; fabricated marker metrics and placeholder hashes were removed, and Drake entered the nightly lane. Native qualification remains blocked without pydrake.
- **Next step:** Merge drivers follow; native qualification remains blocked on engine availability (recorded in receipts, not silently).

### DL-#10286 · Native Swing ZTCF/ZVCF Fail-Closed Dynamics and DTACK Semantics

- **State:** in_review
- **Owner:** claude (agy executor)
- **Issue:** #10286
- **PR:** draft PR from `agy/ud-10286-fail-closed`
- **Branch:** `agy/ud-10286-fail-closed`
- **Paths:** `src/engines/physics_engines/myosuite/python/_drift_control.py`, `src/engines/physics_engines/pendulum/python/golf_swing_physics_engine.py`, `src/engines/physics_engines/pinocchio/python/dtack/gui/main_window.py`, `src/engines/physics_engines/pinocchio/python/dtack/sim/dynamics.py`, `tests/engines/physics_engines/test_golf_swing_pendulum.py`, `tests/engines/physics_engines/test_myosuite_engine.py`, `tests/unit/engines/pinocchio/dtack/sim/test_dynamics.py`
- **Started:** 2026-09-25
- **Last verified:** 2026-10-11 at e68baeabde8f (metadata/path inventory only; no tests or native runs; see evidence/devlog_reconciliation_11935_20261011/DEVELOPMENT_LOG_CURRENT_SOURCE_METADATA_AUDIT_e68_20261011.json)
- **Summary:** Remove success-shaped empty/zero array returns from uninitialized ZTCF/ZVCF counterfactual methods (raising StateError and ValueError for invalid dimensions), update dtack compute_zvcf to canonical (v=0, tau=0) semantics, add compute_zero_velocity_controlled for control-preserved dynamics, and update GUI caller and button label to "Zero-velocity (control kept)".
- **Next step:** CI green, review, merge.

### DL-#9619 · Amend ADR-0041 to Record Consumer-Side Fitter Decision

- **PR:** not recorded in source
- **State:** in_review
- **Owner:** local (session `claude-deskcomputer-20260925-ud`)
- **Issue:** #9619 (companion #9630)
- **Branch:** `agy/ud-9619-adr0041`
- **Paths:** `docs/adr/0041-markerless-mocap-consumer-authority.md`, `tests/architecture/test_markerless_mocap_authority.py`, `docs/development/DEVELOPMENT_LOG.md`
- **Started:** 2026-09-25
- **Last verified:** 2026-10-11 at e68baeabde8f (metadata/path inventory only; no tests or native runs; see evidence/devlog_reconciliation_11935_20261011/DEVELOPMENT_LOG_CURRENT_SOURCE_METADATA_AUDIT_e68_20261011.json)
- **Summary:** Amended ADR-0041 to record that consumer-side self-calibration fitters live in UpstreamDrift (`src/motion_capture/reconstruct/`) while Tools maintains vendor-neutral reference geometry (#9630, #9619).
- **Next step:** CI green, review, merge.

### DL-#9688 · Bunker P1: Decide and Benchmark a Genuine 3D Sand-Motion Tier

- **State:** in_review
- **Owner:** antigravity
- **Issue:** #9688
- **PR:** draft PR from `agy/ud-9688-capability-register`
- **Branch:** `agy/ud-9688-capability-register`
- **Paths:** `src/bunkershot3d/solvers/capability.py`, `src/bunkershot3d/solvers/exceptions.py`, `src/bunkershot3d/solvers/__init__.py`, `docs/adr/0044-out-of-plane-fidelity-for-bunkershot3d.md`, `tests/bunkershot3d/solvers/test_capability_9688.py`
- **Started:** 2026-09-25
- **Last verified:** 2026-10-11 at e68baeabde8f (metadata/path inventory only; no tests or native runs; see evidence/devlog_reconciliation_11935_20261011/DEVELOPMENT_LOG_CURRENT_SOURCE_METADATA_AUDIT_e68_20261011.json)
- **Summary:** Added fail-closed sand-motion capability register (SandMotionKind, SandMotionCapability, register mapping, and require\_\* guards) in bunkershot3d.solvers to prevent presenting F0/F1/proxy/tracer outputs as genuine 3-D individual-grain trajectories or spherical ball spin.
- **Next step:** CI green, review, merge.

### DL-#9613 · Rig Soak: Multi-Camera Repeat Record Mode

- **State:** in_review
- **Owner:** antigravity
- **Issue:** #9613
- **PR:** draft PR from `agy/ud-9613-record-repeat`
- **Branch:** `agy/ud-9613-record-repeat`
- **Paths:** `src/motion_capture/rig/__main__.py`, `src/motion_capture/rig/soak.py`, `tests/motion_capture/rig/test_record_repeat.py`, `docs/development/DEVELOPMENT_LOG.md`
- **Started:** 2026-09-25
- **Last verified:** 2026-10-11 at e68baeabde8f (metadata/path inventory only; no tests or native runs; see evidence/devlog_reconciliation_11935_20261011/DEVELOPMENT_LOG_CURRENT_SOURCE_METADATA_AUDIT_e68_20261011.json)
- **Summary:** Added `record --repeat N [--pause S]` soak mode to camera rig CLI, supporting N back-to-back takes in take subdirectories, machine-readable soak summary, and worst-take exit code.
- **Next step:** CI green, review, merge.

### DL-#9411 · Keep MyPy Exclusion Budget and Unit-Gate Quarantine Ratchets Green

- **State:** in_review
- **Owner:** claude (agy executor)
- **Issue:** #9411
- **PR:** draft PR from `claude/ud-9411-unquarantine-passing`
- **Branch:** `claude/ud-9411-unquarantine-passing`
- **Paths:** `scripts/config/unit_gate_quarantine.json`, quarantined unit test files, `src/shared/python/validation_pkg/data_fitting.py`, `src/tools/model_explorer/mujoco_viewer.py`, `src/shared/python/ai/adapters/`, `src/api/routes/__init__.py`, `src/shared/python/physics/impact_model/utils.py`, `src/shared/python/pendulum_simulator/physics.py`
- **Started:** 2026-09-25
- **Last verified:** 2026-09-26 — #10997 Linux run: kernel built and imported, none of the 12 retired BunkerShot IDs failed; the tests the kernel un-skipped exposed #11000 (fixed in #11004) and #11003 (fixed in #11010), and an untracked root `Cargo.lock` (fixed); replayed onto main d716c698f, ledger contract passes at 55 IDs.
- **Summary:** Retire unit-gate quarantine IDs whose tests pass on the Linux CI lane after fixing real defects (shoulder FK origin), deduplicating the `data_fitting` and `mujoco_viewer` coordinators onto their existing helper modules, and retargeting stale tests. Tools-owned `ai` adapter changes and the gear-effect sign question are out of scope here (Tools#5362 / a physics-convention decision). Earlier slice (#10973) landed the mypy budget and 43 retirements. Rust slice (#10997): unit-test-gate maturin-builds upstream-physics into its venv (ball_simulator enforces strict Rust parity), retiring the 12 BunkerShot workbench/GUI IDs. Consolidated delivered subscopes from the preserved source rows: Claude #10995 (claude/ud-9411-vendor-bump-safe-eval) advanced the Tools pin and retired 10 quarantined tests; Antigravity #10999 (feat/ud-9411-quarantine-burndown-batch1) retired 6; #11005 (feat/ud-9411-ai-adapters-convergence) converged Gemini/BitNet adapters and retired 5; #11013 (feat/ud-9411-quarantine-batch2) retired 1 and narrowed optional-dependency mock scope. The source snapshot retains original owners, branches, paths, verification text and next steps. Broader parent mypy/quarantine readiness remains in review; no full ratchet completion is claimed.
- **Next step:** Complete parent-level mypy-exclusion and quarantine acceptance against a source-bound Linux unit-gate run, then reconcile the remaining eligible IDs. The delivered child tranches do not establish full parent readiness; the original child next steps are preserved in the source snapshot.

### DL-#9703 · Versioned Pre-Impact Bundle for Tools Impact Kernels

- **State:** in_review
- **Owner:** claude
- **Issue:** #9703 (IA-U2; parent #9700)
- **PR:** draft (see branch)
- **Branch:** `feat/9703-pre-impact-bundle`
- **Paths:** `src/shared/python/physics/pre_impact_bundle.py`, `src/shared/python/physics/_pre_impact_contracts.py`, `src/shared/python/physics/_pre_impact_frames.py`, `tests/shared_contracts/test_pre_impact_bundle.py`, `docs/development/impact_acoustics_program.md`
- **Started:** 2026-09-25
- **Last verified:** 2026-09-25 — 48/48 tests pass against vendor pin a9ed0e7c5 (incl. python -O); pre-push mypy and unit hooks pass (Rust wheel hidden, #10946)
- **Summary:** Consumer-side PreImpactBundle v1 composing Tools conventions: provenance, bounded timebase, world/head/grip poses, head COM inertia and contact, ball, reduced shaft modal state and prestress field, per-hand wrench/impedance, per-field origin; absent fields raise; power-invariant transforms; energy-reporting modal projection. Engine adapters and installed-wheel fixtures remain.
- **Next step:** Review the draft PR, then implement the first engine adapter against the bundle under #9703.

### DL-#10342 · OpenSim/MyoSuite Native Nightly Lane Receipts

- **PR:** not recorded in source
- **State:** in_review
- **Owner:** local
- **Issue:** #10342 (MS-43, epic #10363)
- **Branch:** fix/issue-10342-ms-43-native-lane-local
- **Paths:** scripts/ci/run_native_engine_lane.py; scripts/ci/run_native_engine_lane.sh; docs/development/matched_swing_program/evidence/nightly/; tests/docs/test_native_lane_freshness.py; tests/scripts/test_run_native_engine_lane.py
- **Started:** 2026-09-21
- **Last verified:** 2026-10-11 at e68baeabde8f (metadata/path inventory only; no tests or native runs; see evidence/devlog_reconciliation_11935_20261011/DEVELOPMENT_LOG_CURRENT_SOURCE_METADATA_AUDIT_e68_20261011.json)
- **Summary:** Added idempotent native-engine lane runner emitting hashed nightly receipts for OpenSim and MyoSuite (`requires_opensim` / `requires_myosuite` pytest markers), freshness gate warning at seven days and failing at thirty days, and fleet native-host verification docs without editing `.github/workflows`.
- **Next step:** Refresh receipts on the fleet native host opensim-10003 venv; merge PR closing #10342.
- **Evidence:** docs/development/matched_swing_program/evidence/nightly/opensim_receipt.json; docs/development/matched_swing_program/evidence/nightly/myosuite_receipt.json; tests/docs/test_native_lane_freshness.py.

### DL-#15493 · Add Bounded Cubic Feedforward Residual Parameterization With Minimum Breakpoint Spacing and Analytic Slew.

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15493
- **Branch:** codex/15493-spline-guard
- **PR:** #15616, #16836
- **Paths:** see #15616
- **Started:** 2026-12-07
- **Last verified:** 2026-12-20 (`19aae50c`; collated from changes/15493-slice-3-sensitivity-audit-decompose-a-re.md)
- **Summary:** Add bounded cubic feedforward residual parameterization with minimum breakpoint spacing and analytic slew.
- **Next step:** Independent review of the unarmed PR; controller integration and total applied-torque feasibility remain separate.

### DL-#14727 · Keep the SHOW Reference Generator's Observed Address Face When No Legal Tee Holds the Ball.

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #14727
- **Branch:** grok/14727-show-generator-face
- **PR:** #16307, #16661, #16708
- **Paths:** see #16307
- **Started:** 2026-12-06
- **Last verified:** 2026-12-20 (`81a2cc6d`; collated from changes/14727-state-the-clubface-of-the-rendered-show.md)
- **Summary:** Keep the SHOW reference generator's observed address face when no legal tee holds the ball.
- **Next step:** independent exact-head review

## Parked

### DL-#9162 · Local Branch Triage

- **PR:** not recorded in source
- **State:** parked
- **Parked:** 2026-12-20 — Stale since 2026-10-11; no merged PR recorded. Parked to meet the 75-entry WIP ceiling on collate PR #16951; resume by returning to in_progress.
- **Owner:** claude
- **Issue:** #9162 (rollout Repository_Management#1460; no-seed bootstrap #9161)
- **Branch:** conductor/issue-9162
- **Paths:** docs/development/branch_triage_9162.md
- **Started:** 2026-09-15
- **Last verified:** 2026-10-11 at e68baeabde8f (metadata/path inventory only; no tests or native runs; see evidence/devlog_reconciliation_11935_20261011/DEVELOPMENT_LOG_CURRENT_SOURCE_METADATA_AUDIT_e68_20261011.json)
- **Summary:** Disposition ledger for every local branch in the primary checkout: 3 protected, 27 deferred to the worktree pass, 34 live (merged sweep then DL entry), 178 stale and 144 abandoned scratch branches (bundle snapshot then delete). The runbook in the ledger executes the deletions and the coordination notice for agent-owned branches.
- **Next step:** Execute the runbook in docs/development/branch_triage_9162.md from the primary checkout and fill in its Outcome section.

### DL-#9410 · Adversarial Product Review Remediation Epic

- **PR:** not recorded in source
- **State:** parked
- **Parked:** 2026-12-20 — Stale since 2026-09-16; no merged PR recorded. Parked to meet the 75-entry WIP ceiling on collate PR #16951; resume by returning to in_progress.
- **Owner:** claude
- **Issue:** #9410 (program Repository_Management#1505; children #8820–#8943, #8360, #8641, #8843, #8846, #8853, #8861–#8870, #8874–#8876, #8894)
- **Branch:** conductor/issue-9410
- **Paths:** docs/development/adversarial_review_remediation_9410.md
- **Started:** 2026-09-16
- **Last verified:** 2026-09-16 (SELF; every child re-checked against `db4fe88c4` by first-parent history search plus source reads of each residual)
- **Summary:** Reconciliation ledger for the 2026-08-21 adversarial review: 34 of 61 children landed on `main` (SHAs recorded), 27 residual. Three residual fixes already exist on unmerged branches (`readiness/p0-9412-one-tile-registry`, `conductor/issue-8865`, `conductor/issue-8866`). Epic acceptance (one registry, one API factory, one C3D reader, one pose type, no GUI-thread simulation) is not met on `main`.
- **Next step:** Rebase and merge `readiness/p0-9412-one-tile-registry`, then re-verify the Cluster B rows in the ledger.

### DL-#10602 · Club-Only Motion Matching Plan

- **State:** parked
- **Parked:** 2026-12-20 — Stale since 2026-10-11; no merged PR recorded. Parked to meet the 75-entry WIP ceiling on collate PR #16951; resume by returning to in_progress.
- **Owner:** codex
- **Issue:** #10602
- **Branch:** `agy/ud-10602-real-matrix`
- **PR:** draft PR from `agy/ud-10602-real-matrix`
- **Paths:** docs/plans/club_neural_review/; docs/plans/club_only_matching/; docs/plans/neural_motion_matching/; src/shared/python/motion_matching/club_only/
- **Started:** 2026-09-20
- **Last verified:** 2026-10-11 at e68baeabde8f (metadata/path inventory only; no tests or native runs; see evidence/devlog_reconciliation_11935_20261011/DEVELOPMENT_LOG_CURRENT_SOURCE_METADATA_AUDIT_e68_20261011.json)
- **Summary:** Published bounded implementation issues with TDD/DbC/LoD/DRY prompts, dependency ordering, native validation gates and shared technical review. Planning artifacts do not qualify physical results or speedup.
- **Next step:** CI green, review, merge.
- **Evidence:** docs/plans/club_neural_review/REVIEW.md; docs/plans/club_neural_review/excel_audit.json.

### DL-#10363 · Matched Swing Continuation Review & Drake G1 Retraction

- **State:** parked
- **Parked:** 2026-12-20 — Stale since 2026-09-25; no merged PR recorded. Parked to meet the 75-entry WIP ceiling on collate PR #16951; resume by returning to in_progress.
- **Owner:** claude-deskcomputer-20260925-ud
- **Issue:** #10363
- **Branch:** agy/ud-10363-drake-retraction
- **PR:** draft PR from `agy/ud-10363-drake-retraction`
- **Paths:** docs/development/matched_swing_program; src/shared/python/motion_matching/acceptance.py; src/engines/physics_engines/drake/python/full_body_fit.py; evidence/matched/driver_g1_drake/reevaluation.json; docs/development/full_body_models/evidence/acceptance/verdicts_2026-09.json; reports/matched_swing_ledger.json
- **Started:** 2026-09-18
- **Last verified:** 2026-09-25 at ff9fbee62 (retracted Drake G1 fabricated PASS via reevaluation.json; closed synthesis paths in full_body_fit.py; added fail-closed integrity gates in acceptance.py; 0 PASSED rows in ledger; motion_matching/tour_baselines/opensim ladder/browser suites green except 13 pre-existing local failures)
- **Summary:** 2026-09-18 continuation review (codex) preserved checkpoint/source recovery evidence and bounded the cheaper-agent continuation, with no physical acceptance claimed. Then: retracted the fabricated Drake G1 receipt (PR #10506) under MS-100; added fail-closed evidence integrity gates (\_evaluate_evidence_integrity) rejecting placeholder hashes and zero residuals without replay evidence; removed physical_audit numeric literals, np.zeros target fallback, and silent warm-start fallback in Drake full_body_fit.py; regenerated ledger and status matrices confirming 0 PASSED rows.
- **Next step:** CI green, review, merge.
- **Evidence:** docs/development/matched_swing_program/evidence/continuation_20260918/matching-handoff-snapshot.json; evidence/matched/driver_g1_drake/reevaluation.json; reports/matched_swing_ledger.json; tests/unit/motion_matching/test_acceptance.py; tests/unit/motion_matching/test_drake_full_body_fit.py.

### DL-#10362 · Tools Dependency Gate for Matched Swing Program

- **State:** parked
- **Parked:** 2026-12-20 — Stale since 2026-09-17; no merged PR recorded. Parked to meet the 75-entry WIP ceiling on collate PR #16951; resume by returning to in_progress.
- **Owner:** local
- **Issue:** #10362 (epic #10363)
- **Branch:** feat/ms95-tools-dependency-gate-10362
- **PR:** open
- **Paths:** vendor/ud-tools; Cargo.toml; requirements-tools.txt; docs/shared_tools/divergence_inventory.md; docs/shared_tools/divergence_inventory.v1.json; docs/agent_context/README.md; docs/agent_context/index.html
- **Started:** 2026-09-17
- **Last verified:** 2026-09-17 at 62e8cdbf9 (SELF; Tools main green, Tools #4494 and #4262 closed, Tools #5227 landed; four-way pin bumped to 62e8cdbf9; divergence inventory regenerated; agent context verified; test_no_shadow_of_tools_shared and run_checks pass)
- **Summary:** UpstreamDrift ownership of humanoid_character_builder and model_generation ruled per Tools #4494; Tools #4262 and #4494 closed; vendor/ud-tools, requirements-tools.txt, Cargo.toml, and divergence inventory repinned to Tools main 62e8cdbf9.
- **Next step:** Open PR referencing Closes #10362, enable auto-merge, release lease.
- **Evidence:** docs/shared_tools/divergence_inventory.v1.json; tests/unit/repo_hygiene/test_no_shadow_of_tools_shared.py; tests/fixtures/reference_calibration/run_checks.py.

### DL-#9967 · Native Simscape Tour Matching

- **PR:** not recorded in source
- **State:** parked
- **Parked:** 2026-12-20 — Stale since 2026-10-11; no merged PR recorded. Parked to meet the 75-entry WIP ceiling on collate PR #16951; resume by returning to in_progress.
- **Owner:** codex (turnover review; execution ownership by next lease)
- **Issue:** #9967 (parent #9921)
- **Branch:** feat/9967-native-simscape-pinocchio
- **Paths:** src/shared/python/motion_matching; docs/development/simscape_tour_matching
- **Started:** 2026-09-09
- **Last verified:** 2026-10-11 at e68baeabde8f (metadata/path inventory only; no tests or native runs; see evidence/devlog_reconciliation_11935_20261011/DEVELOPMENT_LOG_CURRENT_SOURCE_METADATA_AUDIT_e68_20261011.json)
- **Summary:** Run101 improves yaw and has measured R2025b–Pinocchio prefix agreement of 0.0605 mm maximum. Terminal RMS 40.31 mm fails the 35 mm gate; full 1.814 s capture is incomplete. No optimizer launched by this review.
- **Next step:** Follow COMPLETION_HANDOFF_20260916.md: restore clean-runtime native providers, coordinate #10260 finite-weld derivative qualification, produce articulated feasibility evidence, fit0.90 s and deliver repeatable reports. Run102 remains rejected; no new compute launched by this review.

## Shipped (Last 90 Days)

### DL-#9406 · Pair of Tools#6454: FC-020 Typed Errors for NaN Mass and Non-Finite Inertia in Physics_Validation

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #9406
- **Branch:** merged via #16945
- **PR:** #16945
- **Paths:** see #16945
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`8435ff58`; collated from changes/9406-pair-of-tools-6454-fc-020-typed-errors-f.md)
- **Summary:** Pair of Tools#6454: FC-020 typed errors for NaN mass and non-finite inertia in physics_validation
- **Next step:** Shipped in PR #16945.

### DL-#6547 · Pair of D-Sorganization/Tools#6551 (Tools#6547): Reject Non-Finite Mass and Inertia and Read Link.Inertia in Model_Generation Validation

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #6547
- **Branch:** merged via #17408
- **PR:** #17408
- **Paths:** see #17408
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`310c59e8`; collated from changes/6547-reject-non-finite-mass-inertia-and-read-link-inertia.md)
- **Summary:** Pair of D-sorganization/Tools#6551 (Tools#6547): reject non-finite mass and inertia and read Link.inertia in model_generation validation
- **Next step:** Shipped in PR #17408.

### DL-#17537 · Reject Repeated JSON Keys in Audit Inputs and Reject Null Package Versions in Waiver Manifests.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17537
- **Branch:** codex/17537-audit-inputs
- **PR:** #17538
- **Paths:** scripts/ci/check_pip_audit_waivers.py,tests/unit/test_pip_audit_waivers.py
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`72cf076e`; collated from changes/17537-unambiguous-audit-inputs.md)
- **Summary:** Reject repeated JSON keys in audit inputs and reject null package versions in waiver manifests.
- **Next step:** Shipped in PR #17538.

### DL-#17535 · Make the Launcher Tests Independent of Collection Order: A Per-Test Fixture Supplies the SUITE_ROOT Export That test_access_policy.py's Stand-In for Src.Shared.Python Lacks, Then Unloads the Gui_Pkg It Let in, Replacing the Collection-Time Load.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17535
- **Branch:** merged via #17536
- **PR:** #17536, #17541
- **Paths:** see #17536
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`b5b4cb4c`; collated from changes/17535-shadow-tracker-imports.md)
- **Summary:** Make the launcher tests independent of collection order: a per-test fixture supplies the SUITE_ROOT export that test_access_policy.py's stand-in for src.shared.python lacks, then unloads the gui_pkg it let in, replacing the collection-time load.
- **Next step:** Check the isolated import and the affected unit tests in CI.

### DL-#17533 · Check Declared Package Versions Before Emitting Pip-Audit Waiver Flags.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17533
- **Branch:** merged via #17534
- **PR:** #17534
- **Paths:** see #17534
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`7b6e4927`; collated from changes/17533-check-declared-package-versions-before-e.md)
- **Summary:** Check declared package versions before emitting pip-audit waiver flags.
- **Next step:** Shipped in PR #17534.

### DL-#17531 · Reproduce the Neutral 14 mm Legacy Hand Pair on the Tapered Butt Cap and Verify Both Hands Use the Requested Grip.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17531
- **Branch:** codex/17531-legacy-capped-pair
- **PR:** #17532
- **Paths:** see #17532
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`0e73feee`; collated from changes/17531-legacy-capped-pair.md)
- **Summary:** Reproduce the neutral 14 mm legacy hand pair on the tapered butt cap and verify both hands use the requested grip.
- **Next step:** Keep the production cap setting and pose thresholds unchanged pending #15185.

### DL-#17523 · Pin Every Headless Tool Contract to Its Backend Route With a Shared Parity Test; Drop the Actuator_Controls Text Control Over a Mapping Field

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17523
- **Branch:** merged via #17524
- **PR:** #17524, #17547
- **Paths:** see #17524
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`a6444513`; collated from changes/17523-pin-route-facing-headless-tool-contracts.md)
- **Summary:** Pin every headless tool contract to its backend route with a shared parity test; drop the actuator_controls text control over a mapping field
- **Next step:** Shipped in PR #17524.

### DL-#17508 · Enforce Finite Per-Segment Clamp Limits on Compiled MuJoCo Actuators and Validate the Complete ID Mapping Before Changing the Model.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17508
- **Branch:** codex/17508-grip-actuator-limits
- **PR:** #17509
- **Paths:** see #17509
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`e5d45608`; collated from changes/17508-grip-actuator-limits.md)
- **Summary:** Enforce finite per-segment clamp limits on compiled MuJoCo actuators and validate the complete ID mapping before changing the model.
- **Next step:** Check the isolated hold and release scene separately under #15129.

### DL-#17493 · Map MuJoCo Torque Matcher DOFs to Rig Joint Order for Rigs Not Declared Depth-First

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17493
- **Branch:** merged via #17505
- **PR:** #17505
- **Paths:** see #17505
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`92737d00`; collated from changes/17493-map-mujoco-torque-matcher-dofs-to-rig-jo.md)
- **Summary:** Map MuJoCo torque matcher DOFs to rig joint order for rigs not declared depth-first
- **Next step:** Shipped in PR #17505.

### DL-#17488 · Preserve Engine Python Defaults for Manual Heavy Runs and Reject Incompatible Drake Overrides Before Setup.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17488
- **Branch:** codex/17488-heavy-engine-python
- **PR:** #17489
- **Paths:** see #17489
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`ca321e1e`; collated from changes/17488-heavy-engine-python.md)
- **Summary:** Preserve engine Python defaults for manual Heavy runs and reject incompatible Drake overrides before setup.
- **Next step:** Verify the Drake install during the next ordinary Heavy run under #16701.

### DL-#17478 · Fix Injury Risk Scorer Tempo Distance, ACWR Two-Sided Scoring, and 0-100 Score Bounds

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17478
- **Branch:** merged via #17482
- **PR:** #17482
- **Paths:** see #17482
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`43174036`; collated from changes/17478-fix-injury-risk-scorer-tempo-distance-ac.md)
- **Summary:** Fix injury risk scorer tempo distance, ACWR two-sided scoring, and 0-100 score bounds
- **Next step:** Shipped in PR #17482.

### DL-#17477 · BVH Reader Takes Channel Layout, Offsets and Per-Joint Rotation Order From the File Header; Root Translation Is Kept Out of Q and Malformed Rows Raise (Python and Rust)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17477
- **Branch:** merged via #17480
- **PR:** #17480
- **Paths:** see #17480
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`c5384b20`; collated from changes/17477-bvh-reader-takes-channel-layout-offsets.md)
- **Summary:** BVH reader takes channel layout, offsets and per-joint rotation order from the file header; root translation is kept out of q and malformed rows raise (Python and Rust)
- **Next step:** Shipped in PR #17480.

### DL-#17464 · Fix DataSourcesPanel Club .xlsx Sheet Resolution and Body .c3d Marker-Set Translation

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17464
- **Branch:** merged via #17471
- **PR:** #17471
- **Paths:** see #17471
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`7d4b31ac`; collated from changes/17464-fix-datasourcespanel-club-xlsx-sheet-res.md)
- **Summary:** Fix DataSourcesPanel club .xlsx sheet resolution and body .c3d marker-set translation
- **Next step:** Shipped in PR #17471.

### DL-#17438 · Add the Production-Path Feature Map With an Advisory Trunk-Coupling Probe

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17438
- **Branch:** merged via #17455
- **PR:** #17455
- **Paths:** see #17455
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`f2a2849c`; collated from changes/17438-add-the-production-path-feature-map-with.md)
- **Summary:** Add the production-path feature map with an advisory trunk-coupling probe
- **Next step:** Shipped in PR #17455.

### DL-#17410 · ISP Plane-Motion Rates No Longer Spike When the Swing-Plane Normal Flips Sign or Crosses Vertical

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17410
- **Branch:** merged via #17413
- **PR:** #17413
- **Paths:** see #17413
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`3c853d50`; collated from changes/17410-isp-normal-sign-flip.md)
- **Summary:** ISP plane-motion rates no longer spike when the swing-plane normal flips sign or crosses vertical
- **Next step:** Shipped in PR #17413.

### DL-#17407 · Fix Qt Window and Event-Filter Leak in test_dead_menu_actions.py

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17407
- **Branch:** merged via #17409
- **PR:** #17409
- **Paths:** see #17409
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`ba9c6912`; collated from changes/17407-fix-qt-window-and-event-filter-leak-in-t.md)
- **Summary:** Fix Qt window and event-filter leak in test_dead_menu_actions.py
- **Next step:** Shipped in PR #17409.

### DL-#17397 · Compare Parity Tolerance Ceilings Against the Origin/Main Baseline so PRs Cannot Self-Relax Both Tolerance and Ceiling.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17397
- **Branch:** merged via #17404
- **PR:** #17404, #17399
- **Paths:** see #17404
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`2b0e790a`; collated from changes/17397-fc-032-compare-parity-tolerance-ceilings.md)
- **Summary:** Compare parity tolerance ceilings against the origin/main baseline so PRs cannot self-relax both tolerance and ceiling.
- **Next step:** Shipped in PR #17404.

### DL-#17396 · Stop Masking 200 J Work-Closure Failures, Fix FSP Direction (Python + Rust), and Enforce Hand/Clubhead Separation

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17396
- **Branch:** merged via #17405
- **PR:** #17405
- **Paths:** see #17405
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`5e27cf6e`; collated from changes/17396-stop-masking-200-j-work-closure-failures.md)
- **Summary:** Stop masking 200 J work-closure failures, fix FSP direction (Python + Rust), and enforce hand/clubhead separation
- **Next step:** Shipped in PR #17405.

### DL-#17395 · Fix Liftoff BoS Smear, Flight CoP/Gate_Alpha Contract, Channel NaN Hole, and Bounded Chatter Window

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17395
- **Branch:** merged via #17403
- **PR:** #17403, #17406
- **Paths:** see #17403
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`b0cf33df`; collated from changes/17395-stop-filter-smear-from-inventing-liftoff.md)
- **Summary:** Fix liftoff BoS smear, flight CoP/gate_alpha contract, Channel NaN hole, and bounded chatter window
- **Next step:** Shipped in PR #17403.

### DL-#17394 · Bump Vendor/Ud-Tools From 24D5a5bbf8 to Tools/Main 44C89cc67 Across Every Pin Carrier (Gitlink, Cargo.Toml, Requirements-Tools.Txt, Impact_Acceptance.Json), Rule the New Plane_Tilts Package in the Seam Rulings, and Regenerate/Prune the Divergence Inventory.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17394
- **Branch:** e2e-UpstreamDrift-17394/pin-bump
- **PR:** #17402
- **Paths:** vendor/ud-tools,Cargo.toml,requirements-tools.txt,src/config/impact_acceptance.json,docs/shared_tools/seam_rulings.v1.json,docs/shared_tools/divergence_inventory.v2.jsonl,docs/shared_tools/divergence_inventory.d
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`13707f25`; collated from changes/17394-17394-ud-tools-pin-bump.md)
- **Summary:** Bump vendor/ud-tools from 24d5a5bbf8 to Tools/main 44c89cc67 across every pin carrier (gitlink, Cargo.toml, requirements-tools.txt, impact_acceptance.json), rule the new plane_tilts package in the seam rulings, and regenerate/prune the divergence inventory.
- **Next step:** Shipped in PR #17402.

### DL-#17383 · Unit Gate: Measure Only Nearby Triangles in Signed Mesh Distances, so Golfer Exports Stay Clear of the 60 s Worker-Killing Timeout; Clamp the MJCF Preview Renderer to the Framebuffer

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17383
- **Branch:** merged via #17386
- **PR:** #17386
- **Paths:** see #17386
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`d0237202`; collated from changes/17383-unit-gate-measure-only-nearby-triangles.md)
- **Summary:** Unit gate: measure only nearby triangles in signed mesh distances, so golfer exports stay clear of the 60 s worker-killing timeout; clamp the MJCF preview renderer to the framebuffer
- **Next step:** Shipped in PR #17386.

### DL-#17380 · Split the Skin-Native-Physics Unit Item per Player so the 60 s Unit Gate Stops Killing the Xdist Worker

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17380
- **Branch:** merged via #17384
- **PR:** #17384
- **Paths:** see #17384
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`39d84e55`; collated from changes/17380-split-the-skin-native-physics-unit-item.md)
- **Summary:** Split the skin-native-physics unit item per player so the 60 s unit gate stops killing the xdist worker
- **Next step:** Shipped in PR #17384.

### DL-#17353 · Use Local Studentized Cubic Criterion in Grip_Motion.Repair_Outliers to Prevent False Repairs on Smooth Accelerating Arcs

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17353
- **Branch:** merged via #17358
- **PR:** #17358
- **Paths:** see #17358
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`80bce05a`; collated from changes/17353-use-local-studentized-cubic-criterion-in.md)
- **Summary:** use local studentized cubic criterion in grip_motion.repair_outliers to prevent false repairs on smooth accelerating arcs
- **Next step:** Shipped in PR #17358.

### DL-#17350 · Bound Trunk Volume Audit Memory by Processing the Midpoint Grid in Batches.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17350
- **Branch:** codex/17350-trunk-volume-batches
- **PR:** #17355
- **Paths:** see #17355
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`e89596e2`; collated from changes/17350-trunk-volume-batches.md)
- **Summary:** Bound trunk volume audit memory by processing the midpoint grid in batches.
- **Next step:** Shipped in PR #17355.

### DL-#17346 · Check That Each Shoulder Link Owns Exactly One Correctly Named Clavicle Before Auditing Trunk Mass or Volume.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17346
- **Branch:** hitman/ud-17346
- **PR:** #17352
- **Paths:** see #17352
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`a6ac5fe9`; collated from changes/17346-clavicle-identity.md)
- **Summary:** Check that each shoulder link owns exactly one correctly named clavicle before auditing trunk mass or volume.
- **Next step:** Shipped in PR #17352.

### DL-#17344 · Require Observed Marker Estimates From the Same Lead Arm at Address and Impact Before Exporting Kinematic Fit Results.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17344
- **Branch:** codex/17344-lead-elbow-events
- **PR:** #17347
- **Paths:** see #17347
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`2f847348`; collated from changes/17344-lead-elbow-events.md)
- **Summary:** Require observed marker estimates from the same lead arm at address and impact before exporting kinematic fit results.
- **Next step:** Keep full-swing capture acceptance under #15296.

### DL-#17343 · Verify the Starting Shaft Bend and Both Rate Samples Before a Grip-Driven Flex Sweep.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17343
- **Branch:** codex/17343-static-shaft-equilibrium
- **PR:** #17348
- **Paths:** see #17348
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`d8a2b0dc`; collated from changes/17343-static-shaft-equilibrium.md)
- **Summary:** Verify the starting shaft bend and both rate samples before a grip-driven flex sweep.
- **Next step:** Keep reference-arc sensitivity and physical validation separate under #17197 and #15684.

### DL-#17340 · Validate Boolean and Binary Numeric Marker Masks Identically for Direct and Archived IkRun Residuals (#17340)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17340
- **Branch:** merged via #17345
- **PR:** #17345
- **Paths:** see #17345
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`f1f6922a`; collated from changes/17340-validate-boolean-and-binary-numeric-mark.md)
- **Summary:** Validate boolean and binary numeric marker masks identically for direct and archived IkRun residuals (#17340)
- **Next step:** Shipped in PR #17345.

### DL-#17336 · The Generic Tool Page Offers a List Input as a Multi-Select, so the Perturbation Analysis and Swing Report Contracts Load.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17336
- **Branch:** merged via #17337
- **PR:** #17337
- **Paths:** see #17337
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`a2fefc80`; collated from changes/17336-the-generic-tool-page-offers-a-list-inpu.md)
- **Summary:** The generic tool page offers a list input as a multi-select, so the perturbation analysis and swing report contracts load.
- **Next step:** Shipped in PR #17337.

### DL-#17335 · The Generic Tool Page Runs a Contracted Tool: It Shows Refused Inputs at Their Fields, Progress With Cancel, and Each Result in the Viewer Its Contract Names.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17335
- **Branch:** merged via #17356
- **PR:** #17356
- **Paths:** see #17356
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`e4ddbf1f`; collated from changes/17335-the-generic-tool-page-runs-a-contracted.md)
- **Summary:** The generic tool page runs a contracted tool: it shows refused inputs at their fields, progress with Cancel, and each result in the viewer its contract names.
- **Next step:** Shipped in PR #17356.

### DL-#17334 · Reject Trail-Hand Qualification When Active Rays Disagree With Measured Angles or the Retained Trigger Spread Differs From the Final Wrap.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17334
- **Branch:** hitman/ud-17334
- **PR:** #17342
- **Paths:** see #17342
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`4e291bcd`; collated from changes/17334-trail-observations.md)
- **Summary:** Reject trail-hand qualification when active rays disagree with measured angles or the retained trigger spread differs from the final wrap.
- **Next step:** Keep physical and visual qualification open under #15329.

### DL-#17333 · Render the Coupled Skinned Pair on the Opt-In Capped Grip and Record Signed Vertex Clearances at Three Shaft Rolls.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17333
- **Branch:** codex/17333-capped-pair-evidence
- **PR:** #17338
- **Paths:** see #17338
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`114e15da`; collated from changes/17333-capped-pair-evidence.md)
- **Summary:** Render the coupled skinned pair on the opt-in capped grip and record signed vertex clearances at three shaft rolls.
- **Next step:** Keep the default cap decision with #15185 and the pose criteria in #15278.

### DL-#17330 · Serve a Perturbation Analysis Tool Contract Derived From the Cross-Engine Study Request Models.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17330
- **Branch:** merged via #17331
- **PR:** #17331
- **Paths:** see #17331
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`deb840dd`; collated from changes/17330-serve-a-perturbation-analysis-tool-contr.md)
- **Summary:** Serve a perturbation analysis tool contract derived from the cross-engine study request models.
- **Next step:** Shipped in PR #17331.

### DL-#17328 · Validate Contract-Shaped Tool Inputs Headlessly and at POST /Api/V1/Tool-Contracts/{Tool_Id}/Validate: Defaults Filled in, Every Error Reported by Field, and a Digest of the Inputs.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17328
- **Branch:** merged via #17329
- **PR:** #17329
- **Paths:** see #17329
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`2f41647f`; collated from changes/17328-validate-contract-shaped-tool-inputs-hea.md)
- **Summary:** Validate contract-shaped tool inputs headlessly and at POST /api/v1/tool-contracts/{tool_id}/validate: defaults filled in, every error reported by field, and a digest of the inputs.
- **Next step:** Shipped in PR #17329.

### DL-#17326 · Compare Lead Elbow Flexion Before and After Fitting on the Same Observed Swing Frames.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17326
- **Branch:** codex/17326-elbow-comparison
- **PR:** #17327
- **Paths:** see #17327
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`678fd9ea`; collated from changes/17326-elbow-comparison.md)
- **Summary:** Compare lead elbow flexion before and after fitting on the same observed swing frames.
- **Next step:** Run the comparison on matched full-swing fits under #15296.

### DL-#17323 · Generated Per-Tool PyQt6 Retirement Checklist From a Fail-Closed Evidence Ledger Joined to the API Parity Matrix

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17323
- **Branch:** merged via #17324
- **PR:** #17324
- **Paths:** see #17324
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`52f90d86`; collated from changes/17323-generated-per-tool-pyqt6-retirement-chec.md)
- **Summary:** Generated per-tool PyQt6 retirement checklist from a fail-closed evidence ledger joined to the API parity matrix
- **Next step:** Shipped in PR #17324.

### DL-#17306 · Sidekick Chat Builds Its Simulation Tools From the Ud-Sim-Mcp Tool Specs, Runs in the Background With Run Status and Artifacts Shown in Web Chat, and Drops the Not-Implemented Stub Tools

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17306
- **Branch:** merged via #17314
- **PR:** #17314
- **Paths:** see #17314
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`d6a146ba`; collated from changes/17306-sidekick-chat-builds-its-simulation-tool.md)
- **Summary:** Sidekick chat builds its simulation tools from the ud-sim-mcp tool specs, runs in the background with run status and artifacts shown in web chat, and drops the not-implemented stub tools
- **Next step:** Shipped in PR #17314.

### DL-#17304 · Bound the Chat Tool Loop to Eight Rounds and Refuse Tools That Require Confirmation (Refs #17304)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17304
- **Branch:** merged via #17317
- **PR:** #17317, #17313
- **Paths:** see #17317
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`810ee3bf`; collated from changes/17304-chat-assistant-tool-loop-is-capped-at-10.md)
- **Summary:** Bound the chat tool loop to eight rounds and refuse tools that require confirmation (Refs #17304)
- **Next step:** Shipped in PR #17317.

### DL-#17303 · Sidekick Subscription CLI Adapters Load From the Pinned Tools Tree and the Chat Loop Runs Their Host Tool Calls.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17303
- **Branch:** merged via #17316
- **PR:** #17316
- **Paths:** see #17316
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`cc6674a1`; collated from changes/17303-sidekick-subscription-cli-adapters-load.md)
- **Summary:** Sidekick subscription CLI adapters load from the pinned Tools tree and the chat loop runs their host tool calls.
- **Next step:** Shipped in PR #17316.

### DL-#17302 · Test(Hand-Backends): Pin the Club_Under_Hand Grip_Taper Contract-Error Types and Wording

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17302
- **Branch:** merged via #17325
- **PR:** #17325
- **Paths:** see #17325
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`d88260d7`; collated from changes/17302-test-hand-backends-pin-the-club-under-ha.md)
- **Summary:** test(hand-backends): pin the club_under_hand grip_taper contract-error types and wording
- **Next step:** Shipped in PR #17325.

### DL-#17295 · Ci: Anti-Phantom Guard Counts Ui/Src/ and Ui/Src-Tauri/ as Implementation in Rule 2 and Recognises Ui/ Paths Referenced by Closed Issues in Rule 3

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17295
- **Branch:** merged via #17296
- **PR:** #17296
- **Paths:** see #17296
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`6d6152a4`; collated from changes/17295-ci-anti-phantom-guard-counts-ui-as-imple.md)
- **Summary:** ci: anti-phantom guard counts ui/src/ and ui/src-tauri/ as implementation in Rule 2 and recognises ui/ paths referenced by closed issues in Rule 3
- **Next step:** Shipped in PR #17296.

### DL-#17292 · Shared React 3D Kinematics Viewer With a Strict, Versioned Input Document: Scene Beside the Joint Table on Desktop, Scene and Data Tabs on Phones, Frame Slider and Playback That Respects Reduced Motion (Refs #17292; Not yet Routed)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17292
- **Branch:** merged via #17294
- **PR:** #17294
- **Paths:** see #17294
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`0d49f3a2`; collated from changes/17292-shared-kinematics-viewer.md)
- **Summary:** Shared React 3D kinematics viewer with a strict, versioned input document: scene beside the joint table on desktop, Scene and Data tabs on phones, frame slider and playback that respects reduced motion (Refs #17292; not yet routed)
- **Next step:** Shipped in PR #17294.

### DL-#17289 · Shared React Report and Artifact Preview Viewer With a Strict, Versioned Input Document: Split Pane on Desktop, Report and Artifacts Tabs on Phones (Refs #17289; Not yet Routed)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17289
- **Branch:** merged via #17291
- **PR:** #17291
- **Paths:** see #17291
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`f19ab1f9`; collated from changes/17289-shared-report-preview-viewer.md)
- **Summary:** Shared React report and artifact preview viewer with a strict, versioned input document: split pane on desktop, Report and Artifacts tabs on phones (Refs #17289; not yet routed)
- **Next step:** Shipped in PR #17291.

### DL-#17286 · Shared React Dispersion Chart Viewer With a Strict, Versioned Input Document: Split Pane on Desktop, Chart and Data Tabs on Phones (Refs #17286; Not yet Routed)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17286
- **Branch:** merged via #17288
- **PR:** #17288
- **Paths:** see #17288
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`6ec929c9`; collated from changes/17286-shared-dispersion-chart-viewer.md)
- **Summary:** Shared React dispersion chart viewer with a strict, versioned input document: split pane on desktop, Chart and Data tabs on phones (Refs #17286; not yet routed)
- **Next step:** Shipped in PR #17288.

### DL-#17283 · Add the React Client's Strict Tool-Contract V1 Parser, Render Order and Typed Fetch for Schema-Driven Tool Pages.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17283
- **Branch:** merged via #17293
- **PR:** #17293, #17322
- **Paths:** see #17293
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`742e170c`; collated from changes/17283-generic-schema-driven-tool-page-at-tools.md)
- **Summary:** Add the React client's strict tool-contract v1 parser, render order and typed fetch for schema-driven tool pages.
- **Next step:** Shipped in PR #17293.

### DL-#17282 · Serve Tool Contracts Read-Only at /Api/V1/Tool-Contracts, Starting With the Swing Report Package Tile.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17282
- **Branch:** merged via #17318
- **PR:** #17318
- **Paths:** see #17318
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`43606eac`; collated from changes/17282-serve-tool-contracts.md)
- **Summary:** Serve tool contracts read-only at /api/v1/tool-contracts, starting with the swing report package tile.
- **Next step:** Shipped in PR #17318.

### DL-#17271 · Add the Versioned Tool Contract (Inputs as JSON Schema, UI Hints, Result Viewers) That Schema-Driven Tool Pages Will Render.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17271
- **Branch:** merged via #17274
- **PR:** #17274
- **Paths:** see #17274
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`da3522af`; collated from changes/17271-add-the-versioned-tool-contract-inputs-a.md)
- **Summary:** Add the versioned tool contract (inputs as JSON Schema, UI hints, result viewers) that schema-driven tool pages will render.
- **Next step:** Shipped in PR #17274.

### DL-#17269 · Swing Report Package Window Now Takes Its Labels, Log Lines, Command Line and Button Rule From the Headless View Core.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17269
- **Branch:** merged via #17273
- **PR:** #17273
- **Paths:** see #17273
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`efd5e5f6`; collated from changes/17269-swing-report-package-window-now-takes-it.md)
- **Summary:** Swing Report Package window now takes its labels, log lines, command line and button rule from the headless view core.
- **Next step:** Shipped in PR #17273.

### DL-#17268 · Golden Recording of the Swing Report Package Window Outputs, Compared With the Live Window Before Its Logic Is Extracted

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17268
- **Branch:** merged via #17270
- **PR:** #17270
- **Paths:** see #17270
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`74830403`; collated from changes/17268-golden-recording-of-the-swing-report-pac.md)
- **Summary:** Golden recording of the Swing Report Package window outputs, compared with the live window before its logic is extracted
- **Next step:** Shipped in PR #17270.

### DL-#17267 · Generate the API vs PyQt6 vs Web Parity Matrix (One Row per Launcher Tile) and Publish It as a Report-Only CI Artifact on Main.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17267
- **Branch:** merged via #17272
- **PR:** #17272
- **Paths:** see #17272
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`81a81331`; collated from changes/17267-generate-the-api-vs-pyqt6-vs-web-parity.md)
- **Summary:** Generate the API vs PyQt6 vs web parity matrix (one row per launcher tile) and publish it as a report-only CI artifact on main.
- **Next step:** Shipped in PR #17272.

### DL-#17265 · B0 of #17252: GUI Freeze Amendment of 2026-12-24 and ADR-0066 Making the Headless API the Parity Reference (Supersedes the Canonical-Host Clause of ADR-0028)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17265
- **Branch:** merged via #17266
- **PR:** #17266
- **Paths:** see #17266
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`1f0b5a94`; collated from changes/17265-b0-of-17252-gui-freeze-amendment-of-2026.md)
- **Summary:** B0 of #17252: GUI freeze amendment of 2026-12-24 and ADR-0066 making the headless API the parity reference (supersedes the canonical-host clause of ADR-0028)
- **Next step:** Shipped in PR #17266.

### DL-#17264 · Share Bunker Shot Report Assembly, Verdict and Display Scales Between the Headless Workbench and PyQt6.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17264
- **Branch:** hitman/ud-17264
- **PR:** #17287
- **Paths:** src/tools/bunker_shot_gui/workbench_display.py,src/tools/bunker_shot_gui/gui.py,tests/tools/bunker_shot_gui/test_workbench_display.py,tests/unit/tools/bunker_shot_gui/test_no_fake_physics.py
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`440aa3fb`; collated from changes/17264-bunker-core.md)
- **Summary:** Share Bunker Shot report assembly, verdict and display scales between the headless workbench and PyQt6.
- **Next step:** Retain single, paired and refused output parity when adding clients.

### DL-#17263 · Capture F0 Workbench Reports, Verdicts and Shared Scales for One Design, a Comparison and a Refusal.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17263
- **Branch:** hitman/ud-17263
- **PR:** #17287
- **Paths:** tests/tools/bunker_shot_gui
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`440aa3fb`; collated from changes/17263-bunker-goldens.md)
- **Summary:** Capture F0 workbench reports, verdicts and shared scales for one design, a comparison and a refusal.
- **Next step:** Check headless presentation against these outputs in the B4 extraction.

### DL-#17262 · Extract Shot-Pattern Summary Rows, Scoring Selection and Intervals Into a Pure Headless Presenter Consumed by the PyQt6 Completion Handler.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17262
- **Branch:** merged via #17319
- **PR:** #17319
- **Paths:** see #17319
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`1c3be476`; collated from changes/17262-extract-shot-pattern-summary-rows-scorin.md)
- **Summary:** Extract shot-pattern summary rows, scoring selection and intervals into a pure headless presenter consumed by the PyQt6 completion handler.
- **Next step:** External review; verify exact parity with frozen desktop outputs on CI.

### DL-#17260 · Record Desktop Summary Rows and Scoring Text for Three Saved Shot Pattern Analyses, an Unavailable Scoring Case and an Approach-Scoring Case That Relies on the Presenter Defaults.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17260
- **Branch:** hitman/ud-17260
- **PR:** #17276
- **Paths:** tests/tools/shot_pattern_analysis
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`12346f4c`; collated from changes/17260-shot-pattern-goldens.md)
- **Summary:** Record desktop summary rows and scoring text for three saved shot pattern analyses, an unavailable scoring case and an approach-scoring case that relies on the presenter defaults.
- **Next step:** Check the B3 headless extraction against these frozen outputs.

### DL-#17259 · Isolate Private Job Records by Verified Login and Authorize Progress, Cancellation, Event Delivery and Result Downloads. Preserve the Scalar-First Result Format With Locked SciPy.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17259
- **Branch:** codex/17259-tailnet-jobs
- **PR:** #17297
- **Paths:** src/api/tailnet_jobs.py,tests/unit/api/test_tailnet_jobs.py,src/bunkershot3d/metrics/trace.py,tests/bunkershot3d/metrics/test_shot_metrics_composition.py
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`fa3e362f`; collated from changes/17259-tailnet-job-access.md)
- **Summary:** Isolate private job records by verified login and authorize progress, cancellation, event delivery and result downloads. Preserve the scalar-first result format with locked SciPy.
- **Next step:** Keep phone UI work gated on separate private review.

### DL-#17258 · Add an Opt-In Loopback Ingress With Per-Request Daemon Identity Verification and an Isolated In-Process Session Endpoint.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17258
- **Branch:** codex/17258-tailnet-ingress
- **PR:** #17290
- **Paths:** src/api/tailnet_access.py,tests/unit/api/test_tailnet_ingress.py
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`47d6fe36`; collated from changes/17258-tailnet-ingress.md)
- **Summary:** Add an opt-in loopback ingress with per-request daemon identity verification and an isolated in-process session endpoint.
- **Next step:** Keep artifact and stream operations closed until A3 authorization.

### DL-#17257 · Specify Access and Listener Checks for the Opt-In Tailnet Profile in #17251 Using Synthetic Requests.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17257
- **Branch:** codex/17257-tailnet-boundary
- **PR:** #17281
- **Paths:** tests/unit/api/test_tailnet_access.py
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`cc04d558`; collated from changes/17257-tailnet-access-tests.md)
- **Summary:** Specify access and listener checks for the opt-in tailnet profile in #17251 using synthetic requests.
- **Next step:** A2 must satisfy all boundary cases with --runxfail and remove the missing-module allowance.

### DL-#17254 · Enforce the Matched-Result Text Preconditions in Matched_Result_Text

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17254
- **Branch:** merged via #17277
- **PR:** #17277, #17300, #17261
- **Paths:** see #17277
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`cc7f5db8`; collated from changes/17254-move-matched-study-result-text-out-of-th.md)
- **Summary:** Enforce the matched-result text preconditions in matched_result_text
- **Next step:** Shipped in PR #17277.

### DL-#17253 · Record the 2026-12-24 GUI Freeze Amendment for Tailnet Access Under #17251 and Its Merge and Phone Validation Gates.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17253
- **Branch:** codex/17253-tailnet-amendment
- **PR:** #17255
- **Paths:** docs/project/ROADMAP.md
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`5104d9d0`; collated from changes/17253-tailnet-freeze-amendment.md)
- **Summary:** Record the 2026-12-24 GUI freeze amendment for tailnet access under #17251 and its merge and phone validation gates.
- **Next step:** Merge A0 before any #17251 code PR. Begin with A1 boundary tests.

### DL-#17252 · Add Headless Versioned Tool Contract for Actuator_Controls Backed by ActuatorCommandRequest

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17252
- **Branch:** merged via #17503
- **PR:** #17503, #17528, #17512, #17450, #17515, #17437, #17457, #17519, #17514, #17500, #17527, #17499, #17522, #17502, #17518, #17448, #17447, #17449, #17444, #17446, #17501, #17468, #17511, #17451, #17441, #17439, #17456, #17459, #17453, #17436, #17510, #17466, #17445, #17442, #17463, #17516, #17497, #17539, #17462, #17504
- **Paths:** see #17503
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`bc7c768d`; collated from changes/17252-video-analyzer-tool-contract.md)
- **Summary:** Add headless versioned tool contract for actuator_controls backed by ActuatorCommandRequest
- **Next step:** Shipped in PR #17503.

### DL-#17251 · Remove the Unused Tailnet_Boundary and Tailnet_Authorization Modules; Tailnet_Access and Tailnet_Jobs Stay the Only Tailnet Implementation

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17251
- **Branch:** merged via #17460
- **PR:** #17460, #17461
- **Paths:** see #17460
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`e7e0cbf0`; collated from changes/17251-tailnet-freeze-single-record.md)
- **Summary:** Remove the unused tailnet_boundary and tailnet_authorization modules; tailnet_access and tailnet_jobs stay the only tailnet implementation
- **Next step:** Shipped in PR #17460.

### DL-#17242 · Add Positive Spine Locator Grammar With Length Cap (Slice of #17242 Findings 1-2)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17242
- **Branch:** feat/upstreamdrift-17242-slice-12240713
- **PR:** #17249
- **Paths:** src/shared/python/spine/locator_grammar.py,src/shared/python/spine/__init__.py,tests/shared/python/spine/test_locator_grammar_17242.py
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`cc7f948d`; collated from changes/17242-locator-grammar.md)
- **Summary:** Add positive spine locator grammar with length cap (slice of #17242 findings 1-2)
- **Next step:** Wire parse_locator into the #16874 validator when it lands, then add the section 6 missing-guard test

### DL-#17221 · Validate the Delta_Pp Input of the SPN-14a Perturbed_Bruno_Law Research Helper (Finite Real, Regional Shares Within [0, 100]).

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17221
- **Branch:** merged via #17223
- **PR:** #17223
- **Paths:** see #17223
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`86d61c7b`; collated from changes/17221-validate-the-delta-pp-input-of-the-spn-1.md)
- **Summary:** Validate the delta_pp input of the SPN-14a perturbed_bruno_law research helper (finite real, regional shares within [0, 100]).
- **Next step:** Shipped in PR #17223.

### DL-#17218 · Re-Measure the Shadow Thumb Pad Ceiling: Publish 0.062 in the Settings JSON to Match the Hand-Off Table, Decompose the Gap as Axial, and Bind the Two Documents With a Unit-Gate Contract Test

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17218
- **Branch:** merged via #17220
- **PR:** #17220
- **Paths:** see #17220
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`80ad4c59`; collated from changes/17218-re-measure-the-shadow-thumb-pad-ceiling.md)
- **Summary:** Re-measure the Shadow thumb pad ceiling: publish 0.062 in the settings JSON to match the hand-off table, decompose the gap as axial, and bind the two documents with a unit-gate contract test
- **Next step:** Shipped in PR #17220.

### DL-#17216 · Forearm Wrist-Section Test Compares Flat Arrays, so Its Tolerance Applies Instead of an Accidental Exact Tuple Comparison.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17216
- **Branch:** merged via #17217
- **PR:** #17217
- **Paths:** see #17217
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`c8ab2cbd`; collated from changes/17216-forearm-wrist-section-test-compares-flat.md)
- **Summary:** Forearm wrist-section test compares flat arrays, so its tolerance applies instead of an accidental exact tuple comparison.
- **Next step:** Shipped in PR #17217.

### DL-#17211 · The Skinned MuJoCo Golfer Wears a Black Belt With a Grey Buckle Over the Trouser Waist, as Two Extra Skins on the Trousers' Bones That Cover the Edge the Shirt Is Tucked Into, With Before and After Stills at Five Keyframes; Mass, Inertia and the Rollout Digest Are Unchanged.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17211
- **Branch:** merged via #17321
- **PR:** #17321, #17285, #17298, #17341, #17417, #17256
- **Paths:** see #17321
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`4d1aaad6`; collated from changes/17211-skinned-golfer-garments-are-plain-cloth.md)
- **Summary:** The skinned MuJoCo golfer wears a black belt with a grey buckle over the trouser waist, as two extra skins on the trousers' bones that cover the edge the shirt is tucked into, with before and after stills at five keyframes; mass, inertia and the rollout digest are unchanged.
- **Next step:** Shipped in PR #17321.

### DL-#17210 · Key Type-Ignore Guard Allowlist on (File, Code, Enclosing-Def+Line Anchor) With Bijective Resolution; Fixture Tests Pin Insertion/Deletion/Reorder Green and Drift Red.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17210
- **Branch:** merged via #17229
- **PR:** #17229
- **Paths:** see #17229
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`127b3b4c`; collated from changes/17210-key-type-ignore-guard-allowlist-on-file.md)
- **Summary:** Key type-ignore guard allowlist on (file, code, enclosing-def+line anchor) with bijective resolution; fixture tests pin insertion/deletion/reorder green and drift red.
- **Next step:** Shipped in PR #17229.

### DL-#17197 · Pin the Flex Sweep's Lead-In Sensitivity on the Reference Arc and Publish the Tested Allowance

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17197
- **Branch:** merged via #17389
- **PR:** #17389, #17199
- **Paths:** see #17389
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`e444e801`; collated from changes/17197-start-the-grip-driven-shaft-chain-at-the.md)
- **Summary:** pin the flex sweep's lead-in sensitivity on the reference arc and publish the tested allowance
- **Next step:** Shipped in PR #17389.

### DL-#17194 · Local Desktop Listener Requires the Configured Agent Token on /Api/ Routes and Fails Closed on Non-Loopback Binds (Refs Repository_Management#2888)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17194
- **Branch:** merged via #17194
- **PR:** #17194
- **Paths:** see #17194
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`533d2338`; collated from changes/17194-local-desktop-listener-requires-the-conf.md)
- **Summary:** Local desktop listener requires the configured agent token on /api/ routes and fails closed on non-loopback binds (Refs Repository_Management#2888)
- **Next step:** Shipped in PR #17194.

### DL-#17144 · NecroMatcher Readiness Verify() Rejects a Tampered Non-Mapping Wave_Counts With a Typed ReceiptVerificationError

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17144
- **Branch:** merged via #17147
- **PR:** #17147
- **Paths:** see #17147
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`1ff7992f`; collated from changes/17144-necromatcher-readiness-verify-rejects-a.md)
- **Summary:** NecroMatcher readiness verify() rejects a tampered non-mapping wave_counts with a typed ReceiptVerificationError
- **Next step:** Shipped in PR #17147.

### DL-#17125 · Separate Closing-Keyword Syntax From Verified Issue Linkage

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17125
- **Branch:** lane/ud17125-closes-measures
- **PR:** #17130
- **Paths:** shared_scripts/pr_closes_check.py,shared_scripts/pr_closing_ref.py,tests/ci/test_pr_closes_measures_17125.py
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`f349ff21`; collated from changes/17125-closes-check-measures.md)
- **Summary:** Report closing verb, issue linkage and closure as three measures so the two vendored Closes parsers cannot disagree on one body
- **Next step:** Mirror the reason-code vocabulary in the Repository_Management parser this copy is recorded from

### DL-#17124 · Add Scripts/Ci/review_binding.py, a Pure Contract That Binds One Approval to the Exact PR Head With Review ID, Timestamps, Reviewer Independence and an Explicit Disposition for Every Earlier Objection

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17124
- **Branch:** merged via #17128
- **PR:** #17128, #17133
- **Paths:** see #17128
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`3c515173`; collated from changes/17124-add-scripts-ci-review-binding-reader-py.md)
- **Summary:** Add scripts/ci/review_binding.py, a pure contract that binds one approval to the exact PR head with review ID, timestamps, reviewer independence and an explicit disposition for every earlier objection
- **Next step:** Shipped in PR #17128.

### DL-#17122 · Screen Acquisition Receipt Rig_Id and Session_Id for Restricted Benchmark Identifiers

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17122
- **Branch:** merged via #17129
- **PR:** #17129
- **Paths:** see #17129
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`983ab2d9`; collated from changes/17122-screen-acquisition-receipt-rig-id-and-se.md)
- **Summary:** Screen acquisition receipt rig_id and session_id for restricted benchmark identifiers
- **Next step:** Shipped in PR #17129.

### DL-#17121 · Agent API: A Failed Kinetic Match Returns Its Receipt, With Failed_Frames, in the Failed Envelope

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17121
- **Branch:** merged via #17127
- **PR:** #17127
- **Paths:** see #17127
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`63fc85b4`; collated from changes/17121-agent-api-a-failed-kinetic-match-returns.md)
- **Summary:** Agent API: a failed kinetic match returns its receipt, with failed_frames, in the failed envelope
- **Next step:** Shipped in PR #17127.

### DL-#17120 · Set the Two-Link Inclined-Plane Pendulum Motors to Gear 1 so Ctrlrange Is the Torque Limit in N.m: Shoulder 80 (Was 4,000), Wrist Axes 30 (Was 600)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17120
- **Branch:** merged via #17123
- **PR:** #17123
- **Paths:** see #17123
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`b9a66370`; collated from changes/17120-set-the-two-link-inclined-plane-pendulum.md)
- **Summary:** Set the two-link inclined-plane pendulum motors to gear 1 so ctrlrange is the torque limit in N.m: shoulder 80 (was 4,000), wrist axes 30 (was 600)
- **Next step:** Shipped in PR #17123.

### DL-#17119 · Keep the Swing Flight Default Clubhead Speed at 45 m/s, Tie It to Its Cited Driver Measurement, and Document Why the Torque-Limited MuJoCo Swing Is Slower

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17119
- **Branch:** merged via #17126
- **PR:** #17126
- **Paths:** see #17126
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`a6d6cc46`; collated from changes/17119-keep-the-swing-flight-default-clubhead-s.md)
- **Summary:** Keep the Swing Flight default clubhead speed at 45 m/s, tie it to its cited driver measurement, and document why the torque-limited MuJoCo swing is slower
- **Next step:** Shipped in PR #17126.

### DL-#17116 · Normalise Receipt Acceptance Status Before the Rejecting-Status Veto (Strip + Casefold, Add Error/Blocked)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17116
- **Branch:** e2e-17116/acceptance-status-veto
- **PR:** #17117
- **Paths:** src/shared/python/motion_matching/candidate_session.py,tests/unit/motion_matching/test_candidate_session.py
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`d21d52cf`; collated from changes/17116-normalise-receipt-acceptance-status-befo.md)
- **Summary:** Normalise receipt acceptance status before the rejecting-status veto (strip + casefold, add error/blocked)
- **Next step:** Shipped in PR #17117.

### DL-#17114 · Install-Mask Guard: Trailing -E No Longer Crashes, Exit 0 / Return 0 / ! False Count as Masking, and --Editable= / Spaced Extras Are Seen

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17114
- **Branch:** merged via #17118
- **PR:** #17118
- **Paths:** see #17118
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`e900a6ca`; collated from changes/17114-install-mask-guard-trailing-e-no-longer.md)
- **Summary:** Install-mask guard: trailing -e no longer crashes, exit 0 / return 0 / ! false count as masking, and --editable= / spaced extras are seen
- **Next step:** Shipped in PR #17118.

### DL-#17112 · Derive Rigid-Tendon Hill MTU Fiber Length From L_MT Minus Slack (With Pennation) in Hill_Mtu_Drive; Regenerate the Drive-Mode Receipt.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17112
- **Branch:** merged via #17146
- **PR:** #17146, #17168, #17215
- **Paths:** see #17146
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`b52690cd`; collated from changes/17112-skinned-hands-covered-seat-and-left-mirror.md)
- **Summary:** Derive rigid-tendon Hill MTU fiber length from l_MT minus slack (with pennation) in hill_mtu_drive; regenerate the drive-mode receipt.
- **Next step:** Shipped in PR #17146.

### DL-#17111 · Seal the Ordered Joint_Names in the SHOW-C5 Warm-Start Telemetry Receipt so a Rename or Swap Reseals

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17111
- **Branch:** merged via #17135
- **PR:** #17135
- **Paths:** see #17135
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`79c96311`; collated from changes/17111-seal-the-ordered-joint-names-in-the-show.md)
- **Summary:** Seal the ordered joint_names in the SHOW-C5 warm-start telemetry receipt so a rename or swap reseals
- **Next step:** Shipped in PR #17135.

### DL-#17096 · CI: UI Security Audit Diffs a Pull Request From the Merge Commit's Main Parent, so Stale-Base PRs No Longer Fail on Main-Side Ui/ Commits

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17096
- **Branch:** merged via #17100
- **PR:** #17100
- **Paths:** see #17100
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`0202eeea`; collated from changes/17096-ci-ui-security-audit-diffs-a-pull-reques.md)
- **Summary:** CI: UI Security Audit diffs a pull request from the merge commit's main parent, so stale-base PRs no longer fail on main-side ui/ commits
- **Next step:** Shipped in PR #17100.

### DL-#17095 · Pin Necromatcher Roster Replay-Readiness Forgery Guards for Numeric Fields, SHA Grammar and Census (Tests Only).

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17095
- **Branch:** merged via #17231
- **PR:** #17231
- **Paths:** see #17231
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`156ec000`; collated from changes/17095-pin-necromatcher-roster-replay-readiness.md)
- **Summary:** Pin necromatcher roster replay-readiness forgery guards for numeric fields, SHA grammar and census (tests only).
- **Next step:** Shipped in PR #17231.

### DL-#17079 · Hand Pair Solves Take About Half the Time and the Hand Penetration Measure a Fraction of It, With Bit-for-Bit the Same Results, and Each Golden Derivation Runs in the Test That Checks It, so the Slowest Unit-Gate Tests Keep Clear of the 60 s Timeout.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17079
- **Branch:** merged via #17080
- **PR:** #17080
- **Paths:** see #17080
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`e709f3a9`; collated from changes/17079-hand-pair-solves-take-about-half-the-tim.md)
- **Summary:** Hand pair solves take about half the time and the hand penetration measure a fraction of it, with bit-for-bit the same results, and each golden derivation runs in the test that checks it, so the slowest unit-gate tests keep clear of the 60 s timeout.
- **Next step:** Shipped in PR #17080.

### DL-#17074 · Trunk Parts Carry de Leva Part-Row Inertia; Gyration Axis Meaning Pinned; Coarse Tables Declare Endpoint and Published Length

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17074
- **Branch:** merged via #17075
- **PR:** #17075
- **Paths:** see #17075
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`110f2a2b`; collated from changes/17074-trunk-parts-carry-de-leva-part-row-inert.md)
- **Summary:** Trunk parts carry de Leva part-row inertia; gyration axis meaning pinned; coarse tables declare endpoint and published length
- **Next step:** Shipped in PR #17075.

### DL-#17073 · Correct the Tenfold Clubhead Moment-of-Inertia Defaults in the Swing-to-Flight Pipeline (UD-A-02): Driver 4.5E-4 kg m^2, 7-Iron Scaled From It, Values Above 1E-3 Rejected

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17073
- **Branch:** merged via #17076
- **PR:** #17076, #17082
- **Paths:** see #17076
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`87d99836`; collated from changes/17073-set-gear-1-on-every-golf-swing-motor-so.md)
- **Summary:** Correct the tenfold clubhead moment-of-inertia defaults in the swing-to-flight pipeline (UD-A-02): driver 4.5e-4 kg m^2, 7-iron scaled from it, values above 1e-3 rejected
- **Next step:** Re-run the full swing-speed calibration against the corrected torque limits

### DL-#17068 · Candidate-Session Ingestion Reads the Acceptance Engine's Is_Physically_Accepted Flag, so a REJECTED Receipt Is No Longer Ingested as Accepted

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17068
- **Branch:** lane/e2e-17068
- **PR:** #17081, #17085, #17069
- **Paths:** src/shared/python/motion_matching/candidate_session.py,src/api/routes/capabilities.py,tests/unit/motion_matching/test_candidate_session.py,tests/unit/api/test_candidate_session_routes.py
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`c4196184`; collated from changes/17068-verdict-receipt-acceptance.md)
- **Summary:** Candidate-session ingestion reads the acceptance engine's is_physically_accepted flag, so a REJECTED receipt is no longer ingested as accepted
- **Next step:** Apply the sibling verdict fixes UD-G-03 (candidate ingestion default) and UD-G-01 (kinetic allocation success) in their own PRs

### DL-#17064 · Capture Rig: A Failed Camera View Now Ends Its Reader Thread, Which Had Been Crashing and Timing Out Unrelated Tests

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17064
- **Branch:** merged via #17067
- **PR:** #17067
- **Paths:** see #17067
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`91935f3e`; collated from changes/17064-capture-rig-a-failed-camera-view-now-end.md)
- **Summary:** Capture rig: a failed camera view now ends its reader thread, which had been crashing and timing out unrelated tests
- **Next step:** Shipped in PR #17067.

### DL-#17062 · Docs(Model_Appearance): Record What Guards the face_basis_transfer.py Typing and Row-Major Binding Fixed In #17065

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17062
- **Branch:** merged via #17063
- **PR:** #17063, #17065
- **Paths:** see #17063
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`5fb431e1`; collated from changes/17062-numpy-stub-row-loop-types.md)
- **Summary:** docs(model_appearance): record what guards the face_basis_transfer.py typing and row-major binding fixed in #17065
- **Next step:** Shipped in PR #17063.

### DL-#17054 · Fail Closed on Unresolvable (OSV 404) and Severity-Less Advisories and Harden Pip-Audit Waiver Validation

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17054
- **Branch:** merged via #17101
- **PR:** #17101, #17066
- **Paths:** see #17101
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`ab9b0ac3`; collated from changes/17054-pip-audit-alias-fallback.md)
- **Summary:** Fail closed on unresolvable (OSV 404) and severity-less advisories and harden pip-audit waiver validation
- **Next step:** Shipped in PR #17101.

### DL-#17017 · Ci(Security): Security-Scans Runs Semgrep on Pull_Request Too, so a Semgrep Finding Fails the PR Instead of Only the Merge Queue, With the Quality-Gate Aggregate and the CI Tier Contract Kept in Step

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17017
- **Branch:** merged via #17020
- **PR:** #17020
- **Paths:** see #17020
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`7653cd97`; collated from changes/17017-semgrep-on-pull-request.md)
- **Summary:** ci(security): security-scans runs Semgrep on pull_request too, so a Semgrep finding fails the PR instead of only the merge queue, with the quality-gate aggregate and the CI tier contract kept in step
- **Next step:** Shipped in PR #17020.

### DL-#17011 · Tighten the Heavy-Shard Contribution Test's Rationale and Pin Its No-Interpolation Invariant; Record Why Per-Shard Collected-Set Parity Is Not Asserted

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17011
- **Branch:** lane/ud17011-heavy-guard-tighten
- **PR:** #17021
- **Paths:** see #17021
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`e7aac642`; collated from changes/17011-tighten-the-heavy-shard-contribution-tes.md)
- **Summary:** Tighten the heavy-shard contribution test's rationale and pin its no-interpolation invariant; record why per-shard collected-set parity is not asserted
- **Next step:** Shipped in PR #17021.

### DL-#17010 · Heavy Install-Mask Guard Parses Logical RUN Forms and Validates Dockerfile Extras Against Pyproject

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17010
- **Branch:** merged via #17014
- **PR:** #17014
- **Paths:** see #17014
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`c3b1eaf1`; collated from changes/17010-heavy-install-mask-guard-parses-logical.md)
- **Summary:** Heavy install-mask guard parses logical RUN forms and validates Dockerfile extras against pyproject
- **Next step:** Shipped in PR #17014.

### DL-#17009 · Pr-Body-Lint: Re-Type a Retry Marker as a Capability Skip When Gh Is Missing, and Word Non-Zero Faults as Faults

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17009
- **Branch:** merged via #17022
- **PR:** #17022
- **Paths:** see #17022
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`8e0aeeef`; collated from changes/17009-pr-body-lint-type-a-missing-gh-cli-as-an.md)
- **Summary:** pr-body-lint: re-type a retry marker as a capability skip when gh is missing, and word non-zero faults as faults
- **Next step:** Shipped in PR #17022.

### DL-#17007 · Make the Fake Gh in the Vendored Closing-Ref Tests Runnable on Windows and Require Proof That It Answered.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17007
- **Branch:** merged via #17031
- **PR:** #17031
- **Paths:** see #17031
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`c92e58e5`; collated from changes/17007-make-the-fake-gh-in-the-vendored-closing.md)
- **Summary:** Make the fake gh in the vendored closing-ref tests runnable on Windows and require proof that it answered.
- **Next step:** Shipped in PR #17031.

### DL-#17006 · Ci(Ci-Standard): Verify the Shared-Cache Interpreter and Marker on the Seed Host No-Op Path

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17006
- **Branch:** ci-lane-17006/verify-seed-host-noop
- **PR:** #17012
- **Paths:** scripts/ci/seed_python_tool_cache.sh,tests/ci/test_python_toolcache_seed.py
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`202df395`; collated from changes/17006-verify-seed-host-noop.md)
- **Summary:** ci(ci-standard): verify the shared-cache interpreter and marker on the seed host no-op path
- **Next step:** Shipped in PR #17012.

### DL-#17004 · Record the Owner Authorization for the Five Hosted Opt-In Gate Jobs in Each Workflow, Beside the Job It Covers, Following the #14698 Pattern for Lighthouse-Mobile: Every Opt-In Workflow Now Carries the Issue, the Date and the Owner's Quoted Words Above Its Job, and a Unit Test Refuses a Job Whose Record Is Missing, Borrowed From a Neighbour, or Silently Deleted

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17004
- **Branch:** merged via #17086
- **PR:** #17086
- **Paths:** see #17086
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`97b5ac0d`; collated from changes/17004-record-the-owner-authorization-for-the-f.md)
- **Summary:** Record the owner authorization for the five hosted opt-in gate jobs in each workflow, beside the job it covers, following the #14698 pattern for lighthouse-mobile: every opt-in workflow now carries the issue, the date and the owner's quoted words above its job, and a unit test refuses a job whose record is missing, borrowed from a neighbour, or silently deleted
- **Next step:** Shipped in PR #17086.

### DL-#17003 · Ci-Standard Only: Seed the Job-Local Python Tool Cache From the Runner Cache by Copy/Reflink, Validated Against a Manifest and Published Atomically, Failing Closed With a Prerequisite Message

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #17003
- **Branch:** fix/toolcache-hardlink-seed
- **PR:** #17003
- **Paths:** .github/workflows/ci-standard.yml,scripts/ci/seed_python_tool_cache.sh,scripts/ci/python_toolcache_seed_manifest.txt,tests/ci/test_python_toolcache_seed.py
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`e68a577a`; collated from changes/17003-ci-standard-only-seed-the-job-local-pyth.md)
- **Summary:** ci-standard only: seed the job-local Python tool cache from the runner cache by copy/reflink, validated against a manifest and published atomically, failing closed with a prerequisite message
- **Next step:** Shipped in PR #17003.

### DL-#16994 · Release Companion Publication Jobs Run Their Pinned Install and Every Companion Build/Verify/Acquisition Call Through One Job-Local Virtualenv Pinned Once Under the Runner's Job-Temp Directory (Never the Checkout, so the Publication Clean-Tree Gate Keeps Passing), and the Debian PEP 668 Externally Managed Interpreter Can No Longer Fail the Main-Branch Release Workflow.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16994
- **Branch:** fix/ud16994-release-venv
- **PR:** #17001
- **Paths:** see #17001
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`826ff5d2`; collated from changes/16994-release-companion-publication-jobs-run-t.md)
- **Summary:** Release companion publication jobs run their pinned install and every companion build/verify/acquisition call through one job-local virtualenv pinned once under the runner's job-temp directory (never the checkout, so the publication clean-tree gate keeps passing), and the Debian PEP 668 externally managed interpreter can no longer fail the main-branch release workflow.
- **Next step:** Shipped in PR #17001.

### DL-#16989 · C3D Privacy Schema Derives Its 16-Segment Masses From de Leva Table 4 (Partition V3; Corrects Trunk_Lower From 0.1428 to 0.1633), Declares the Tour Baselines as Unsourced, and Fails Closed on Case-Variant Markers, Cycles Under Any Header Key, Trailing Newlines and Unresolvable Paths

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16989
- **Branch:** merged via #17032
- **PR:** #17032, #17225, #17239, #17279
- **Paths:** see #17032
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`947950b6`; collated from changes/16989-trial-identifiers-are-strings-or-none.md)
- **Summary:** C3D privacy schema derives its 16-segment masses from de Leva Table 4 (partition v3; corrects trunk_lower from 0.1428 to 0.1633), declares the Tour baselines as unsourced, and fails closed on case-variant markers, cycles under any header key, trailing newlines and unresolvable paths
- **Next step:** Shipped in PR #17032.

### DL-#16987 · Degenerate Support Polygons (Collinear/Coincident/Near-Zero Signed Area) Now Read as Unsupported With an Order-Independent, Overflow-Safe Span Test; Direct Construction, Footprint Hulls and Query Points Share One Finite XY Coordinate Contract (Bool/Non-Real/Non-Finite/Malformed Coordinates Refused); Contains Is Exactly Distance_to_Edge >= 0 With an Explicit -1.0 Outside Sentinel; a Failed Convex Hull Is the Named NO_VERIFIED_HULL State With a Typed HullFailure (Qhull_Rejected, Invalid_Points, Rank_Probe_Failed When the SVD Rank Probe Cannot Run), Distinct From a Flat Set That the Probe Measured as Rank-Deficient at a 1E-12 Singular-Value Tolerance Rather Than Exactly Collinear, Never Raw Unordered Points or an Escaping Exception; Support Geometry Extracted to Core/support_polygon.py

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16987
- **Branch:** merged via #16997
- **PR:** #16997, #17089
- **Paths:** see #16997
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`ab014008`; collated from changes/16987-non-real-support-polygon-coordinates-rai.md)
- **Summary:** degenerate support polygons (collinear/coincident/near-zero signed area) now read as unsupported with an order-independent, overflow-safe span test; direct construction, footprint hulls and query points share one finite XY coordinate contract (bool/non-real/non-finite/malformed coordinates refused); contains is exactly distance_to_edge >= 0 with an explicit -1.0 outside sentinel; a failed convex hull is the named NO_VERIFIED_HULL state with a typed HullFailure (qhull_rejected, invalid_points, rank_probe_failed when the SVD rank probe cannot run), distinct from a flat set that the probe measured as rank-deficient at a 1e-12 singular-value tolerance rather than exactly collinear, never raw unordered points or an escaping exception; support geometry extracted to core/support_polygon.py
- **Next step:** Shipped in PR #16997.

### DL-#16986 · Delete 17 Stale MyPy Exclusions With a Recorded Disposition for Each Deletion, and Renew the 18 Survivors Plus Six Coverage-Gate Ratchet Dates to 2027-03-31 Ahead of the 2027-01-01 Cap Drop To 21

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16986
- **Branch:** merged via #16990
- **PR:** #16990
- **Paths:** see #16990
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`5164316a`; collated from changes/16986-delete-17-stale-mypy-exclusions-and-rene.md)
- **Summary:** Delete 17 stale MyPy exclusions with a recorded disposition for each deletion, and renew the 18 survivors plus six coverage-gate ratchet dates to 2027-03-31 ahead of the 2027-01-01 cap drop to 21
- **Next step:** Shipped in PR #16990.

### DL-#16985 · Report Whole-Body COM, COM Drift and Central Inertia in the Scaled Inertia Bundle and Scale Length_m Along a Declared Long Axis (Audit F4/F5).

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16985
- **Branch:** merged via #17008
- **PR:** #17008
- **Paths:** see #17008
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`2c79106e`; collated from changes/16985-report-whole-body-com-com-drift-and-cent.md)
- **Summary:** Report whole-body COM, COM drift and central inertia in the scaled inertia bundle and scale length_m along a declared long axis (audit F4/F5).
- **Next step:** Shipped in PR #17008.

### DL-#16984 · Marker Residual Gate Fails Closed on Undeclared Coverage and Degenerate Markers

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16984
- **Branch:** fix/ud-16984-marker-gate-fail-closed
- **PR:** #17024
- **Paths:** src/shared/python/motion_matching/opensim_inertia_gate.py,tests/unit/motion_matching/test_opensim_inertia_gate_16984.py,tests/unit/motion_matching/test_opensim_inertia_gate_13991.py,docs/development/monolith_refactor_register.md
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`2611e177`; collated from changes/16984-marker-gate-fail-closed.md)
- **Summary:** Marker residual gate (Refs #16984) fails closed: an undeclared segment set is refused unless the caller names infer_expected_segments=True, the new expected_marker_counts_m pins markers per segment (MISSING_MARKERS/EXTRA_MARKERS), and all-zero or coincident segment residual sets now yield DEGENERATE_MARKERS instead of scoring a perfect fit. Explicit raises and verdict tokens only, so python -O refuses identically.
- **Next step:** Shipped in PR #17024.

### DL-#16983 · Relative Symmetry Tolerance in the OpenSim Inertia Gate

- **State:** shipped
- **Owner:** e2e-UpstreamDrift-16983
- **Issue:** #16983
- **Branch:** fix/16983-opensim-sym-relative-tolerance
- **PR:** #17023
- **Paths:** src/shared/python/motion_matching/opensim_inertia_gate.py,tests/unit/motion_matching/test_opensim_inertia_gate_13991.py
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`7aedb3d0`; collated from changes/16983-make-the-opensim-inertia-gate-symmetry-c.md)
- **Summary:** Make the opensim inertia gate symmetry check relative to the tensor magnitude with a scale floor, so a tiny tensor cannot pass while asymmetric by 2e5 times its own scale
- **Next step:** Merge this slice; #16976 audit finding F2 closed

### DL-#16973 · Preparatory Sealed-Cohort Binding Primitive (Not yet Wired Into the Retention Ledger): Checks Artifact Digest and Recomputed Outcome Value; Unkeyed Seal

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16973
- **Branch:** merged via #17149
- **PR:** #17149
- **Paths:** see #17149
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`e9fec9b1`; collated from changes/16973-sealed-cohort-provenance-binding-seal-ve.md)
- **Summary:** Preparatory sealed-cohort binding primitive (not yet wired into the retention ledger): checks artifact digest and recomputed outcome value; unkeyed seal
- **Next step:** Shipped in PR #17149.

### DL-#16971 · Add Scale-Relative Extents_Match Comparator (Atol 1E-12 m Floor, Rtol 1E-9) for URDF/MJCF Extent Parity

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16971
- **Branch:** merged via #17234
- **PR:** #17234
- **Paths:** see #17234
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`78bbcbbe`; collated from changes/16971-add-scale-relative-extents-match-compara.md)
- **Summary:** Add scale-relative extents_match comparator (atol 1e-12 m floor, rtol 1e-9) for URDF/MJCF extent parity
- **Next step:** Shipped in PR #17234.

### DL-#16962 · P0 Follow-Up to #16958 (Audit 3142): Verify_Chain_Receipt Now Pins Schema/Coordinate_Frame/Units, a Canonical R11 Shaft-Spec Digest, an RFC-8259 Receipt_Sha256 Seal, the Impact-Window Horizon and a Physical SI Deflection Envelope; Refuses Bool/NaN/Inf/Fraction/-0.0/Surrogate Records and Recorded-Fail Contradictions; Verifier Split Into Club_Shaft_Receipt (File-Size Budget), the Committed Receipt Re-Sealed, and Reports/Matched_Swing_Ledger.Json Regenerated for the New Receipt Bytes. Closes #16962.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16962
- **Branch:** merged via #16963
- **PR:** #16963
- **Paths:** see #16963
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`cb053c55`; collated from changes/16962-p0-follow-up-to-16958-audit-3142-verify.md)
- **Summary:** P0 follow-up to #16958 (audit 3142): verify_chain_receipt now pins schema/coordinate_frame/units, a canonical R11 shaft-spec digest, an RFC-8259 receipt_sha256 seal, the impact-window horizon and a physical SI deflection envelope; refuses bool/NaN/inf/Fraction/-0.0/surrogate records and recorded-fail contradictions; verifier split into club_shaft_receipt (file-size budget), the committed receipt re-sealed, and reports/matched_swing_ledger.json regenerated for the new receipt bytes. Closes #16962.
- **Next step:** Shipped in PR #16963.

### DL-#16944 · Harden Face_Determinism DbC: Reject Bool/NaN/Inf Forged Scores, Whitespace/Control Hosts and Builds, Empty SHA, Bad Containers; Canonical Template Digest

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16944
- **Branch:** merged via #16959
- **PR:** #16959
- **Paths:** see #16959
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`a0303703`; collated from changes/16944-harden-face-determinism-dbc-reject-bool.md)
- **Summary:** Harden face_determinism DbC: reject bool/NaN/inf forged scores, whitespace/control hosts and builds, empty SHA, bad containers; canonical template digest
- **Next step:** Shipped in PR #16959.

### DL-#16931 · Narrow the CI Hosted Offload to an Explicit CI_RUNNER_MODE==Hosted Opt-In on the Fixed Ubuntu-24.04 Image for Five Read-Only Gate Jobs; CI_RUNNER_MODE Is Already Set to Hosted so Merging Takes Effect Immediately and Must Wait for the Owner Authorization Record Tracked in #17004; Publication, Incident-Reporting, Credentialed and Owner-Pinned Jobs Stay on the Local Fleet Lane; Follow-Up to Retired #16931

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16931
- **Branch:** ci/offload-remaining-self-hosted-runs-on
- **PR:** #16993, #16991, #16995
- **Paths:** see #16993
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`105b6cce`; collated from changes/16931-satisfy-mypy-strict-in-src-api-datetime.md)
- **Summary:** Narrow the CI hosted offload to an explicit CI_RUNNER_MODE==hosted opt-in on the fixed ubuntu-24.04 image for five read-only gate jobs; CI_RUNNER_MODE is already set to hosted so merging takes effect immediately and must wait for the owner authorization record tracked in #17004; publication, incident-reporting, credentialed and owner-pinned jobs stay on the local fleet lane; follow-up to retired #16931
- **Next step:** Shipped in PR #16993.

### DL-#16921 · R11b Native R2025b Shaft-Claim Probe: MATLAB Live-Diagram Evidence for All 20 GS3DX Models Plus a Python Package-XML Recomputation Verifier (Commented Flexible Beam Model Ancestry, Forged-Record Rejection); Remainder Is the Native Simscape R6 Revolute Spring-Damper Chain Build

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16921
- **Branch:** merged via #17226
- **PR:** #17226, #17107, #17248
- **Paths:** see #17226
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`ab47e227`; collated from changes/16921-r11b-simscape-r6-shaft-chain-build-expor.md)
- **Summary:** R11b native R2025b shaft-claim probe: MATLAB live-diagram evidence for all 20 GS3DX models plus a Python package-XML recomputation verifier (commented Flexible Beam Model ancestry, forged-record rejection); remainder is the native Simscape R6 revolute spring-damper chain build
- **Next step:** Shipped in PR #17226.

### DL-#16848 · Capture Rig: A Camera That Stalls or Fails No Longer Leaves Its Last Picture Frozen in the Live View, and Export Multiview Uses the Layout on Screen.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16848
- **Branch:** merged via #17202
- **PR:** #17202, #17030, #17227, #17109, #17070, #17134, #17198, #17196
- **Paths:** see #17202
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`d8688d5c`; collated from changes/16848-capture-rig-the-header-shows-the-session.md)
- **Summary:** Capture rig: a camera that stalls or fails no longer leaves its last picture frozen in the live view, and Export multiview uses the layout on screen.
- **Next step:** Shipped in PR #17202.

### DL-#16255 · Split Unit-Test-Gate Matrix From 3 to 6 Shards With Longest-First Balance and Full Coverage Guard

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16255
- **Branch:** merged via #17365
- **PR:** #17365
- **Paths:** see #17365
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`cc1e39d7`; collated from changes/16255-split-unit-test-gate-to-6-shards.md)
- **Summary:** Split unit-test-gate matrix from 3 to 6 shards with longest-first balance and full coverage guard
- **Next step:** Shipped in PR #17365.

### DL-#15295 · Skinned-Body Address Collar Acceptance: Pins the Issue's 5 mm Neck-Lead Bound and the Address Gap-Band Line on the Current Skinned Model as Settings, With a Blend-Regression Control; Test-Only Plus Dress_Settings Limits Keys

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15295
- **Branch:** merged via #17429
- **PR:** #17429
- **Paths:** see #17429
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`0ccfeec2`; collated from changes/15295-skinned-body-address-collar-acceptance-p.md)
- **Summary:** Skinned-body address collar acceptance: pins the issue's 5 mm neck-lead bound and the address gap-band line on the current skinned model as settings, with a blend-regression control; test-only plus dress_settings limits keys
- **Next step:** Shipped in PR #17429.

### DL-#15278 · Close Trail Hand Proximal Wrap on Holding Fingers so Open Space Improves Below Pre-#15278 Stills With Zero Added Pair Penetration; the Covered_Square Seat Keeps Its Own Empty Proximal Close, so Its Fitted Wrap Is Unchanged.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15278
- **Branch:** merged via #17426
- **PR:** #17426, #17161, #17053
- **Paths:** see #17426
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`95858937`; collated from changes/15278-trail-palm-closes-further-on-the-grip-an.md)
- **Summary:** Close trail hand proximal wrap on holding fingers so open space improves below pre-#15278 stills with zero added pair penetration; the covered_square seat keeps its own empty proximal close, so its fitted wrap is unchanged.
- **Next step:** Shipped in PR #17426.

### DL-#13888 · Qualify Full-Swing HILL_MTU Receipt Rows: Bracket the Slack-Tendon Fibre Equilibrium and Match Excitation at Every RK4 Stage

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #13888
- **Branch:** merged via #17047
- **PR:** #17047
- **Paths:** see #17047
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`d8517ab9`; collated from changes/13888-qualify-full-swing-hill-mtu-receipt-rows.md)
- **Summary:** Qualify full-swing HILL_MTU receipt rows: bracket the slack-tendon fibre equilibrium and match excitation at every RK4 stage
- **Next step:** Shipped in PR #17047.

### DL-#13624 · ZVCF Null-Space Basis, QP Optimizer, and Benchmark

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #13624
- **Branch:** merged via #17137
- **PR:** #17137
- **Paths:** see #17137
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`27d8f121`; collated from changes/13624-zero-variance-null-space-optimizer-for-t.md)
- **Summary:** ZVCF null-space basis, QP optimizer, and benchmark
- **Next step:** Shipped in PR #17137.

### DL-#13427 · Spine Study Receipts Record Signed Joint-Reaction Compression in Body Weights per Named Event and Level

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #13427
- **Branch:** hitman/ud-13427
- **PR:** #17164, #17048
- **Paths:** see #17164
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`7304b148`; collated from changes/13427-spine-study-receipts-whose-input-bypasse.md)
- **Summary:** Spine study receipts record signed joint-reaction compression in body weights per named event and level
- **Next step:** Shipped in PR #17164.

### DL-#13177 · HRG-D4 Partial Slice: Pure Fail-Closed Retention-Receipt Comparator With Synthetic Fixtures; Refit, Renders and Data Stay Gated

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #13177
- **Branch:** merged via #17015
- **PR:** #17015
- **Paths:** see #17015
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`0b8ae62f`; collated from changes/13177-hrg-d4-partial-slice-pure-fail-closed-re.md)
- **Summary:** HRG-D4 partial slice: pure fail-closed retention-receipt comparator with synthetic fixtures; refit, renders and data stay gated
- **Next step:** Shipped in PR #17015.

### DL-#12763 · Add the Fail-Closed Comparator for Published Versus Reproduced Spine Model Outputs; the Bruno 2015 Comparison Itself Stays UNQUALIFIED

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #12763
- **Branch:** merged via #17088
- **PR:** #17088
- **Paths:** see #17088
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`9879a930`; collated from changes/12763-add-the-fail-closed-comparator-for-publi.md)
- **Summary:** Add the fail-closed comparator for published versus reproduced spine model outputs; the Bruno 2015 comparison itself stays UNQUALIFIED
- **Next step:** Shipped in PR #17088.

### DL-#12691 · Add Five-Engine Norm-Scaled Flexible-Shaft Same-Input Parity Contract, Cycle-Safe DbC Config Sanitizer, and Receipt-Gated Five-Engine Verifier With Failing-First Offline Tests

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #12691
- **Branch:** merged via #17104
- **PR:** #17104, #17240, #17192, #17174, #16958
- **Paths:** see #17104
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`954bcbd8`; collated from changes/12691-r11-recomputed-dbc-flex-shaft-receipt-ve.md)
- **Summary:** Add five-engine norm-scaled flexible-shaft same-input parity contract, cycle-safe DbC config sanitizer, and receipt-gated five-engine verifier with failing-first offline tests
- **Next step:** Shipped in PR #17104.

### DL-#12678 · MeshCat Appearance Adapter Contract (R9a) for the Appearance Program

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #12678
- **Branch:** merged via #16877
- **PR:** #16877
- **Paths:** see #16877
- **Started:** 2026-12-27
- **Last verified:** 2026-12-27 (`95c49435`; collated from changes/12678-meshcat-appearance-adapter-contract-r9a.md)
- **Summary:** MeshCat appearance adapter contract (R9a) for the appearance program
- **Next step:** Shipped in PR #16877.

### DL-#16917 · Renew Dec31 Sunset Cohort: Shadow 2027-04-30, Ownership 2027-03-31, Scoped Evidence Waivers 2027-02-26 (Refs #16917)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16917
- **Branch:** merged via #16918
- **PR:** #16918, #16950
- **Paths:** see #16918
- **Started:** 2026-12-20
- **Last verified:** 2026-12-27 (`9b32b4b0`; collated from changes/16917-fix-driver-g1-receipt-host-absolute-prov.md)
- **Summary:** Renew Dec31 sunset cohort: shadow 2027-04-30, ownership 2027-03-31, scoped evidence waivers 2027-02-26 (Refs #16917)
- **Next step:** Shipped in PR #16918.

### DL-#16905 · Normalize CRLF Line Endings in Scripts/Ci/advisory_delta.py and Its Test so Fresh Checkouts Stay Clean for the Companion Check

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16905
- **Branch:** merged via #16923
- **PR:** #16923, #16907, #17105, #17013, #17028
- **Paths:** see #16923
- **Started:** 2026-12-20
- **Last verified:** 2026-12-27 (`694883f6`; collated from changes/16905-ci-dependency-advisory-delta-fails-pull.md)
- **Summary:** Normalize CRLF line endings in scripts/ci/advisory_delta.py and its test so fresh checkouts stay clean for the companion check
- **Next step:** Shipped in PR #16923.

### DL-#16854 · Headless Capture_Rig Step 2/3 Readback Verifier and Preview_Only Tier Lock

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16854
- **Branch:** merged via #16890
- **PR:** #16890, #16863, #16947, #17115, #16999
- **Paths:** see #16890
- **Started:** 2026-12-20
- **Last verified:** 2026-12-27 (`0acdbd28`; collated from changes/16854-simple-mode-step-3-now-follows-the-sessi.md)
- **Summary:** Headless capture_rig Step 2/3 readback verifier and preview_only tier lock
- **Next step:** Shipped in PR #16890.

### DL-#16852 · Capture_Rig P1: Match MLM2PRO Shots to Marked Swings by Host Receipt Time, Delivery Delay Labelled Unknown, Ambiguity Reported Not Guessed

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16852
- **Branch:** merged via #16910
- **PR:** #16910, #16978
- **Paths:** see #16910
- **Started:** 2026-12-20
- **Last verified:** 2026-12-27 (`fcb0aacf`; collated from changes/16852-wrist-imu-sidecar-scrub.md)
- **Summary:** capture_rig P1: match MLM2PRO shots to marked swings by host receipt time, delivery delay labelled unknown, ambiguity reported not guessed
- **Next step:** Shipped in PR #16910.

### DL-#16851 · Capture_Rig P1: camera_health.py (FPS/Drop Counters, Skew, Throttled HUD Cadence, Live Verdict), Settings-Backed

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16851
- **Branch:** merged via #16862
- **PR:** #16862, #17027, #16875, #17026, #17093
- **Paths:** see #16862
- **Started:** 2026-12-20
- **Last verified:** 2026-12-27 (`32efa7af`; collated from changes/16851-capture-rig-the-capability-atlas-names-t.md)
- **Summary:** capture_rig P1: camera_health.py (FPS/drop counters, skew, throttled HUD cadence, live verdict), settings-backed
- **Next step:** Shipped in PR #16862.

### DL-#16850 · Capture_Rig Simple Mode: Plan Resolver (Exact View-Set Match, No Nearest Plan), Step 4 Record and Step 5 Review Widgets, Resume-at-Record

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16850
- **Branch:** merged via #16855
- **PR:** #16855, #17000
- **Paths:** see #16855
- **Started:** 2026-12-20
- **Last verified:** 2026-12-27 (`e407c4b0`; collated from changes/16850-simple-panel-p0b-wiring.md)
- **Summary:** capture_rig Simple mode: plan resolver (exact view-set match, no nearest plan), Step 4 Record and Step 5 Review widgets, resume-at-Record
- **Next step:** Shipped in PR #16855.

### DL-#16719 · Cross-Host Determinism Benchmark for NecroMatcher Phase 1

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16719
- **Branch:** claude/adoring-curie-9jxwpm
- **PR:** #16934, #16769, #16747, #16723, #16771, #16778, #16740, #16817, #16946, #16884, #17034, #16996, #17214, #17153
- **Paths:** see #16934
- **Started:** 2026-12-20
- **Last verified:** 2026-12-27 (`4598f784`; collated from changes/16719-sface-embedding-adapter.md)
- **Summary:** Adds model_appearance/face_determinism.py: a cross-host determinism benchmark for the likeness QC gate that pins the SFace ONNX sha256 (from the provenance manifest), OpenCV build, 5-point alignment template digest and thread count, and fails closed on any pin mismatch, verdict disagreement or SFace-cosine/landmark-RMS spread past stated Phase 1 bounds.
- **Next step:** MediaPipe Face Landmarker and OpenCV Zoo SFace adapters feeding the aligned views, the out-of-process headless Blender albedo bake, and the checkpoint-level license manifest.

### DL-#16701 · Build_Hooks Fetches the Exact Pinned Tools Gitlink When a CI/Release Build Finds Vendor/Ud-Tools Empty, Then Re-Verifies It

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16701
- **Branch:** merged via #16793
- **PR:** #16793, #16865, #16776, #16784, #16703, #17284, #17244, #17033, #17237, #17002, #16975
- **Paths:** see #16793
- **Started:** 2026-12-20
- **Last verified:** 2026-12-27 (`77c6974a`; collated from changes/16701-scheduled-streak-watcher-dbc.md)
- **Summary:** build_hooks fetches the exact pinned Tools gitlink when a CI/release build finds vendor/ud-tools empty, then re-verifies it
- **Next step:** Shipped in PR #16793.

### DL-#16346 · Add the OpenSim 4.6 Finite-State and Realization-Stage Guard (AC-04)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16346
- **Branch:** merged via #16770
- **PR:** #16770, #16830, #16842, #16741, #16922, #16757, #16953, #17038
- **Paths:** see #16770
- **Started:** 2026-12-20
- **Last verified:** 2026-12-27 (`13faac9f`; collated from changes/16346-resolve-the-opensim-indegrees-header-in.md)
- **Summary:** Add the OpenSim 4.6 finite-state and realization-stage guard (AC-04)
- **Next step:** Shipped in PR #16770.

### DL-#16153 · Add B2/B4 Driver-Impact, Tee-Height and Grip-Weld QC Gate (Unqualified, Owner Decision 3A Hold Kept)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16153
- **Branch:** merged via #16797
- **PR:** #16797, #16828, #16799, #16759, #17036, #17154
- **Paths:** see #16797
- **Started:** 2026-12-20
- **Last verified:** 2026-12-27 (`3c82ec9c`; collated from changes/16153-fix-the-simscape-mechanics-explorer-expo.md)
- **Summary:** Add B2/B4 driver-impact, tee-height and grip-weld QC gate (unqualified, Owner Decision 3A hold kept)
- **Next step:** Shipped in PR #16797.

### DL-#16152 · Add the ADR-0062 P4 Consumer-Side Contract That Publishes a D4 Zvcf/2 Control Split and Refuses One Whose Parts Do Not Sum to Zvcf/2

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16152
- **Branch:** claude/16152-zvcf-partition-consumer-contract
- **PR:** #16871, #16696, #16837, #16813, #16869, #16867, #16792, #17037, #17157, #17388
- **Paths:** see #16871
- **Started:** 2026-12-20
- **Last verified:** 2026-12-27 (`6a70533f`; collated from changes/16152-mujoco-drift-control-zvcf-v2.md)
- **Summary:** Add the ADR-0062 P4 consumer-side contract that publishes a D4 zvcf/2 control split and refuses one whose parts do not sum to zvcf/2
- **Next step:** Shipped in PR #16871.

### DL-#15786 · Add Register_Subject_Profile With Mass-Closure Verification and Manifest Round-Trip Persistence

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15786
- **Branch:** merged via #16818
- **PR:** #16818, #16807, #16713, #16939, #16967
- **Paths:** see #16818
- **Started:** 2026-12-20
- **Last verified:** 2026-12-27 (`80d1fdbe`; collated from changes/15786-c3d-privacy-metadata-schema.md)
- **Summary:** Add register_subject_profile with mass-closure verification and manifest round-trip persistence
- **Next step:** Shipped in PR #16818.

### DL-#15776 · Enforce Exact Net-Wrench Preservation With Temporal Regularization in OpenSim Musculoskeletal_Grf

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15776
- **Branch:** merged via #16804
- **PR:** #16804, #16745, #16645, #16657, #16835, #16911, #16936, #16872, #17090, #17092, #16966
- **Paths:** see #16804
- **Started:** 2026-12-20
- **Last verified:** 2026-12-27 (`3913066d`; collated from changes/15776-zero-phase-wrench-filter-with-cop-fz-thr.md)
- **Summary:** Enforce exact net-wrench preservation with temporal regularization in OpenSim musculoskeletal_grf
- **Next step:** Review and merge slice PR 16966

### DL-#15443 · Fail-Closed SI to Imperial Dimensional Gate for Flight and Rollout Results (Slice 3)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15443
- **Branch:** merged via #16785
- **PR:** #16785, #17160, #16838, #17040, #17390
- **Paths:** see #16785
- **Started:** 2026-12-20
- **Last verified:** 2026-12-27 (`e01e1550`; collated from changes/15443-shot-model-landing-simulator-and-swing-o.md)
- **Summary:** Fail-closed SI to imperial dimensional gate for flight and rollout results (slice 3)
- **Next step:** F10: rerun the captured delivery fit with impact weights and update the distance budget

### DL-#15296 · Add Sealed Phased Kinematic-Fit Receipt Gate (Lead Elbow Flexion at Address/Impact, Whole-Swing/Address/To-Impact Marker RMS Non-Regression and Ceiling) Reading the Shared Segment-Fit Tolerances

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15296
- **Branch:** merged via #16821
- **PR:** #16821, #16588, #16707, #16802, #16981, #17162, #17392, #17042
- **Paths:** see #16821
- **Started:** 2026-12-20
- **Last verified:** 2026-12-27 (`ac5fa5e3`; collated from changes/15296-size-the-golfer-s-upper-arm-and-forearm.md)
- **Summary:** Add sealed phased kinematic-fit receipt gate (lead elbow flexion at address/impact, whole-swing/address/to-impact marker RMS non-regression and ceiling) reading the shared segment-fit tolerances
- **Next step:** Meet the lead elbow and marker RMS tolerances in a matched full-swing fit, then commit the sealed receipt.

### DL-#15279 · Add Scapula-Follow and Girdle Skin-Gap/Stretch Evaluator With Analytic-Only Mass Guardrail for Skinned_Cc0

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15279
- **Branch:** merged via #16831
- **PR:** #16831, #16806, #17425, #17044
- **Paths:** see #16831
- **Started:** 2026-12-20
- **Last verified:** 2026-12-27 (`edce1205`; collated from changes/15279-trunk-girdle-volume-overlap-audit.md)
- **Summary:** Add scapula-follow and girdle skin-gap/stretch evaluator with analytic-only mass guardrail for skinned_cc0
- **Next step:** Shipped in PR #16831.

### DL-#15277 · Add a Pure Settings-Driven Address Posture Refit Projector: Damped Spine Projection, Grip Compensation, Stationary-Feet Checks

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15277
- **Branch:** merged via #16941
- **PR:** #16941, #16908, #17045
- **Paths:** see #16941
- **Started:** 2026-12-20
- **Last verified:** 2026-12-27 (`e8c805d6`; collated from changes/15277-address-refit-held-to-the-lumbar-and-tho.md)
- **Summary:** Add a pure settings-driven address posture refit projector: damped spine projection, grip compensation, stationary-feet checks
- **Next step:** Shipped in PR #16941.

### DL-#15251 · Add Skinned-Hand Clubface-Squared Grip Frame and Forearm-Cut Alignment Validator

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15251
- **Branch:** merged via #16933
- **PR:** #16933, #16660, #17052, #17165
- **Paths:** see #16933
- **Started:** 2026-12-20
- **Last verified:** 2026-12-27 (`1c88a2d8`; collated from changes/15251-trail-elbow-follow-through.md)
- **Summary:** Add skinned-hand clubface-squared grip frame and forearm-cut alignment validator
- **Next step:** Shipped in PR #16933.

### DL-#15019 · Agent API V1 Request Schema Validation and Structured Error Envelope for Ud-Sim-Mcp (Slice 1)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15019
- **Branch:** merged via #16783
- **PR:** #16783, #17546
- **Paths:** see #16783
- **Started:** 2026-12-20
- **Last verified:** 2026-12-27 (`ab6e4c55`; collated from changes/15019-launch-the-simulation-mcp-server-from-th.md)
- **Summary:** Agent API v1 request schema validation and structured error envelope for ud-sim-mcp (slice 1)
- **Next step:** Shipped in PR #16783.

### DL-#13777 · Add Paired ML Warm-Start Benchmark Comparison Ledger (Mjx_Benchmark_Lbfgs60 Warm vs Cold) With Pinned Baselines and G1 Gate

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #13777
- **Branch:** gemini/ml-warmstart-ledger-13777
- **PR:** #16876, #16955
- **Paths:** src/shared/python/neural_motion/benchmark_comparison_ledger.py,tests/unit/neural_motion/test_benchmark_comparison_ledger_13777.py
- **Started:** 2026-12-20
- **Last verified:** 2026-12-27 (`e5ad3b4f`; collated from changes/13777-recompute-ml-warm-start-benchmark-ledger.md)
- **Summary:** Add paired ML warm-start benchmark comparison ledger (mjx_benchmark_lbfgs60 warm vs cold) with pinned baselines and G1 gate
- **Next step:** Shipped in PR #16876.

### DL-#12770 · Add SPN-14B Slice C Same-Swing OpenSim 4.6 Runner, Y_up_Rh to Z_up_Rh Bushing Transforms, and Stop-Wrench Separation Bridge

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #12770
- **Branch:** merged via #16891
- **PR:** #16891, #17228, #17049, #17246, #17238, #17367, #17309
- **Paths:** see #16891
- **Started:** 2026-12-20
- **Last verified:** 2026-12-27 (`f0e60c90`; collated from changes/12770-spn-14b-refuse-forged-qualified-tables-f.md)
- **Summary:** Add SPN-14b Slice C same-swing OpenSim 4.6 runner, y_up_rh to z_up_rh bushing transforms, and stop-wrench separation bridge
- **Next step:** Extract the Senteler 2016 validity limits with page citations and attach the regime classifier to the table rows.

### DL-#12726 · Add the Fail-Closed VAR-07 Private Capture Receipt Provenance Preflight (Scripts/Ci/verify_12726_receipt_provenance.py).

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #12726
- **Branch:** merged via #16856
- **PR:** #16856, #16964
- **Paths:** see #16856
- **Started:** 2026-12-20
- **Last verified:** 2026-12-27 (`3833c075`; collated from changes/12726-mosaic-variability-conditioning-seam-psd.md)
- **Summary:** Add the fail-closed VAR-07 private capture receipt provenance preflight (scripts/ci/verify_12726_receipt_provenance.py).
- **Next step:** Shipped in PR #16856.

### DL-#12723 · NSX-94: Flag Every Swept Frame in the Co-Contraction Trade-Off Evidence

- **State:** shipped
- **Owner:** qwen
- **Issue:** #12723
- **Branch:** oll/12723-nsx94-variance-curve
- **PR:** #16887, #17084, #17016, #17029, #17051, #17087
- **Paths:** src/shared/python/loop_nullspace/nsx94_tradeoff_report.py,tests/unit/loop_nullspace/test_nsx94_engine_tradeoff_report.py,docs/research/loop_nullspace/evidence/nsx94_cocontraction_tradeoff.json
- **Started:** 2026-12-20
- **Last verified:** 2026-12-27 (`1dc027cc`; collated from changes/12723-require-each-nsx-94-frame-accounting-row.md)
- **Summary:** NSX-94 report now records qualified/NOT_QUALIFIED frame accounting per engine, with the MyoSuite row regenerated on the pinned elbow at the #13717 torques (2/5/200 N m).
- **Next step:** Regenerate the opensim row on an OpenSim 4.6 host to record its model hash and engine version.

### DL-#12690 · R9c: Receipt the MATLAB R2025b Run of Test_Gs3dx_Appearance and Gate It Headlessly (Release, Every Case Passed, Appearance Hash Current)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #12690
- **Branch:** merged via #16767
- **PR:** #16767, #16894, #17393
- **Paths:** see #16767
- **Started:** 2026-12-20
- **Last verified:** 2026-12-27 (`6394ea6b`; collated from changes/12690-label-r8-mujoco-stills.md)
- **Summary:** R9c: receipt the MATLAB R2025b run of test_gs3dx_appearance and gate it headlessly (release, every case passed, appearance hash current)
- **Next step:** Shipped in PR #16767.

### DL-#16432 · Integrate the Validated Gemini Tasks Byron_Nelson Rev2_Hm08 Appearance Drop With Contract Tests

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16432
- **Branch:** qwen/16432-byron-nelson-hm08
- **PR:** #16439, #16437, #16438, #16440, #16499, #16643, #16928, #16791, #16650, #17359
- **Paths:** assets/player_models/gemini_tasks/byron_nelson/rev2_hm08/,tests/unit/model_appearance/test_gemini_tasks_byron_nelson_rev2_hm08.py,.prettierignore,pyproject.toml
- **Started:** 2026-12-13
- **Last verified:** 2026-12-27 (`8f2f419e`; collated from changes/16432-necromatcher-encoder-safety.md)
- **Summary:** Integrate the validated Gemini Tasks byron_nelson rev2_hm08 appearance drop with contract tests
- **Next step:** Shipped in PR #16439.

### DL-#15684 · Club-Fitting Outputs Carry EI Provenance and the Owner Disclosures From the Flex Sweep Into the Shaft Report

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15684
- **Branch:** merged via #16576
- **PR:** #16576, #16586, #16582, #16801, #16649, #16811, #16803, #16786, #17041, #17159, #17398
- **Paths:** see #16576
- **Started:** 2026-12-13
- **Last verified:** 2026-12-27 (`a109a0cd`; collated from changes/15684-wire-open-swing-shaft-summary-into-model.md)
- **Summary:** club-fitting outputs carry EI provenance and the owner disclosures from the flex sweep into the shaft report
- **Next step:** Shipped in PR #16576.

### DL-#14561 · Continuation Report Flags Rungs Binding on Assumed (Uncited) Limits and Lists Joints Whose ROM Is Unchecked

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #14561
- **Branch:** merged via #16246
- **PR:** #16246, #16292, #16829, #16827, #17103, #17046
- **Paths:** see #16246
- **Started:** 2026-12-04
- **Last verified:** 2026-12-27 (`8f27eaa0`; collated from changes/14561-the-speed-ladder-summary-carries-the-spe.md)
- **Summary:** Continuation report flags rungs binding on assumed (uncited) limits and lists joints whose ROM is unchecked
- **Next step:** Merge the PR; solver integration follows in a follow-up slice.

## Archive

Older entries live in `DEVELOPMENT_LOG_ARCHIVE_<year>.md`.

## Field Reference

| Field           | Required                   | Notes                                                          |
| --------------- | -------------------------- | -------------------------------------------------------------- |
| `State`         | Always                     | One of the six states above                                    |
| `Owner`         | Always                     | Agent id from the fleet roster, or `unassigned`                |
| `Issue`         | While live                 | Governing GitHub issue; enforces the entry/issue join          |
| `Branch`        | `in_progress`, `in_review` | Enforces the entry/branch join                                 |
| `PR`            | Always                     | Number and state, or `not created`                             |
| `Paths`         | Always                     | Globs; drives silent-entry detection                           |
| `Started`       | Always                     | Drives cycle time                                              |
| `Last verified` | Always                     | Date plus SHA — the liveness signal                            |
| `Summary`       | Always                     | One or two sentences                                           |
| `Next step`     | While live                 | Exactly one action; if it needs two sentences, split the entry |
| `Parked`        | When `parked`              | Date plus reason                                               |

Never place credentials, tokens, or customer data in a development log.
No material development-log change — Bolt `np.linalg.norm` → `einsum` consolidation (#11073, #11074, #11076) is a behaviour-preserving micro-optimisation with no feature entry.
No material development-log change — Bolt `np.linalg.norm` → `sqrt(einsum)`/`math.sqrt(np.vdot)` consolidation (#11112, #11128, #11129) is a behaviour-preserving micro-optimisation with no feature entry.
No material development-log change — PyJWT floor/lock bump to 2.14.0 for OSV GHSA-w6j9-cwv2-h6wq (#11153) is a dependency-only change with no feature entry.
No material development-log change — urllib3 (2.8.0, CVE-2026-97687) and PyJWT (2.15.0, CVE-2026-101918) floor/lock bumps (#11191) are dependency-only changes with no feature entry.
No material development-log change — Bolt np.linalg.norm → sqrt(einsum) in rigidity.py (#11189) is a behaviour-preserving micro-optimisation with no feature entry.

## DL-#11357 — Pure Raw Shaft Fragment Derivative Diagnostics

- **Change:** Canonical immutable options/check/result contracts and public
  raw fragment analytic/central FD diagnostics; canonical camera/marker reuse.
- **Validation:** Repository fail-first scaffold regression followed by focused
  native-free synthetic tests, curated exports and fingerprint inclusion.
- **Limits:** No historical native/Library/render/fit operation, no objective
  or evidence-role change, and no clinical/scientific qualification.
- **Next Step:** Review typed core, then separately design authenticated
  workspace consumers using existing job/store/renderer boundaries.

## Authored Replay Impact Application Checkpoint — #11464

The normal React journey now previews impact from a verified authored replay,
with exact geometry/sample/flight declarations, bounded native execution,
cancellation, persisted run-ID recall and authenticated four-file download.
Saved results display their own assumptions and metrics. Canonical receipt and
trajectory owners remain unchanged; source/runtime/parent and artifact checks
fail closed. Research acceptance remains rejected, with authored seconds and
false physical/scientific qualification.

Root final validation: 125 focused Python cases pass with one Windows symlink
capability skip; one additional opt-in native case passes with actual MuJoCo,
clean process transport, impact solver and Rust flight (no substitutions).
The React cohort passes 104 cases; configured six-owner mypy, scoped lint and
format checks pass. Earlier failures and immutable agent freezes are retained
in the application review. Four-page LaTeX Application Supplement 1 is compiled
without final layout warnings and all pages visually reviewed; editable source,
PDF and the explicitly synthetic native bundle are saved on the local Desktop.
Earlier Methods V8 and the five-page extraction report remain unchanged.

See [Application Procedure](necromatcher-replay-impact.md) and its linked review/report. Tiger stays
within original frames 0–190 ([0,191)); Hogan stays [0,750). No historical
Library mutation, qualified match or new fleet-native-host delivery is established.
Remaining goal work includes improved historical matching, authored dynamics,
simulation golf integration and desktop parity. The full goal remains active.

## Native Desktop Replay Impact Checkpoint — #11487

The native Necromatcher tile now imports registered authored replays, runs the
shared bounded replay-impact session off the GUI thread, cancels owned jobs,
recalls retained run IDs after restart and exports an authenticated four-file
ZIP exclusively. Saved assumptions remain separate from editable declarations.
The public Shot Tracer handoff retains exact detached positions and provenance.

Root validation passes 146 focused Qt/viewer/parity cases without skips and
configured mypy on three production owners. One additional opt-in actual
MuJoCo/HDF5/clean-worker/impact/Rust native Qt case passes with Python exit 0.
The three final synthetic screenshots are readable and visually reviewed;
retained positions are verified, while OpenGL pixel accuracy is unverified.
Test-only font bootstrap uses existing Windows Segoe UI when the offscreen
font database is empty. The 120-second whole-test cap does not change the
60-second native budget; earlier timeout evidence is preserved.

The three-page Native Desktop Supplement 1 and editable LaTeX, screenshots and
intact synthetic bundle are saved on the local Desktop. See [Procedure](necromatcher-replay-impact.md)
and [Frozen Review](historical_capture/native-desktop-replay-impact-review.json). Tiger remains [0,191), Hogan [0,750).
Historical fits, scientific qualification, simulation golf and final overall
desktop parity acceptance remain open. No new fleet-native-host delivery or remote
CI-green claim is made. The full goal remains active.

## Local Research Admission Race Follow-Up — #11493

A concurrent request regression reproduced reused shot-ID admission after another
request prepared and cancelled during authentication. The API now applies the
same identity guard before and immediately after authentication. All 10 API
cases pass; a fresh additional actual MuJoCo/clean-worker/Rust API and Qt
acceptance passes in 24.56 s, with seven exact retained samples and no
re-simulation on recall. Configured mypy passes for the changed API owner.
The earlier 209-case cohort and 106 React cases remain separate checkpoint
evidence. The follow-up preserves unverified qualification and all historical
limits; the full goal remains active.

See [Follow-Up Review](historical_capture/local-research-golf-admission-race-review.json). Source inventory covers 6,697 src/test
files, with equal before/after maps; this is not a whole-repository baseline.

## User-Requested Handoff and Stop Checkpoint

The user requested a committed checkpoint and instructed this agent to stop
pursuing the goal after turnover. See [Next-Agent Turnover](necromatcher-next-agent-turnover.md) for the
exact implementation state at f0e14944, scoped work packets, public owners,
validation commands, historical evidence boundaries and remaining acceptance.
No proposed optimized video export or new fit was started. This documentation
checkpoint follows the published local research integration; the full goal is
unfinished and is to be paused after normal commit/push and handoff publication.

## Capture Registry Parent Integration - #11162 / #11172

Accepted-main synchronization preserves capture-registry, export and swing-comparison source changes. Record conflicts retain distinct entries from both branches. All 133 ordered matched-swing ledger rows and non-timestamp metadata are identical; retain accepted-main timestamp. Regenerate the monolith register from merged source. Scientific matching/dynamics acceptance remains separate.

Record validation: all five monolith-register tests pass; no duplicate primary headings or conflict markers; all 133 ledger rows and non-timestamp metadata preserved exactly; registry/export/comparison source unchanged. Broader capture tests are pending pinned Tools initialization; first collection attempt stopped on the missing submodule. Protected parent CI and full scoped rerun remain required before merge.

## Capture Comparison DRY Gate Remediation - #11162 / #11172

CI identified duplicated club endpoint selection in angular-speed and wrist metrics. A shared private helper preserves explicit endpoint precedence, measured-marker aliases, array identity and missing-endpoint/shaft-axis behavior. AGY Gemini Flash supplied the bounded extraction; root reviewed the exact diff. Existing focused regression suite passes 190 tests with 15 unavailable-private-workbook skips, zero errors/failures, natural exit 0. Ruff format/check and full DRY duplication gate pass without changing baselines. Regenerate the monolith register for the revised file length. Current-head protected CI remains required.

## Capture Leaderboard Suite Classification - #11162 / #11172

Protected CI verified the DRY extraction, then identified 14 net-new unmarked tests in TestPerCaptureLeaderboard. Mark this pure-Python class as unit; all 14 execute and pass under unit selection with no skips/errors. Full suite-marker ratchet passes without baseline changes. Broader focused capture/comparison qualification remains 190 passed and 15 unavailable-private-workbook skips. Protected current-head CI remains required before merge.

## Capture Comparison Inventory Integration - #11162 / #11172

CI at bd1ee9a8e passes repository structure and 20,546 unit cases; its only unit failure identifies five new swing_comparison paths missing from the shared-tools divergence inventory. Regenerate JSON and Markdown with the authoritative generator against the pinned Tools tree. All five paths classify as UD-only; existing overlap totals remain unchanged. All ten inventory tests pass with no errors/skips, including the committed-tree freshness test, and generator --check succeeds. Protected current-head CI remains required before merging.

### Selected Club Continuity Update (2026-10-03)

PR #11256 merged at `7db86ff173653a235ea63bb4af347af0a8a5ab83`. The eight verified Human ellipsoid MP4s remain on both Desktops in `Simscape_Matches_20261003_Club_Refined_1080p`; these are IK reconstructions. The source reference now presents this current selection before historical experiments.

The selected club fits were tested at all anchors and midpoints using independent native position, velocity and fresh 91-state checks. Sequential seeding accepted 1,306/1,307 tour states and 732/733 owner states. A targeted diagnostic recovered the owner's rejected original anchor from its saved closed-arm seed; the previous accepted pose reproduced an alternate branch. A complete anchor-seeded rerun exited naturally at 20:31:23 UTC and accepted all 733 owner states (367 anchors and 366 midpoints), while the tour still rejected midpoint 998 at 1.3847222 s. All original anchors matched within 1.73e-15 physical residual. The peak accepted dependent angular rates remain approximately 1,639 and 4,118 deg/s; sampled-state acceptance does not qualify between-sample branch continuity, dependent acceleration, anatomy, contact or forward dynamics.

The private production integration candidate passed 17 native pre-model contract cases (parent RED, candidate GREEN, 51 recorded checks) at 20:20:58 UTC. Numerical whole-output parity and positive-fit validation remain separate pending gates. Original failed runner receipts are preserved. A custom vector measurement block built successfully, but the eight-axis instrumented simulation hit the Home license's 1,000-nonvirtual-block limit. No all-35 measured torque or moving feedback-off replay claim follows from these tests. Original physical model files were not saved.

See the separate editable research reference and the extended aggregate `tangent_c2_checkpoint_20261003.json` for scope and provenance. The built-in LaTeX compiler still fails with `Unable to find standard directories for platform`; PDF compilation/page review are unverified. Canonical calculation inventory and governed manual release remain blocked; this update grants neither a release exemption nor scientific approval.

## F05d Native Manifold BoxFDDP Candidate (#11932; 2026-10-09)

A test-first MuJoCo 3.8/Crocoddyl 3.2.1 child now solves the same
contact-free floating-root/two-hinge physical state with a 16-dimensional
configuration/velocity tangent, exact native Euler action derivative,
bounded direct motor input and nonlinear native fallback admission. The
paired source-hashed receipt measures BoxFDDP against SciPy native shooting
under identical reference, truth, input box, horizon, iteration and
cooperative wall budget, alternates solver order and charges a common
Tools T01 bootstrap to both. Every applied input independently replays from
complete native integration state. This is synthetic controller evidence,
not a hard deadline, measured capture fit or full-body qualification;
the F05 parent and canonical manual publication remain blocked. Read
chapter 26 and `F05D_NATIVE_MANIFOLD_BOX_FDDP_TURNOVER.md`.

## Bounded Nonuniform Moco Refinement Plan (#12244; 2026-10-10)

The 20-cell synthetic Moco parent inputs are retained byte-for-byte and the
offline activation report reproduces from those committed source, request,
solution, control and replay-audit artifacts. A pure source-bound planner marks
the observed full Hermite-Simpson cells, caps one child pass at four marked
cells and 24 intervals, and rejects evidence/hash or grid mismatches. The worker
uses the normalized custom mesh and parent state seed, then linearly samples
the persisted controls at every child endpoint and midpoint without control
trajectory resampling. Pure planner/interpolation regressions pass. No native
child solve or replay was run; solver API/time-grid acceptance and all physical
qualification remain open. The context catalog could not be refreshed here:
its `vendor/ud-tools` junction escapes this checkout to the frozen
`feedback-drake-native-11838` donor, and the context CLI correctly rejects that
path. See the #12244 change fragment, chapter 13 and F07 ladder turnover.

The follow-up recomputes and compares the full plan before solver setup and
builds the post-solve mesh audit from the seeded grid in the child request.
Pure JSON-reload and tampering regressions pass; there is still no native child
solve or replay evidence.

The next correction uses the OpenSim 4.6-compatible states-table insertion
signature and restores exact declared initial values after interpolation; a
strict fake-SWIG test covers the behavior without running the native solver.

An installed OpenSim 4.6 API smoke also passed for the committed parent STOs:
the states table inserted into a native 43-row `MocoTrajectory`, controls were
PWL-seeded, and cold initial values matched exactly. It ran under the 30-second
owned-tree supervisor with 140 MB sampled peak, and called no model init, solve,
or replay. A first malformed empty-trajectory smoke crashed in a SWIG setter;
the corrected data-bearing constructor passed. Actual solver acceptance remains
unverified.
