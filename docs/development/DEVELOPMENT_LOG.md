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

### DL-#16384 · Refuse Linked or Non-Regular AI Memory Paths on Every Platform and Export MemoryPathError, Pairing Tools#6288 (RM#3193 Phase 0)

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16384
- **Branch:** claude/ud-ai-memory-link-guard
- **PR:** #16384
- **Paths:** see #16384
- **Started:** 2026-12-08
- **Last verified:** 2026-12-08 (`80248160`; collated from changes/16384-refuse-linked-or-non-regular-ai-memory-p.md)
- **Summary:** Refuse linked or non-regular AI memory paths on every platform and export MemoryPathError, pairing Tools#6288 (RM#3193 Phase 0)
- **Next step:** Independent exact-head review, then arm through the merge queue.

### DL-#16370 · PR-Tier Dependency Audit Now Reads the OSV Feed and Blocks Unwaived High/Critical Advisories

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16370
- **Branch:** fix/pr-tier-security-audit-osv-severity-16370
- **PR:** #16375
- **Paths:** see #16375
- **Started:** 2026-12-08
- **Last verified:** 2026-12-08 (`e1a8fbdf`; collated from changes/16370-pr-tier-dependency-audit-now-reads-the-o.md)
- **Summary:** PR-tier dependency audit now reads the OSV feed and blocks unwaived High/Critical advisories
- **Next step:** Independent exact-head review by a non-Qwen provider, then arm.

### DL-#15765 · Run Security-Scans on Push to Main Despite the Fast Tier and Enforce It in Quality-Gate.

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15765
- **Branch:** fix/ci-honesty-15765-ds
- **PR:** #16385, #16404, #16421
- **Paths:** see #16385
- **Started:** 2026-12-08
- **Last verified:** 2026-12-08 (`d8952525`; collated from changes/15765-fail-the-code-quality-gate-on-matlab-che.md)
- **Summary:** Run security-scans on push to main despite the fast tier and enforce it in quality-gate.
- **Next step:** Merge PR.

### DL-#15141 · Bind the Grip-Hand Evidence PNGs to the Render Receipt With SHA-256 Digests and a Recorded Source Commit, Closing the Provenance Ask of the Exact-Head Review Finding 1.

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15141
- **Branch:** cursor/grip-hand-render-mesh-fix-8498
- **PR:** #15142
- **Paths:** see #15142
- **Started:** 2026-12-08
- **Last verified:** 2026-12-08 (`698cb4c7`; collated from changes/15141-signed-triangle-penetration-repair.md)
- **Summary:** Bind the grip-hand evidence PNGs to the render receipt with SHA-256 digests and a recorded source commit, closing the provenance ask of the exact-head review finding 1.
- **Next step:** Independent exact-head review, protected CI, and human visual disposition of the grip-hand appearance.

### DL-#16378 · Divergence Inventory Main-Tier Gate

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16378
- **Branch:** fix/ci-divergence-inventory-main-gate-16378
- **PR:** #16379
- **Paths:** .github/workflows/divergence-inventory-artifact.yml,tests/unit/scripts/test_post_merge_divergence_inventory.py,.github/WORKFLOWS.md,docs/shared_tools/README.md
- **Started:** 2026-12-07
- **Last verified:** 2026-12-07 (`0741ab40`; collated from changes/16378-gate-the-committed-v2-divergence-invento.md)
- **Summary:** Gate the committed v2 divergence inventory on main: the post-merge publication workflow now runs the committed-state check (base plus overlays) as a blocking step, so a shared path landed without a shard fails the same push instead of surfacing only in a manual audit (RM #3193 Phase 0).
- **Next step:** Independent exact-head review; arm only after the Divergence Inventory Artifact run is green.

### DL-#16371 · Phase 0 Dependency-Advisory Hardening

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16371
- **Branch:** lane/phase0-security-rm3193
- **PR:** #16374
- **Paths:** see #16374
- **Started:** 2026-12-07
- **Last verified:** 2026-12-07 (`6f8ee9a4`; collated from changes/16371-bumped-rusqlite-to-0-43-with-the-minimal.md)
- **Summary:** Bumped rusqlite to 0.43 with the minimal bundled feature in ai_backend and upstream-codemap, which clears RUSTSEC-2026-0459 and removes the unused bundled-full attack surface. Added a blocking cargo audit job to ci-standard that is aggregated into the required quality-gate and is not conditioned on Rust files changing. That job found 12 pre-existing RustSec vulnerabilities across the 395-crate workspace that the rusqlite bump does not touch, so they are recorded as a dated, issue-tracked waiver baseline validated by a new checker that shares the pip-audit waiver rules; the gate stays green on the known baseline and still fails on any new advisory, any expired waiver, and any waiver for an advisory no longer reported, with clearing the baseline tracked in #16376. Switched every pip-audit invocation to the OSV advisory source, which surfaced mako 1.3.12 as the one real finding on both locks, and raised the Mako floor and lock pins to the patched 1.4.2 release. Extended the workflow silent-failure guard to cover cargo audit.
- **Next step:** Independent exact-head review by another provider, then arm via automerge_guard.

### DL-#16369 · Unit-Test-Gate Installs the Upstream-Physics Rust Wheel Built Once

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16369
- **Branch:** chore/unit-gate-rust-wheel-once-16369
- **PR:** #16372
- **Paths:** .github/workflows/ci-standard.yml,tests/ci/test_unit_gate_rust_kernel.py,tests/ci/test_ci_infrastructure.py,docs/development/feedback_controls/CI_RUST_STATE_TURNOVER.md
- **Started:** 2026-12-07
- **Last verified:** 2026-12-07 (`0ff9c7d4`; collated from changes/16369-the-3-leg-unit-test-gate-matrix-each-ins.md)
- **Summary:** The 3-leg unit-test-gate matrix each installed a Rust toolchain and ran its own maturin --release build of rust_core/upstream-physics, recompiling byte-identical output three times per run inside the legs' setup budget. A new unit-gate-rust-wheel job now builds that one crate once and publishes it as an artifact; each leg downloads it, installs it into its own unit-gate venv and still runs the fail-closed import probe before pytest (#9411 preserved). The builder resolves the same runner expression and Python 3.11 as the legs, because the wheel is a cp311 manylinux binary with no abi3 fallback.
- **Next step:** Independent exact-head review of the PR for #16369, then arm via automerge_guard.py.

### DL-#16349 · Label the Anthropometrics URDF Export Metadata-Only and Guard Dynamics Consumption

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16349
- **Branch:** qwen/16349-urdf-metadata-only-guard
- **PR:** #16360
- **Paths:** see #16360
- **Started:** 2026-12-07
- **Last verified:** 2026-12-07 (`536360b2`; collated from changes/16349-label-the-anthropometrics-urdf-export-me.md)
- **Summary:** Label the anthropometrics URDF export metadata-only and guard dynamics consumption
- **Next step:** Independent exact-head review by a non-Qwen provider, then arm

### DL-#16356 · Shadow-Module Ledger Waivers Are Now Owned and Time-Boxed

- **State:** in_review
- **Owner:** @D-sorganization/core-maintainers
- **Issue:** #16356
- **Branch:** chore/16356-shadow-waiver-owner-expiry
- **PR:** #16359
- **Paths:** docs/shared_tools/README.md
- **Started:** 2026-12-07
- **Last verified:** 2026-12-07 (`8ab8a4fb`; collated from changes/16356-shadow-waiver-owner-expiry.md)
- **Summary:** scripts/config/shadow_modules.yaml now names a CODEOWNERS-backed owner for every shadow waiver, and tests/unit/repo_hygiene/test_no_shadow_of_tools_shared.py fails closed when a waiver is unowned, when its owner is not listed in .github/CODEOWNERS, or when its sunset_date sits more than 90 days out, so renewing a shadow waiver costs the same deliberate review as granting one (Repository_Management#3193 Phase 0).
- **Next step:** Independent exact-head review, then arm through the merge queue.

### DL-#15493 · Add Bounded Cubic Feedforward Residual Parameterization With Minimum Breakpoint Spacing and Analytic Slew.

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15493
- **Branch:** codex/15493-spline-guard
- **PR:** #15616
- **Paths:** see #15616
- **Started:** 2026-12-07
- **Last verified:** 2026-12-07 (`adeee741`; collated from changes/15493-residual-spline.md)
- **Summary:** Add bounded cubic feedforward residual parameterization with minimum breakpoint spacing and analytic slew.
- **Next step:** Independent review of the unarmed PR; controller integration and total applied-torque feasibility remain separate.

### DL-#15245 · Relabel Cross-Engine Helper Tests, Retire Dead Forward-Sim Harness, Align CI Claims

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15245
- **Branch:** cursor/cross-engine-helper-relabel-15245-2d97
- **PR:** #15585
- **Paths:** see #15585
- **Started:** 2026-12-07
- **Last verified:** 2026-12-07 (`e6dfee27`; collated from changes/15245-cross-engine-helper-relabel.md)
- **Summary:** Relabel cross-engine helper tests, retire dead forward-sim harness, align CI claims
- **Next step:** Independent exact-head review of the repaired head, then arm through the merge queue.

### DL-#15494 · Add Sampled Rank and Tolerance Sensitivity Research Audit With Synthetic Controls

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15494
- **Branch:** feat/15494-rank-sensitivity
- **PR:** #15592, #15609
- **Paths:** see #15592
- **Started:** 2026-12-07
- **Last verified:** 2026-12-07 (`7e133c94`; collated from changes/15494-audit-declared-joint-rom-affine-coupled.md)
- **Summary:** Add sampled rank and tolerance sensitivity research audit with synthetic controls
- **Next step:** Review the unarmed PR; recorded baseline qualification remains open.

### DL-#15249 · Scope Fleet Agent Hooks to Changed Paths so Untouched Main Lint Drift Cannot Drop Verdicts

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15249
- **Branch:** qwen/15249-agent-hook-change-scope
- **PR:** #16337
- **Paths:** see #16337
- **Started:** 2026-12-06
- **Last verified:** 2026-12-06 (`e742aca6`; collated from changes/15249-agent-hook-change-scope.md)
- **Summary:** Scope fleet agent hooks to changed paths so untouched main lint drift cannot drop verdicts
- **Next step:** Merge the PR once an independent exact-head review passes.

### DL-#16311 · MyoConverter Output Selection Now Prefers the Highest Numbered _Cvt Step Instead of the First Glob Match, so an Intermediate Model Can No Longer Mask the Final Converted XML.

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16311
- **Branch:** qwen/16311-myoconverter-final-xml
- **PR:** #16323
- **Paths:** see #16323
- **Started:** 2026-12-06
- **Last verified:** 2026-12-06 (`96aa601b`; collated from changes/16311-myoconverter-output-selection-now-prefer.md)
- **Summary:** MyoConverter output selection now prefers the highest numbered _cvt step instead of the first glob match, so an intermediate model can no longer mask the final converted XML.
- **Next step:** Independent non-Qwen exact-head review of the PR head.

### DL-#16310 · MuscleDrivenEnv Now Implements the Gymnasium API: Reset Returns Observation Plus Info and Accepts a Seed, Step Returns the Five-Value Terminated/Truncated Form, and Both Spaces Are Declared, so Gymnasium Check_Env Accepts It.

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16310
- **Branch:** qwen/16310-gymnasium-step
- **PR:** #16324
- **Paths:** see #16324
- **Started:** 2026-12-06
- **Last verified:** 2026-12-06 (`f4c16eb1`; collated from changes/16310-muscledrivenenv-now-implements-the-gymna.md)
- **Summary:** MuscleDrivenEnv now implements the Gymnasium API: reset returns observation plus info and accepts a seed, step returns the five-value terminated/truncated form, and both spaces are declared, so gymnasium check_env accepts it.
- **Next step:** Independent non-Qwen exact-head review of the PR head.

### DL-#16309 · AGENTS.md Loader Now Refuses a Link That Resolves Outside Repo_Root, Closing an Arbitrary-Host-File Read Into Every AI System Prompt

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16309
- **Branch:** qwen/16309-agents-md-symlink-guard
- **PR:** #16322
- **Paths:** see #16322
- **Started:** 2026-12-06
- **Last verified:** 2026-12-06 (`5419e1c1`; collated from changes/16309-agents-md-loader-now-refuses-a-link-that.md)
- **Summary:** AGENTS.md loader now refuses a link that resolves outside repo_root, closing an arbitrary-host-file read into every AI system prompt
- **Next step:** Independent non-Qwen exact-head review; memory_manager.load_agents_md has the same defect but is Tools-owned

### DL-#15383 · Count Every Native Body Skin Layer in the Showpiece Lighting Metric

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15383
- **Branch:** fix/15383-native-skinned-body-pixels
- **PR:** #16299
- **Paths:** see #16299
- **Started:** 2026-12-06
- **Last verified:** 2026-12-06 (`19ee896a`; collated from changes/15383-count-every-native-body-skin-layer-in-th.md)
- **Summary:** Count every native body skin layer in the showpiece lighting metric
- **Next step:** Merge the PR. Visual lighting qualification stays on #15448.

### DL-#14727 · Keep the SHOW Reference Generator's Observed Address Face When No Legal Tee Holds the Ball.

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #14727
- **Branch:** grok/14727-show-generator-face
- **PR:** #16307
- **Paths:** see #16307
- **Started:** 2026-12-06
- **Last verified:** 2026-12-06 (`cddf69fd`; collated from changes/14727-keep-the-show-reference-generator-s-obse.md)
- **Summary:** Keep the SHOW reference generator's observed address face when no legal tee holds the ball.
- **Next step:** independent exact-head review

### DL-#16118 · Publish the V2 Divergence Inventory After Merge Instead of Requiring Feature PRs to Commit It.

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16118
- **Branch:** cursor/16118-post-merge-divergence-inventory
- **PR:** #16303
- **Paths:** see #16303
- **Started:** 2026-12-06
- **Last verified:** 2026-12-06 (`a4efc623`; collated from changes/16118-publish-the-v2-divergence-inventory-afte.md)
- **Summary:** Publish the v2 divergence inventory after merge instead of requiring feature PRs to commit it.
- **Next step:** Merge the pull request.

### DL-#15766 · Replace the Bot CI Trigger Broad Token With a Least-Privilege GitHub App Token.

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15766
- **Branch:** fix/15766-bot-ci-app-token
- **PR:** #16290
- **Paths:** see #16290
- **Started:** 2026-12-06
- **Last verified:** 2026-12-06 (`6384214e`; collated from changes/15766-replace-the-bot-ci-trigger-broad-token-w.md)
- **Summary:** Replace the Bot CI Trigger broad token with a least-privilege GitHub App token.
- **Next step:** Merge the pull request.

### DL-#16014 · Add Gated H2 Radius-Lock Matched-Phase Perturbation Sweep With WP-2 Qualification Gate and Model_Scenario Provenance.

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16014
- **Branch:** ag/16014-cf-cp-perturbation
- **PR:** #16031
- **Paths:** see #16031
- **Started:** 2026-12-05
- **Last verified:** 2026-12-05 (`966204e3`; collated from changes/16014-cf-cp-perturbation.md)
- **Summary:** Add gated H2 radius-lock matched-phase perturbation sweep with WP-2 qualification gate and model_scenario provenance.
- **Next step:** Independent exact-head review by a provider other than the author and d-sorgcodexagent, then merge.

### DL-#16271 · Deleted QtAgg Canvas Idle Draw

- **State:** in_review
- **Owner:** cursor-agent
- **Issue:** #16271
- **Branch:** cursor-agent/16271-canvas-sigsegv
- **PR:** #16272
- **Paths:** tests/helpers/headless_gui_teardown.py
- **Started:** 2026-12-05
- **Last verified:** 2026-12-05 (`c74500d4`; collated from changes/16271-defuse-deleted-qtagg-canvases-so-an-idle.md)
- **Summary:** Defuse deleted QtAgg canvases so an idle draw cannot SIGSEGV unit-test-gate shard 3.
- **Next step:** Merge after unit-test-gate shard 3 is green.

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

### DL-#9162 · Local Branch Triage

- **PR:** not recorded in source
- **State:** in_progress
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
- **State:** in_progress
- **Owner:** claude
- **Issue:** #9410 (program Repository_Management#1505; children #8820–#8943, #8360, #8641, #8843, #8846, #8853, #8861–#8870, #8874–#8876, #8894)
- **Branch:** conductor/issue-9410
- **Paths:** docs/development/adversarial_review_remediation_9410.md
- **Started:** 2026-09-16
- **Last verified:** 2026-09-16 (SELF; every child re-checked against `db4fe88c4` by first-parent history search plus source reads of each residual)
- **Summary:** Reconciliation ledger for the 2026-08-21 adversarial review: 34 of 61 children landed on `main` (SHAs recorded), 27 residual. Three residual fixes already exist on unmerged branches (`readiness/p0-9412-one-tile-registry`, `conductor/issue-8865`, `conductor/issue-8866`). Epic acceptance (one registry, one API factory, one C3D reader, one pose type, no GUI-thread simulation) is not met on `main`.
- **Next step:** Rebase and merge `readiness/p0-9412-one-tile-registry`, then re-verify the Cluster B rows in the ledger.

### DL-#10602 · Club-Only Motion Matching Plan

- **State:** in_review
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

- **State:** in_review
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

- **State:** in_progress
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
- **State:** in_progress
- **Owner:** codex (turnover review; execution ownership by next lease)
- **Issue:** #9967 (parent #9921)
- **Branch:** feat/9967-native-simscape-pinocchio
- **Paths:** src/shared/python/motion_matching; docs/development/simscape_tour_matching
- **Started:** 2026-09-09
- **Last verified:** 2026-10-11 at e68baeabde8f (metadata/path inventory only; no tests or native runs; see evidence/devlog_reconciliation_11935_20261011/DEVELOPMENT_LOG_CURRENT_SOURCE_METADATA_AUDIT_e68_20261011.json)
- **Summary:** Run101 improves yaw and has measured R2025b–Pinocchio prefix agreement of 0.0605 mm maximum. Terminal RMS 40.31 mm fails the 35 mm gate; full 1.814 s capture is incomplete. No optimizer launched by this review.
- **Next step:** Follow COMPLETION_HANDOFF_20260916.md: restore clean-runtime native providers, coordinate #10260 finite-weld derivative qualification, produce articulated feasibility evidence, fit0.90 s and deliver repeatable reports. Run102 remains rejected; no new compute launched by this review.

## Shipped (Last 90 Days)

### DL-#16386 · Hold the Driver Address Ball on Its 35-55 mm Tee Band Through a TeeBand Value Object, Document the Drake IK Adapter Surface, and Report Unsupported Native Capabilities as BackendCapabilityError.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16386
- **Branch:** merged via #16400
- **PR:** #16400
- **Paths:** see #16400
- **Started:** 2026-12-08
- **Last verified:** 2026-12-08 (`45e27204`; collated from changes/16386-driver-address-tee-band.md)
- **Summary:** Hold the driver address ball on its 35-55 mm tee band through a TeeBand value object, document the Drake IK adapter surface, and report unsupported native capabilities as BackendCapabilityError.
- **Next step:** Shipped in PR #16400.

### DL-#16348 · MyoConverter Conversion Ignores *_Cvt*.xml Left in a Reused Output Folder by an Earlier Run.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16348
- **Branch:** claude/16348-myoconverter-output-isolation
- **PR:** #16361
- **Paths:** see #16361
- **Started:** 2026-12-07
- **Last verified:** 2026-12-07 (`1fd34364`; collated from changes/16348-myoconverter-conversion-ignores-cvt-xml.md)
- **Summary:** MyoConverter conversion ignores *_cvt*.xml left in a reused output folder by an earlier run.
- **Next step:** Shipped in PR #16361.

### DL-#15275 · Mark Address, Top and Impact on the Swing Wrist and Forearm Read-Out Plot From an Anatomical Event Table

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15275
- **Branch:** merged via #16335
- **PR:** #16335, #16358
- **Paths:** see #16335
- **Started:** 2026-12-06
- **Last verified:** 2026-12-07 (`ef3e4f52`; collated from changes/15275-register-wrist-event-marker-inventory-ro.md)
- **Summary:** Mark address, top and impact on the swing wrist and forearm read-out plot from an anatomical event table
- **Next step:** Shipped in PR #16335.

### DL-#16314 · Emit Fixed Joints Between Consecutive Segments in Multi-Segment URDF Export

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16314
- **Branch:** merged via #16333
- **PR:** #16333
- **Paths:** see #16333
- **Started:** 2026-12-06
- **Last verified:** 2026-12-06 (`9750589a`; collated from changes/16314-emit-fixed-joints-between-consecutive-se.md)
- **Summary:** Emit fixed joints between consecutive segments in multi-segment URDF export
- **Next step:** Shipped in PR #16333.

### DL-#16312 · Write JSON Config Atomically so a Failed Save Preserves the File

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16312
- **Branch:** merged via #16325
- **PR:** #16325
- **Paths:** see #16325
- **Started:** 2026-12-06
- **Last verified:** 2026-12-06 (`ec4c2442`; collated from changes/16312-atomic-json-config-save.md)
- **Summary:** Write JSON config atomically so a failed save preserves the file
- **Next step:** Shipped in PR #16325.

### DL-#16313 · Guard MyoSuite Set_State Against Partial-Length State Writes

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16313
- **Branch:** merged via #16326
- **PR:** #16326
- **Paths:** see #16326
- **Started:** 2026-12-06
- **Last verified:** 2026-12-06 (`8ea27bf9`; collated from changes/16313-set-state-partial-write.md)
- **Summary:** Guard MyoSuite set_state against partial-length state writes
- **Next step:** Shipped in PR #16326.

### DL-#16319 · Repair Broken Relative Links in Engine READMEs, Launcher Getting-Started Pages and Motion-Matching Docs

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16319
- **Branch:** merged via #16320
- **PR:** #16320
- **Paths:** see #16320
- **Started:** 2026-12-06
- **Last verified:** 2026-12-06 (`c80296b8`; collated from changes/16319-repair-broken-relative-links-in-engine-r.md)
- **Summary:** Repair broken relative links in engine READMEs, launcher getting-started pages and motion-matching docs
- **Next step:** Shipped in PR #16320.

### DL-#14557 · Velocity-Limit Registry Follow-Up: Refreshed D38 Header, Receipt Peaks Reproduced From the Recorded Bundle (Sha256), Load_Limits Status Contract Test

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #14557
- **Branch:** merged via #14718
- **PR:** #14718
- **Paths:** see #14718
- **Started:** 2026-12-06
- **Last verified:** 2026-12-06 (`872f0811`; collated from changes/14557-velocity-limit-registry-follow-up-refres.md)
- **Summary:** Velocity-limit registry follow-up: refreshed D38 header, receipt peaks reproduced from the recorded bundle (sha256), load_limits status contract test
- **Next step:** Shipped in PR #14718.

### DL-#14476 · NP-01: Typed Experiment Spec, #14421 Metric-Registry Seam (Stub Adapter) and Deterministic #14436 Run Record for Neural Swing Policy Studies (Exploratory)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #14476
- **Branch:** merged via #14765
- **PR:** #14765
- **Paths:** see #14765
- **Started:** 2026-12-05
- **Last verified:** 2026-12-05 (`7d6e9d1e`; collated from changes/14476-np-01-typed-experiment-spec-14421-metric.md)
- **Summary:** NP-01: typed experiment spec, #14421 metric-registry seam (stub adapter) and deterministic #14436 run record for neural swing policy studies (exploratory)
- **Next step:** Shipped in PR #14765.

### DL-#16013 · CF/CP WP-3 Preregistered H0 vs. H1 Inference, Hartigan Dip, Cluster Power, Held-Out ELPD, and Post-Lock Concordance.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16013
- **Branch:** merged via #16030
- **PR:** #16030
- **Paths:** see #16030
- **Started:** 2026-12-05
- **Last verified:** 2026-12-05 (`e16ed5bb`; collated from changes/16013-cf-cp-inference.md)
- **Summary:** CF/CP WP-3 preregistered H0 vs. H1 inference, Hartigan Dip, cluster power, held-out ELPD, and post-lock concordance.
- **Next step:** Shipped in PR #16030.

### DL-#16258 · Preserve de Leva Forearm Longitudinal Inertia Across the Proximal/Distal Split

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16258
- **Branch:** merged via #16267
- **PR:** #16267
- **Paths:** see #16267
- **Started:** 2026-12-05
- **Last verified:** 2026-12-05 (`c6f60949`; collated from changes/16258-preserve-de-leva-forearm-longitudinal-in.md)
- **Summary:** Preserve de Leva forearm longitudinal inertia across the proximal/distal split
- **Next step:** Shipped in PR #16267.

### DL-#16268 · Judge Cached Project Modules by Their Recorded Paths so a Removed Parent Cannot Crash the Checkout Gate

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16268
- **Branch:** merged via #16270
- **PR:** #16270
- **Paths:** see #16270
- **Started:** 2026-12-05
- **Last verified:** 2026-12-05 (`835533cf`; collated from changes/16268-judge-cached-project-modules-by-their-re.md)
- **Summary:** Judge cached project modules by their recorded paths so a removed parent cannot crash the checkout gate
- **Next step:** Shipped in PR #16270.

### DL-#16261 · Add Append-Only Waiver-Removal Ledger Invariant for the Architecture Budget (#16262)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16261
- **Branch:** merged via #16262
- **PR:** #16262
- **Paths:** see #16262
- **Started:** 2026-12-05
- **Last verified:** 2026-12-05 (`ea81a023`; collated from changes/16261-add-append-only-waiver-removal-ledger-in.md)
- **Summary:** Add append-only waiver-removal ledger invariant for the architecture budget (#16262)
- **Next step:** Shipped in PR #16262.

### DL-#16259 · Include Clubhead Rotational Compliance in the Impulse Normal/Stick Denominators so Off-Centre Strikes Conserve Energy

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16259
- **Branch:** merged via #16266
- **PR:** #16266
- **Paths:** see #16266
- **Started:** 2026-12-05
- **Last verified:** 2026-12-05 (`a5964697`; collated from changes/16259-include-clubhead-rotational-compliance-i.md)
- **Summary:** Include clubhead rotational compliance in the impulse normal/stick denominators so off-centre strikes conserve energy
- **Next step:** Shipped in PR #16266.

### DL-#16257 · Fix Inverted Up-Crossing Weights and Per-Interval Dt in Power/Work Metrics

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16257
- **Branch:** merged via #16264
- **PR:** #16264
- **Paths:** see #16264
- **Started:** 2026-12-05
- **Last verified:** 2026-12-05 (`6d028d9b`; collated from changes/16257-fix-inverted-up-crossing-weights-and-per.md)
- **Summary:** Fix inverted up-crossing weights and per-interval dt in power/work metrics
- **Next step:** Shipped in PR #16264.

### DL-#16255 · Rebalance Unit-Gate Shard 3/3 From Measured JUnit Timings (Pins Only; No Workflow Change)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16255
- **Branch:** fix/unit-gate-shard3-rebalance
- **PR:** #16263, #16278, #16287, #16338, #16366
- **Paths:** see #16263
- **Started:** 2026-12-05
- **Last verified:** 2026-12-07 (`0cccf0ac`; collated from changes/16255-scope-golf-simulator-session-state-to-th.md)
- **Summary:** Rebalance unit-gate shard 3/3 from measured JUnit timings (pins only; no workflow change)
- **Next step:** Independent exact-head review by a non-Qwen provider, then arm

### DL-#16202 · Every Registered Calculator Request Rejects NaN and Infinity and the 422 Body Stays JSON-Safe Instead of Becoming an HTTP 500; Calc_Backend Converges on Tools (Registry, Agent_Api, Syngas-Compression and Water-Vapor-Pressure Routers Ported) With Vendor/Ud-Tools Bumped; Pairs Tools#6237

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16202
- **Branch:** merged via #16206
- **PR:** #16206, #16284
- **Paths:** see #16206
- **Started:** 2026-12-04
- **Last verified:** 2026-12-08 (`12254c3c`; collated from changes/16202-mount-pressure-drop-v2-on-the-shared-cal.md)
- **Summary:** every registered calculator request rejects NaN and Infinity and the 422 body stays JSON-safe instead of becoming an HTTP 500; calc_backend converges on Tools (registry, agent_api, syngas-compression and water-vapor-pressure routers ported) with vendor/ud-tools bumped; pairs Tools#6237
- **Next step:** Shipped in PR #16206.

### DL-#15278 · Trail Hand Open-Space Measure (Qa.Open_Space_Gaps_m) With a No-Regression Ceiling at the Measured 8.73 mm Median; the Owner's More-Closed Target Stays Open

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15278
- **Branch:** claude/trail-open-space-15278
- **PR:** #16233
- **Paths:** see #16233
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`a47c8c53`; collated from changes/15278-trail-hand-open-space-measure-qa-open-sp.md)
- **Summary:** Trail hand open-space measure (qa.open_space_gaps_m) with a no-regression ceiling at the measured 8.73 mm median; the owner's more-closed target stays open
- **Next step:** Close the trail hand further once the owner rules on the corrective skin travel limit (#15270)

### DL-#15124 · Grip_Build: ClubSDF.Signed_Distance_Capsule Returns the Minimum (Nearest) Clearance, Not the Maximum; GB2 Builder Version Gb2-0.1.1 and GB3 Golden Joint Digests Regenerated on Linux

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15124
- **Branch:** merged via #16247
- **PR:** #16247, #16296
- **Paths:** see #16247
- **Started:** 2026-12-04
- **Last verified:** 2026-12-06 (`1d4833f1`; collated from changes/15124-engine-free-lead-hand-chain-curls-each-f.md)
- **Summary:** grip_build: ClubSDF.signed_distance_capsule returns the minimum (nearest) clearance, not the maximum; GB2 builder version gb2-0.1.1 and GB3 golden joint digests regenerated on Linux
- **Next step:** Shipped in PR #16247.

### DL-#15122 · Product Owner Roadmap (Docs/Project/ROADMAP.md) and Grip Hold-On and Fly-Off PRD for Epic #15122

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15122
- **Branch:** merged via #16107
- **PR:** #16107
- **Paths:** see #16107
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`4dc4c19a`; collated from changes/15122-product-owner-roadmap-docs-project-roadm.md)
- **Summary:** Product Owner roadmap (docs/project/ROADMAP.md) and grip hold-on and fly-off PRD for epic #15122
- **Next step:** Shipped in PR #16107.

### DL-#12737 · SPN-0B Extraction Blocks Name Their Locator and Access Channel; a Test Fails Closed on Verified Blocks Without Rows or a Primary Channel

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #12737
- **Branch:** merged via #16250
- **PR:** #16250, #16291, #16298
- **Paths:** see #16250
- **Started:** 2026-12-04
- **Last verified:** 2026-12-06 (`f934961d`; collated from changes/12737-transcribe-bruno-2015-supplemental-table.md)
- **Summary:** SPN-0b extraction blocks name their locator and access channel; a test fails closed on verified blocks without rows or a primary channel
- **Next step:** Shipped in PR #16250.

### DL-#12755 · SPN-8C: Pure Regional-Fraction Comparison, Redacted OpenSim Bruno Report Helper, TDD Tests, and spn-8c.tex Status Update

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #12755
- **Branch:** merged via #16242
- **PR:** #16242
- **Paths:** see #16242
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`3e385281`; collated from changes/12755-spn-8c-pure-regional-fraction-comparison.md)
- **Summary:** SPN-8c: pure regional-fraction comparison, redacted OpenSim Bruno report helper, TDD tests, and spn-8c.tex status update
- **Next step:** Shipped in PR #16242.

### DL-#12724 · NSX-95 Strategy Section Serializer Reports Reversals, Hold-Out Status and S1-S12 Catalogue Coverage (Ranked, Excluded or Not Evaluated With a Reason)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #12724
- **Branch:** merged via #16251
- **PR:** #16251
- **Paths:** see #16251
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`5b1f4ac8`; collated from changes/12724-nsx-95-strategy-section-serializer-repor.md)
- **Summary:** NSX-95 strategy section serializer reports reversals, hold-out status and S1-S12 catalogue coverage (ranked, excluded or not evaluated with a reason)
- **Next step:** Shipped in PR #16251.

### DL-#12723 · NSX-94 Trade-Off Report: The Myosuite Row Is Regenerated From the Pinned Myoelbow Model With Its SHA-256 and MuJoCo Version, and the Hand-Written MJCF Stand-In Is Removed (Fail Closed)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #12723
- **Branch:** merged via #16248
- **PR:** #16248
- **Paths:** see #16248
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`9d171007`; collated from changes/12723-nsx-94-trade-off-report-the-myosuite-row.md)
- **Summary:** NSX-94 trade-off report: the myosuite row is regenerated from the pinned myoelbow model with its SHA-256 and MuJoCo version, and the hand-written MJCF stand-in is removed (fail closed)
- **Next step:** Shipped in PR #16248.

### DL-#14561 · Continuation Report Flags Rungs Binding on Assumed (Uncited) Limits and Lists Joints Whose ROM Is Unchecked

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #14561
- **Branch:** merged via #16246
- **PR:** #16246, #16292
- **Paths:** see #16246
- **Started:** 2026-12-04
- **Last verified:** 2026-12-06 (`87face22`; collated from changes/14561-warm-start-last-accepted-rung.md)
- **Summary:** Continuation report flags rungs binding on assumed (uncited) limits and lists joints whose ROM is unchecked
- **Next step:** Shipped in PR #16246.

### DL-#16201 · Thermal-Profile Fails Closed (422) on Temperatures Below Absolute Zero or an Unknown Power_Profile Instead of Integrating Them; Pairs Tools#6239

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16201
- **Branch:** merged via #16204
- **PR:** #16204
- **Paths:** see #16204
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`f32c2c11`; collated from changes/16201-thermal-profile-fails-closed-422-on-temp.md)
- **Summary:** thermal-profile fails closed (422) on temperatures below absolute zero or an unknown power_profile instead of integrating them; pairs Tools#6239
- **Next step:** Shipped in PR #16204.

### DL-#16200 · Syngas-Water Fails Closed (422 UNKNOWN_OPTION) on an Unknown Composition_Key or Method Instead of Silently Substituting Typical_Syngas or Auto; Pairs Tools#6238

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16200
- **Branch:** merged via #16203
- **PR:** #16203
- **Paths:** see #16203
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`7352bbe8`; collated from changes/16200-syngas-water-fails-closed-422-unknown-op.md)
- **Summary:** syngas-water fails closed (422 UNKNOWN_OPTION) on an unknown composition_key or method instead of silently substituting typical_syngas or auto; pairs Tools#6238
- **Next step:** Shipped in PR #16203.

### DL-#16020 · Add React/Three.Js Dynamic ISP Ribbon, Serialized ADR-0052 MacKenzie Arrow Glyphs, and a Live Readout HUD With Clamped Counts.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16020
- **Branch:** merged via #16027
- **PR:** #16027, #16288
- **Paths:** see #16027
- **Started:** 2026-12-04
- **Last verified:** 2026-12-06 (`f09528b7`; collated from changes/16020-mount-the-dynamic-isp-ribbon-mackenzie-f.md)
- **Summary:** Add React/Three.js dynamic ISP ribbon, serialized ADR-0052 MacKenzie arrow glyphs, and a live readout HUD with clamped counts.
- **Next step:** Shipped in PR #16027.

### DL-#16012 · CF/CP WP-2: Preregister the Work-Ledger Closure Budget, Gate the Audit on the Residual It Computes, and Give the Attrition Audit a Verdict.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16012
- **Branch:** merged via #16029
- **PR:** #16029
- **Paths:** see #16029
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`6c7f77be`; collated from changes/16012-cf-cp-uncertainty-ledger.md)
- **Summary:** CF/CP WP-2: preregister the work-ledger closure budget, gate the audit on the residual it computes, and give the attrition audit a verdict.
- **Next step:** Shipped in PR #16029.

### DL-#15800 · Pilot Shareable React 2D Comparison Viewer and Allowlisted Fixture for AffineDrift Replay

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15800
- **Branch:** merged via #16037
- **PR:** #16037
- **Paths:** see #16037
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`4e6bfa3e`; collated from changes/15800-affinedrift-react-compare-viewer.md)
- **Summary:** Pilot shareable React 2D comparison viewer and allowlisted fixture for AffineDrift replay
- **Next step:** Shipped in PR #16037.

### DL-#15289 · Limit Cumulative Marker Placement Displacement Across All Placement Passes via --Placement-Max-Total-Move-m.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15289
- **Branch:** merged via #16039
- **PR:** #16039
- **Paths:** see #16039
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`b7b389b8`; collated from changes/15289-placement-max-total-move.md)
- **Summary:** Limit cumulative marker placement displacement across all placement passes via --placement-max-total-move-m.
- **Next step:** Shipped in PR #16039.

### DL-#15123 · Grip_Spec Force-Literal Guard Now Checks Every Module in the Package (No Allow-List Skip) and Catches Signed Literals

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15123
- **Branch:** merged via #16234
- **PR:** #16234
- **Paths:** see #16234
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`4c483d26`; collated from changes/15123-grip-spec-force-literal-guard-now-checks.md)
- **Summary:** grip_spec force-literal guard now checks every module in the package (no allow-list skip) and catches signed literals
- **Next step:** Shipped in PR #16234.

### DL-#3125 · Trim AGENTS.md to the 3,000-Word Fleet Budget Under Repository_Management#3125 Lever 4, Moving Detail to Docs Pages.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #3125
- **Branch:** merged via #16135, #16137
- **PR:** #16135, #16137
- **Paths:** see #16135
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`e34c6fb2`; collated from changes/3125-drop-agents-md-size-gate.md)
- **Shipped:** 2026-12-03
- **Summary:** Trim AGENTS.md to the 3,000-word fleet budget under Repository_Management#3125 Lever 4, moving detail to docs pages.
- **Next step:** Shipped in PR #16135, #16137 (merged 2026-12-03).

### DL-#16184 · Check the Inertia Triangle Inequality on Principal Moments so a Rotated Non-Physical Tensor Is Rejected. Pairs Tools #6228.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16184
- **Branch:** merged via #16188
- **PR:** #16188
- **Paths:** see #16188
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`765b1014`; collated from changes/16184-check-the-inertia-triangle-inequality-on.md)
- **Shipped:** 2026-12-03
- **Summary:** Check the inertia triangle inequality on principal moments so a rotated non-physical tensor is rejected. Pairs Tools #6228.
- **Next step:** Shipped in PR #16188 (merged 2026-12-03).

### DL-#16157 · Repair Dead Rust Dispatch in Fsp_Integration (Top-Level Upstream_Physics Import) and Inverse_Dyn_Pinocchio (Native Inverse_Dynamics Outer Loop); Delete Dead Muscle_Equilibrium Dispatch (Python Newton Root Beats Crate Secant Tolerance)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16157
- **Branch:** merged via #16161
- **PR:** #16161
- **Paths:** see #16161
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`16da73b2`; collated from changes/16157-repair-dead-rust-dispatch-in-fsp-integra.md)
- **Shipped:** 2026-12-03
- **Summary:** Repair dead Rust dispatch in fsp_integration (top-level upstream_physics import) and inverse_dyn_pinocchio (native inverse_dynamics outer loop); delete dead muscle_equilibrium dispatch (Python Newton root beats crate secant tolerance)
- **Next step:** Shipped in PR #16161 (merged 2026-12-03).

### DL-#16152 · ADR-0062 Locks Canonical Zvcf/2 (H B Tau), Ztcf/1, Zvbl/1, Zvcp/1, Affine Drift/Control Sub-Components and the Engine Capability Contract (P0)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16152
- **Branch:** merged via #16154, #16156, #16185, #16225, #16228, #16183, #16186
- **PR:** #16154, #16156, #16185, #16225, #16228, #16183, #16186, #16227, #16205
- **Paths:** see #16154
- **Started:** 2026-12-04
- **Last verified:** 2026-12-05 (`db9d9681`; collated from changes/16152-p2-pinocchio-ztcf-joint-damping.md)
- **Shipped:** 2026-12-04
- **Summary:** ADR-0062 locks canonical zvcf/2 (H B tau), ztcf/1, zvbl/1, zvcp/1, affine drift/control sub-components and the engine capability contract (P0)
- **Next step:** Shipped in PR #16154, #16156, #16185, #16225, #16228, #16183, #16186 (merged 2026-12-04).

### DL-#16139 · Check Reviewed Test Retirements at PR Time and Rebalance Three Unit Shards

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16139
- **Branch:** merged via #16140
- **PR:** #16140
- **Paths:** see #16140
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`874c01c2`; collated from changes/16139-check-reviewed-test-retirements-at-pr-ti.md)
- **Shipped:** 2026-12-02
- **Summary:** Check Reviewed Test Retirements at PR Time and Rebalance Three Unit Shards
- **Next step:** Shipped in PR #16140 (merged 2026-12-02).

### DL-#16120 · ImpactForce.at_Address Now Takes the Lane Calibrated Ground Plane and Rejects a Replay Ball Whose Implied Tee Height Leaves the Legal Range 0 to 101.6 mm, Naming the Measured Height; Pipeline Replay Passes Lane.Ground.Height_m and the Same-Input Closed Loop Resolves Contact.Ground.Height_m From the Run Spec, Refusing an Uncalibrated Plane (TDD, Bounds Mutation-Probed)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16120
- **Branch:** merged via #16123
- **PR:** #16123
- **Paths:** see #16123
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`654dc757`; collated from changes/16120-impactforce-at-address-now-takes-the-lan.md)
- **Shipped:** 2026-12-01
- **Summary:** ImpactForce.at_address now takes the lane calibrated ground plane and rejects a replay ball whose implied tee height leaves the legal range 0 to 101.6 mm, naming the measured height; pipeline replay passes lane.ground.height_m and the same-input closed loop resolves contact.ground.height_m from the run spec, refusing an uncalibrated plane (TDD, bounds mutation-probed)
- **Next step:** Shipped in PR #16123 (merged 2026-12-01).

### DL-#16117 · Club_Forces Showcase Clips Request the Strict Pinocchio ZTCF/ZVCF Audit and the Manifest Records It per Clip (Schema V2)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16117
- **Branch:** merged via #16122
- **PR:** #16122
- **Paths:** see #16122
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`e1a58594`; collated from changes/16117-club-forces-showcase-clips-request-the-s.md)
- **Shipped:** 2026-12-01
- **Summary:** club_forces showcase clips request the strict Pinocchio ZTCF/ZVCF audit and the manifest records it per clip (schema v2)
- **Next step:** Shipped in PR #16122 (merged 2026-12-01).

### DL-#16116 · Qc Trace Frame-Gap Check Forgives at Most 2 Ulp of the Largest Reported Stamp, so Exact 60 Fps Clips No Longer Read as Dropped Frames

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16116
- **Branch:** merged via #16121
- **PR:** #16121
- **Paths:** see #16121
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`0c830b9d`; collated from changes/16116-qc-trace-frame-gap-check-forgives-at-mos.md)
- **Shipped:** 2026-12-01
- **Summary:** qc trace frame-gap check forgives at most 2 ulp of the largest reported stamp, so exact 60 fps clips no longer read as dropped frames
- **Next step:** Shipped in PR #16121 (merged 2026-12-01).

### DL-#16113 · PR-1 of 16112: Stature-Scaled GripSpec Landmarks and Seating Lines, Bounded Roll-Independent Wrist-Set Prior, Generic Weak/Neutral/Strong Overlap Presets With Address V-Rays Measured Against Chin and Right-Eye Landmarks

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16113
- **Branch:** merged via #16115
- **PR:** #16115
- **Paths:** src/shared/python/grip_spec/landmarks.py,src/shared/python/grip_spec/wrist_set.py,src/shared/python/grip_spec/overlap.py,tests/unit/grip_spec
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`fc7d6595`; collated from changes/16113-grip-landmarks-wrist-set-overlap-presets.md)
- **Shipped:** 2026-12-01
- **Summary:** PR-1 of 16112: stature-scaled GripSpec landmarks and seating lines, bounded roll-independent wrist-set prior, generic weak/neutral/strong overlap presets with address V-rays measured against chin and right-eye landmarks
- **Next step:** Shipped in PR #16115 (merged 2026-12-01).

### DL-#16109 · Native_Viewer_Export Verifies Strict Exporter Wiring at the Run_Export Entry Point and Aborts on a Legacy Grip or Norm_Share Fallback.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16109
- **Branch:** merged via #16125, #16119, #16132
- **PR:** #16125, #16119, #16132
- **Paths:** see #16125
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`9c733ca9`; collated from changes/16109-telemetry-sidecar-frame-loop.md)
- **Shipped:** 2026-12-01
- **Summary:** native_viewer_export verifies strict exporter wiring at the run_export entry point and aborts on a legacy grip or norm_share fallback.
- **Next step:** Shipped in PR #16125, #16119, #16132 (merged 2026-12-01).

### DL-#16097 · Full_Body_Mjcf Gains Club_Hand_Partition so the Compiled MuJoCo Club Subtree Carries the Sourced Club Inertial Instead of Club Plus Welded Hands, and the 2000 Titleist 975D / Dynamic Gold X100 Driver Is Registered as a Sourced ClubSpec Restatement

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16097
- **Branch:** merged via #16098
- **PR:** #16098, #16308
- **Paths:** src/engines/physics_engines/mujoco/python/full_body_mjcf.py,src/shared/python/motion_matching/club_models.py,src/shared/python/biomechanics/club_inertia_partition.py,src/shared/python/model_appearance/player_models.py,src/shared/python/model_appearance/player_stature.py,tests/unit/engines/mujoco/test_full_body_mjcf_club_partition.py
- **Started:** 2026-12-04
- **Last verified:** 2026-12-06 (`42c2edcc`; collated from changes/16097-compile-the-titleist-975d-at-its-sourced.md)
- **Shipped:** 2026-12-01
- **Summary:** full_body_mjcf gains club_hand_partition so the compiled MuJoCo club subtree carries the sourced club inertial instead of club plus welded hands, and the 2000 Titleist 975D / Dynamic Gold X100 driver is registered as a sourced ClubSpec restatement
- **Next step:** Shipped in PR #16098 (merged 2026-12-01).

### DL-#16073 · Extract the Five Mandated Visual-QC Keyframes in the Tiger 2000 Render Path and Record the Measured Five-Keyframe QC Result, Which Does Not Satisfy the Delivery Gate

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16073
- **Branch:** merged via #16126, #16074, #16108
- **PR:** #16126, #16074, #16108
- **Paths:** see #16126
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`0e04c12f`; collated from changes/16073-repair-16073-post-merge-facing-residuals.md)
- **Shipped:** 2026-12-01
- **Summary:** extract the five mandated visual-QC keyframes in the Tiger 2000 render path and record the measured five-keyframe QC result, which does not satisfy the delivery gate
- **Next step:** Shipped in PR #16126, #16074, #16108 (merged 2026-12-01).

### DL-#16042 · Let a Fit Preview Opt Into a Verified VFS Visual Package

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16042
- **Branch:** merged via #16083
- **PR:** #16083
- **Paths:** see #16083
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`5c95d776`; collated from changes/16042-let-a-fit-preview-opt-into-a-verified-vfs.md)
- **Shipped:** 2026-11-30
- **Summary:** Let a fit preview opt into a verified VFS visual package
- **Next step:** Shipped in PR #16083 (merged 2026-11-30).

### DL-#15987 · Add Complete-Roster Golfer Digest CLI With Independent Export Determinism Checks

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15987
- **Branch:** merged via #16008, #16077
- **PR:** #16008, #16077
- **Paths:** scripts/finalize_golfer_delivery.py,scripts/golfer_reviewed_digest.py,tests/unit/model_appearance/test_finalize_golfer_delivery.py,tests/unit/model_appearance/test_golfer_reviewed_digest.py,docs/development/golfer-delivery.md
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`4255ef50`; collated from changes/15987-scope-the-reviewed-digest-scratch-root-m.md)
- **Shipped:** 2026-11-30
- **Summary:** Add complete-roster golfer digest CLI with independent export determinism checks
- **Next step:** Shipped in PR #16008, #16077 (merged 2026-11-30).

### DL-#15984 · Print Scratch Golfer Delivery Output and Validate Failure Paths

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15984
- **Branch:** merged via #15985, #16076
- **PR:** #15985, #16076
- **Paths:** scripts/prepare_golfer_delivery.py,tests/unit/model_appearance/test_prepare_golfer_delivery.py
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`a9b46446`; collated from changes/15984-scratch-output-path-resolved.md)
- **Shipped:** 2026-11-30
- **Summary:** Print scratch golfer delivery output and validate failure paths
- **Next step:** Shipped in PR #15985, #16076 (merged 2026-11-30).

### DL-#15973 · Scratch Delivery Runner Labels Optional Import Verification as Verified or Not_Run in the Manifest and Defaults MUJOCO_GL to a Platform-Valid Backend.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15973
- **Branch:** merged via #16075, #15974
- **PR:** #16075, #15974
- **Paths:** scripts/prepare_golfer_delivery.py,tests/unit/model_appearance/test_prepare_golfer_delivery.py,docs/development/golfer-delivery.md
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`9140feb2`; collated from changes/15973-preserve-private-golfer-delivery-runner.md)
- **Shipped:** 2026-11-30
- **Summary:** Scratch delivery runner labels optional import verification as verified or not_run in the manifest and defaults MUJOCO_GL to a platform-valid backend.
- **Next step:** Shipped in PR #16075, #15974 (merged 2026-11-30).

### DL-#15899 · Add Portable Source-Attributed Golfer Delivery Bundle Packager and Verifier (#15899, Epic #15894)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15899
- **Branch:** merged via #16086
- **PR:** #16086
- **Paths:** see #16086
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`60d2c26c`; collated from changes/15899-add-portable-source-attributed-golfer-de.md)
- **Shipped:** 2026-11-30
- **Summary:** Add portable source-attributed golfer delivery bundle packager and verifier (#15899, epic #15894)
- **Next step:** Shipped in PR #16086 (merged 2026-11-30).

### DL-#15849 · Refine Five Historical Golfer Faces and Hair From Portrait References While Preserving Physical Models.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15849
- **Branch:** merged via #16093
- **PR:** #16093
- **Paths:** src/config/player_appearance_presets.json,scripts/refresh_player_skins.py,assets/player_models/legends,docs/development/legend-portrait-revision.tex
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`930809cf`; collated from changes/15849-refine-legend-portraits.md)
- **Shipped:** 2026-11-30
- **Summary:** Refine five historical golfer faces and hair from portrait references while preserving physical models.
- **Next step:** Shipped in PR #16093 (merged 2026-11-30).

### DL-#15837 · Score the Markerless Null Baseline on the Same Population as the Candidate

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15837
- **Branch:** merged via #15917, #15844, #16141, #16155, #15951, #15950, #15877, #15876, #15878, #15885, #15890
- **PR:** #15917, #15844, #16141, #16155, #15951, #15950, #15877, #15876, #15878, #15885, #15890, #16289, #16302, #16306
- **Paths:** see #15917
- **Started:** 2026-12-04
- **Last verified:** 2026-12-06 (`7fed07fb`; collated from changes/15837-side-by-side-pixel-reprojection.md)
- **Shipped:** 2026-12-03
- **Summary:** Score the markerless null baseline on the same population as the candidate
- **Next step:** independent exact-head review.

### DL-#15793 · Freeze MuJoCo Canonical-V2 / Capture-A Reference Fixture Schema and Integrity Checks (A1)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15793
- **Branch:** merged via #15934, #15842, #15931, #15990, #15994, #16209, #16212
- **PR:** #15934, #15842, #15931, #15990, #15994, #16209, #16212
- **Paths:** see #15934
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`ec4bbf74`; collated from changes/15793-a5-track-b-mass-inertia-delta.md)
- **Shipped:** 2026-12-03
- **Summary:** Freeze MuJoCo canonical-v2 / capture-A reference fixture schema and integrity checks (A1)
- **Next step:** Shipped in PR #15934, #15842, #15931, #15990, #15994, #16209, #16212 (merged 2026-12-03).

### DL-#15693 · Add Slice 5 Null-Space Strategy Energy/Momentum Ledger Comparison on #15494 Bundles; Remediated Exact-Head Review Findings (Ranking Restricted to Complete Rows, Provenance Carried Into Metrics Output, _Max_Res/_Ang_Imp Fail-Closed Guards Pinned by Tests)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15693
- **Branch:** merged via #16007
- **PR:** #16007
- **Paths:** src/shared/python/physics/energy_ledger_nullspace_comparison.py,tests/unit/physics/test_energy_ledger_nullspace_comparison_15693.py,docs/shared_tools/divergence_inventory.v2.jsonl
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`6fb8e2a1`; collated from changes/15693-energy-ledger-nullspace-comparison.md)
- **Shipped:** 2026-12-03
- **Summary:** Add Slice 5 null-space strategy energy/momentum ledger comparison on #15494 bundles; remediated exact-head review findings (ranking restricted to complete rows, provenance carried into metrics output, _max_res/_ang_imp fail-closed guards pinned by tests)
- **Next step:** Shipped in PR #16007 (merged 2026-12-03).

### DL-#15671 · Adds the Content-Hash Dedupe Verdict to the Legacy Spec Inventory: Each Duplicate Is Classified Bundle-Pinned or Reclaimable, Assert_Removal_Safe Fails Closed on Bundle Copies, and Find_Unscanned_Spec_Paths Proves the Inventory Roots Are Complete (27 Copies, 2 Clusters, 58190 Bytes Pinned, 0 Reclaimable)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15671
- **Branch:** merged via #16087, #16032
- **PR:** #16087, #16032
- **Paths:** see #16087
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`346a560d`; collated from changes/15671-legacy-spec-inventory-dedupe.md)
- **Shipped:** 2026-11-30
- **Summary:** Adds the content-hash dedupe verdict to the legacy spec inventory: each duplicate is classified bundle-pinned or reclaimable, assert_removal_safe fails closed on bundle copies, and find_unscanned_spec_paths proves the inventory roots are complete (27 copies, 2 clusters, 58190 bytes pinned, 0 reclaimable)
- **Next step:** Shipped in PR #16087, #16032 (merged 2026-11-30).

### DL-#16210 · BodyParameters to_Dict/From_Dict Keep Segment Overrides and Fail Closed on Malformed Ones (Pair of Tools #6215)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16210
- **Branch:** merged via #16211
- **PR:** #16211
- **Paths:** see #16211
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`ddefe459`; collated from changes/16210-bodyparameters-to-dict-from-dict-keep-se.md)
- **Summary:** BodyParameters to_dict/from_dict keep segment overrides and fail closed on malformed ones (pair of Tools #6215)
- **Next step:** Shipped in PR #16211.

### DL-#16190 · Humanoid Model Rejects Non-Tree Joint Graphs Instead of Hanging, and Support Polygons Reject Non-Finite Points and Vertices Instead of Reporting Infinite Stability Margin. Ports Tools #6216.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16190
- **Branch:** merged via #16213
- **PR:** #16213
- **Paths:** see #16213
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`cf2a7860`; collated from changes/16190-humanoid-model-rejects-non-tree-joint-gr.md)
- **Summary:** Humanoid model rejects non-tree joint graphs instead of hanging, and support polygons reject non-finite points and vertices instead of reporting infinite stability margin. Ports Tools #6216.
- **Next step:** Shipped in PR #16213.

### DL-#16189 · Humanoid PhysicsValidator Rejects Non-Finite Inertia and Principal-Moment Triangle-Inequality Violations as Errors Instead of Passing Them With a Warning. Ports Tools #6217.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16189
- **Branch:** merged via #16216
- **PR:** #16216
- **Paths:** see #16216
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`f7b4d011`; collated from changes/16189-humanoid-physicsvalidator-rejects-non-fi.md)
- **Summary:** Humanoid PhysicsValidator rejects non-finite inertia and principal-moment triangle-inequality violations as errors instead of passing them with a warning. Ports Tools #6217.
- **Next step:** Shipped in PR #16216.

### DL-#16176 · Bound Checkout Depth in Pr-Size and Docs-Quality-Gate so the Advisory Jobs Stop Timing Out on Full-History Clones

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16176
- **Branch:** merged via #16176
- **PR:** #16176
- **Paths:** see #16176
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`b1524666`; collated from changes/16176-ci-shallow-checkout.md)
- **Summary:** Bound checkout depth in pr-size and docs-quality-gate so the advisory jobs stop timing out on full-history clones
- **Next step:** Shipped in PR #16176.

### DL-#16164 · Reject NaN and Infinite Body Measurements and Scale Factors in Humanoid Body Parameters (Pair of Tools#6208)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16164
- **Branch:** merged via #16165
- **PR:** #16165
- **Paths:** see #16165
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`ce511e88`; collated from changes/16164-reject-nan-and-infinite-body-measurement.md)
- **Summary:** Reject NaN and infinite body measurements and scale factors in humanoid body parameters (pair of Tools#6208)
- **Next step:** Shipped in PR #16165.

### DL-#16158 · Unit Gate: Split the Grooming Native-Physics Test Into One Item per Player so the 60 s Thread Timeout Stops Killing Xdist Workers

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16158
- **Branch:** merged via #16160
- **PR:** #16160
- **Paths:** see #16160
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`d47c662e`; collated from changes/16158-unit-gate-split-the-grooming-native-phys.md)
- **Summary:** Unit gate: split the grooming native-physics test into one item per player so the 60 s thread timeout stops killing xdist workers
- **Next step:** Shipped in PR #16160.

### DL-#16148 · Test_Myosuite_Engine Installs Its Fake Mujoco With Patch.Dict so the Real Module Is Restored Instead of Popped, and an Autouse Guard Fails Any Test There That Leaves Sys.Modules Mujoco Changed; This Removes the Root Cause of the Order-Dependent #16133/#16145 Worker-Test Failures.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16148
- **Branch:** merged via #16149
- **PR:** #16149
- **Paths:** see #16149
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`5bcb1a52`; collated from changes/16148-myosuite-mujoco-module-leak.md)
- **Summary:** test_myosuite_engine installs its fake mujoco with patch.dict so the real module is restored instead of popped, and an autouse guard fails any test there that leaves sys.modules mujoco changed; this removes the root cause of the order-dependent #16133/#16145 worker-test failures.
- **Next step:** Shipped in PR #16149.

### DL-#16145 · Fix the Telemetry Sidecar Worker Tests' Stale Mujoco Module Patch (Same Defect as #16133) and Add a Deterministic Sys.Modules Swap Regression Check.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16145
- **Branch:** merged via #16146
- **PR:** #16146
- **Paths:** see #16146
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`d4dc6019`; collated from changes/16145-telemetry-sidecar-stale-mujoco.md)
- **Summary:** Fix the telemetry sidecar worker tests' stale mujoco module patch (same defect as #16133) and add a deterministic sys.modules swap regression check.
- **Next step:** Shipped in PR #16146.

### DL-#16143 · UD-Only _Contracts_Validators Twin Rejects Non-Finite Require_Positive/Require_Unit_Vector Input and Honors WARN (Log and Continue)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16143
- **Branch:** merged via #16182
- **PR:** #16182, #16222, #16144
- **Paths:** see #16182
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`7ea985b9`; collated from changes/16143-reject-non-finite-physics-contract-input.md)
- **Summary:** UD-only _contracts_validators twin rejects non-finite require_positive/require_unit_vector input and honors WARN (log and continue)
- **Next step:** Shipped in PR #16182.

### DL-#16138 · Clear Seven More 2026-12-31 Architecture-Budget Waivers: Torque Overlay Options, Export Context, Screenshot Validator Extracts

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16138
- **Branch:** merged via #16166
- **PR:** #16166, #16179, #16181, #16178, #16180, #16177, #16175, #16171, #16174, #16172, #16168, #16169, #16167, #16170
- **Paths:** see #16166
- **Started:** 2026-12-04
- **Last verified:** 2026-12-05 (`76844a4f`; collated from changes/16138-clear-two-2026-12-31-crocoddyl-solve-swi.md)
- **Summary:** Clear seven more 2026-12-31 architecture-budget waivers: torque overlay options, export context, screenshot validator extracts
- **Next step:** Shipped in PR #16166.

### DL-#16133 · Fix the E2e Grip-Projection Worker Test's Stale Mujoco Module Patch and Add a Deterministic Sys.Modules Swap Regression Check.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16133
- **Branch:** merged via #16134
- **PR:** #16134, #16033
- **Paths:** see #16134
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`5f3ed5c3`; collated from changes/16133-telemetry-sidecar-worker-order-dependence.md)
- **Summary:** Fix the e2e grip-projection worker test's stale mujoco module patch and add a deterministic sys.modules swap regression check.
- **Next step:** Shipped in PR #16134.

### DL-#16082 · Wire the Closed-Loop Dual-Grip Projection Into the Native_Viewer_Export MuJoCo Worker Behind --Closed-Loop-Grip (#16082).

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16082
- **Branch:** merged via #16114
- **PR:** #16114, #16111, #16090, #16127, #16095, #16099, #16094, #16085, #16084, #16092, #16110, #16091, #16131
- **Paths:** see #16114
- **Started:** 2026-12-04
- **Last verified:** 2026-12-05 (`e4caa046`; collated from changes/16082-impulse-ramp-filter.md)
- **Summary:** Wire the closed-loop dual-grip projection into the native_viewer_export MuJoCo worker behind --closed-loop-grip (#16082).
- **Next step:** Shipped in PR #16114.

### DL-#16066 · Add Stage B3 PR 1 Fresh-Process Production Export Harness, Driver_V2_Bundle SHA-256 Pinning, and Anti-Mock QC Ratchet.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16066
- **Branch:** merged via #16103
- **PR:** #16103, #16104, #16105, #16102, #16101
- **Paths:** see #16103
- **Started:** 2026-12-04
- **Last verified:** 2026-12-07 (`20fed9ae`; collated from changes/16066-pr4-pixel-flicker-gate.md)
- **Summary:** Add Stage B3 PR 1 fresh-process production export harness, driver_v2_bundle SHA-256 pinning, and anti-mock QC ratchet.
- **Next step:** Shipped in PR #16103.

### DL-#16065 · Enforce --Shard Adoption for Divergence Inventory and Fix Load_Merged/Prettier Gaps

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16065
- **Branch:** merged via #16173
- **PR:** #16173, #16072
- **Paths:** see #16173
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`16e09f64`; collated from changes/16065-shard-the-divergence-inventory-into-per.md)
- **Summary:** Enforce --shard adoption for divergence inventory and fix load_merged/Prettier gaps
- **Next step:** Shipped in PR #16173.

### DL-#16057 · Wire Hand_Load_Nullspace Min_Cancellation and Strict Pinocchio ZTCF/ZVCF Into 3D MuJoCo OverlayFeed.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16057
- **Branch:** merged via #16064
- **PR:** #16064, #16071, #16068
- **Paths:** see #16064
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`0ec5951e`; collated from changes/16057-swing-plane-overlays-and-min-cancel.md)
- **Summary:** Wire hand_load_nullspace min_cancellation and strict Pinocchio ZTCF/ZVCF into 3D MuJoCo OverlayFeed.
- **Next step:** Shipped in PR #16064.

### DL-#16056 · Fix(Tiger_2000): Facing-Gated Profile Camera and Measured Skeleton Overlay

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16056
- **Branch:** merged via #16070
- **PR:** #16070, #16059, #16069
- **Paths:** see #16070
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`8bd97717`; collated from changes/16056-tiger-broadcast-facing-and-aligned-overlay.md)
- **Summary:** fix(tiger_2000): facing-gated profile camera and measured skeleton overlay
- **Next step:** Shipped in PR #16070.

### DL-#16055 · Pin the Driver_V2_Bundle Lead-Foot Unloading and the Post-Impact Lead-Side CoP Shift as #16055 Defect-2 Evidence, With a Net-CoP Load-Weighted Centroid Invariant on the Real Bundle

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16055
- **Branch:** merged via #16100
- **PR:** #16100, #16067, #16293, #16365
- **Paths:** see #16100
- **Started:** 2026-12-04
- **Last verified:** 2026-12-07 (`9572a449`; collated from changes/16055-wire-the-source-bundle-s-ball-impact-pla.md)
- **Summary:** Pin the driver_v2_bundle lead-foot unloading and the post-impact lead-side CoP shift as #16055 defect-2 evidence, with a net-CoP load-weighted centroid invariant on the real bundle
- **Next step:** Shipped in PR #16100.

### DL-#16054 · Eliminate Real GRF/Force/Torque Arrow Flicker on Exported Driver_V2_Bundle Renders by Fixing Hysteresis Absent-State Tracking, Raw Floor Clamping, Short-Burst Deglitching, and Extra_Arrows Interpolation

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16054
- **Branch:** merged via #16061
- **PR:** #16061, #16294
- **Paths:** see #16061
- **Started:** 2026-12-04
- **Last verified:** 2026-12-06 (`45b29002`; collated from changes/16054-band-limit-exported-grf-and-torque-arrow.md)
- **Summary:** Eliminate real GRF/force/torque arrow flicker on exported driver_v2_bundle renders by fixing hysteresis absent-state tracking, raw floor clamping, short-burst deglitching, and extra_arrows interpolation
- **Next step:** Shipped in PR #16061.

### DL-#16021 · Add Pure-Python ISP Mesh Builders and SwingPlaneTab Visual Mode Selector (Epic #16015)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16021
- **Branch:** merged via #16025
- **PR:** #16025, #16078
- **Paths:** see #16025
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`e16d2643`; collated from changes/16021-wire-isp-scene-v1-into-swingplanetab-via.md)
- **Summary:** Add pure-Python ISP mesh builders and SwingPlaneTab visual mode selector (Epic #16015)
- **Next step:** Shipped in PR #16025.

### DL-#16019 · Add Isp_Scene.V1 TypeScript Parser/Transforms, Static Three.Js ISP Views (Disc, Wedge Arc, Kwon FSP Quad), Fixture, and Vitest Coverage.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16019
- **Branch:** merged via #16026
- **PR:** #16026
- **Paths:** see #16026
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`41ae2028`; collated from changes/16019-isp-static-views-ui.md)
- **Summary:** Add isp_scene.v1 TypeScript parser/transforms, static Three.js ISP views (disc, wedge arc, Kwon FSP quad), fixture, and Vitest coverage.
- **Next step:** Shipped in PR #16026.

### DL-#16018 · Complete WP-3: Isp_Scene.V1 AC Overlay Fields (Wedge Bounds, Lateral Ribbon Edges, FspResult MD-MF Window) With a Fourth Pinned Fixture and Export-vs-Fixture Validation.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16018
- **Branch:** merged via #16079
- **PR:** #16079, #16022
- **Paths:** see #16079
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`410d76ff`; collated from changes/16018-isp-scene-schema.md)
- **Summary:** Complete WP-3: isp_scene.v1 AC overlay fields (wedge bounds, lateral ribbon edges, FspResult MD-MF window) with a fourth pinned fixture and export-vs-fixture validation.
- **Next step:** Shipped in PR #16079.

### DL-#16017 · Add ISP WP-2 MacKenzie Net-Force Decomposition, Gap-Aware Plane-Motion Metrics, and Guarded Swing-Plane Classification (#16015).

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16017
- **Branch:** merged via #16024
- **PR:** #16024
- **Paths:** see #16024
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`cde9cce1`; collated from changes/16017-isp-force-metrics.md)
- **Summary:** Add ISP WP-2 MacKenzie net-force decomposition, gap-aware plane-motion metrics, and guarded swing-plane classification (#16015).
- **Next step:** Shipped in PR #16024.

### DL-#16016 · Add Shaft-and-Hub InstantaneousSwingPlaneState Core Contract, Temporal ISP Sequence, and Unsigned FSP Separation Metric

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16016
- **Branch:** merged via #16023
- **PR:** #16023
- **Paths:** see #16023
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`6dfb5c67`; collated from changes/16016-isp-core-contract.md)
- **Summary:** Add shaft-and-hub InstantaneousSwingPlaneState core contract, temporal ISP sequence, and unsigned FSP separation metric
- **Next step:** Shipped in PR #16023.

### DL-#16011 · CF/CP WP-1: Cohort Split, Blinded Tags, and SE(3)-Invariant Release Observables (#16010); Blinding Seals a Digest Only, Unblinding Requires a Cohort Lock Whose Digest Is Recomputed Over Its Own Entries and Whose Attestation Verifies Under the Registrar Salt, Hub Landmarks Require Both Wrist Tracks, Curvature Radius Is Finite and JSON-Safe With the Cap Flag Bound to the Published Radii and to the Shipped Curvature and Every Measured Radius Bound to the Reciprocal of the Curvature on Its Row Within a Recorded Round-Off Tolerance, the Released Observable Bundle Stores Its Channels as Read-Only Copies so the Attested Payload Cannot Be Edited After Construction, Each Numeric Floor Carries Its Own Unit, the CP Fixture Refuses Grids Too Sparse for Its Registered Kappa Rtol and Checks the Hub-Angle Channel Against a Measured Absolute Bound, Cohort Splits Record and Enforce the Realized Held-Out Fraction, the Wrist Tracks a Landmark Is Certified Against Are Frozen Copies of the Record so That Attestation Cannot Be Edited After Construction, and a Coach Label Outside the Registered Regime Alphabet Fails Closed at Seal and Release Instead of Sealing a Tag That Can Never Be Unblinded; the WP-1 Numeric Budgets Are Recorded in parity_tolerances.yaml Under a Cf_Cp_Cohort Regime, With the Hub-Speed and Curvature Floors Refused at the Call Site When Widened Past Their Record, so the Word Registered Is a Governance Fact and Not a Docstring Claim.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16011
- **Branch:** merged via #16028
- **PR:** #16028, #16142
- **Paths:** see #16028
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`c2ca26a9`; collated from changes/16011-release-observables-curvature-domain.md)
- **Summary:** CF/CP WP-1: cohort split, blinded tags, and SE(3)-invariant release observables (#16010); blinding seals a digest only, unblinding requires a cohort lock whose digest is recomputed over its own entries and whose attestation verifies under the registrar salt, hub landmarks require both wrist tracks, curvature radius is finite and JSON-safe with the cap flag bound to the published radii and to the shipped curvature and every measured radius bound to the reciprocal of the curvature on its row within a recorded round-off tolerance, the released observable bundle stores its channels as read-only copies so the attested payload cannot be edited after construction, each numeric floor carries its own unit, the CP fixture refuses grids too sparse for its registered kappa rtol and checks the hub-angle channel against a measured absolute bound, cohort splits record and enforce the realized held-out fraction, the wrist tracks a landmark is certified against are frozen copies of the record so that attestation cannot be edited after construction, and a coach label outside the registered regime alphabet fails closed at seal and release instead of sealing a tag that can never be unblinded; the WP-1 numeric budgets are recorded in parity_tolerances.yaml under a cf_cp_cohort regime, with the hub-speed and curvature floors refused at the call site when widened past their record, so the word registered is a governance fact and not a docstring claim.
- **Next step:** Shipped in PR #16028.

### DL-#15999 · Cut-Boundary Primitives for the Seamless Head-to-Neck Skin: Cut_Mesh Keeps the Source Edge and Share of Every Row It Creates, Open_Loops Walks Each Open-Edge Chain With Closed/Branching Classification, and Close_Neck Now Refuses a Rim That Is Not One Closed Ring Instead of Plugging It Anyway.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15999
- **Branch:** merged via #16080
- **PR:** #16080
- **Paths:** see #16080
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`235cdf91`; collated from changes/15999-cut-boundary-primitives-for-the-seamless.md)
- **Summary:** Cut-boundary primitives for the seamless head-to-neck skin: cut_mesh keeps the source edge and share of every row it creates, open_loops walks each open-edge chain with closed/branching classification, and close_neck now refuses a rim that is not one closed ring instead of plugging it anyway.
- **Next step:** Shipped in PR #16080.

### DL-#15964 · Re-Validate the MuJoCo Viewer Viewport After the Render Call so a Qt Teardown Landing Mid-Slot Cannot Raise Into the Qt Event Loop

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15964
- **Branch:** merged via #16052
- **PR:** #16052, #15965
- **Paths:** see #16052
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`fbfafbc3`; collated from changes/15964-stop-mujoco-viewer-render-callbacks-when.md)
- **Summary:** Re-validate the MuJoCo viewer viewport after the render call so a Qt teardown landing mid-slot cannot raise into the Qt event loop
- **Next step:** Shipped in PR #16052.

### DL-#15864 · Closed-Angle Cycle Detection Now Scales Its Tolerance With the Angular Excursion, so Hysteresis Work No Longer Vanishes When Theta Is Re-Zeroed

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15864
- **Branch:** merged via #15874
- **PR:** #15874
- **Paths:** see #15874
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`17160dc5`; collated from changes/15864-closed-angle-cycle-detection-now-scales.md)
- **Summary:** closed-angle cycle detection now scales its tolerance with the angular excursion, so hysteresis work no longer vanishes when theta is re-zeroed
- **Next step:** Shipped in PR #15874.

### DL-#15863 · Generation/Absorption Durations Split at Interpolated Zero Crossings and Net Work Integrates Over Sample Times

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15863
- **Branch:** merged via #15879
- **PR:** #15879
- **Paths:** see #15879
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`c8de3829`; collated from changes/15863-generation-absorption-durations-split-at.md)
- **Summary:** generation/absorption durations split at interpolated zero crossings and net work integrates over sample times
- **Next step:** Shipped in PR #15879.

### DL-#15862 · Bundle Adjustment Refuses NaN Pose_Prior Means and Non-Integer or Out-of-Range Marker_Bodies; Converged Results Cannot Carry NaN Chi2

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15862
- **Branch:** merged via #15881
- **PR:** #15881
- **Paths:** see #15881
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`fb96f9e2`; collated from changes/15862-bundle-adjustment-refuses-nan-pose-prior.md)
- **Summary:** bundle adjustment refuses NaN pose_prior means and non-integer or out-of-range marker_bodies; converged results cannot carry NaN chi2
- **Next step:** Shipped in PR #15881.

### DL-#15861 · Clamp Penner Theta_C at 45 Degrees and Classify Topspin Slip by Absolute Mu_C.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15861
- **Branch:** merged via #15871
- **PR:** #15871, #15892
- **Paths:** see #15871
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`b07cc969`; collated from changes/15861-flag-extrapolated-penner-theta-c-tilts-o.md)
- **Summary:** Clamp Penner theta_c at 45 degrees and classify topspin slip by absolute mu_c.
- **Next step:** Shipped in PR #15871.

### DL-#15859 · Wrench CoP Transports Moments to the Ground Plane; SimulationOutput Flight State Yields NaN CoP and Refuses Bos_Valid True or Non-Finite Margins

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15859
- **Branch:** merged via #15884
- **PR:** #15884
- **Paths:** see #15884
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`963de4d1`; collated from changes/15859-wrench-cop-transports-moments-to-the-gro.md)
- **Summary:** wrench CoP transports moments to the ground plane; SimulationOutput flight state yields NaN CoP and refuses bos_valid true or non-finite margins
- **Next step:** Shipped in PR #15884.

### DL-#15853 · Shape Period Straw and Snapped Golf Caps

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15853
- **Branch:** merged via #15856
- **PR:** #15856
- **Paths:** see #15856
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`eb2e2f90`; collated from changes/15853-shape-period-golf-headwear.md)
- **Summary:** Shape period straw and snapped golf caps
- **Next step:** Shipped in PR #15856.

### DL-#15491 · Gate Automerge Arming on Independent Exact-Head PASS; Disarm on FIX-NEEDED (#15491).

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15491
- **Branch:** merged via #15518
- **PR:** #15518
- **Paths:** see #15518
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`ef7a45d5`; collated from changes/15491-gate-automerge-arming-on-independent-exa.md)
- **Summary:** Gate automerge arming on independent exact-head PASS; disarm on FIX-NEEDED (#15491).
- **Next step:** Shipped in PR #15518.

### DL-#15448 · Add Versioned RenderRigSettings Schema (Render-Rig-V1), MuJoCo Scene_Lighting Bridge, and Reference-Calibrated Frame Qualification

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15448
- **Branch:** merged via #16002
- **PR:** #16002, #16199, #16339
- **Paths:** see #16002
- **Started:** 2026-12-04
- **Last verified:** 2026-12-06 (`c8e085cc`; collated from changes/15448-gate-render-rig-calibration-provenance-o.md)
- **Summary:** Add versioned RenderRigSettings schema (render-rig-v1), MuJoCo scene_lighting bridge, and reference-calibrated frame qualification
- **Next step:** Shipped in PR #16002.

### DL-#15446 · Hand Visual Backends Stay Physics-Invariant in MuJoCo: Capsule-vs-Skinned_Human Invariance Regression (Mass/Inertia/Qacc/Contacts) With Compiled-Flag Guard

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15446
- **Branch:** merged via #15872
- **PR:** #15872
- **Paths:** see #15872
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`5c15e7af`; collated from changes/15446-hand-visual-backends-stay-physics-invari.md)
- **Summary:** hand visual backends stay physics-invariant in MuJoCo: capsule-vs-skinned_human invariance regression (mass/inertia/qacc/contacts) with compiled-flag guard
- **Next step:** Shipped in PR #15872.

### DL-#15295 · Test Every Replaced Face When Guarding the Iso-Line Cut's Drawn Surface, so an Intact Cut Is Not Called a Hole

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15295
- **Branch:** merged via #16058
- **PR:** #16058, #16046
- **Paths:** see #16058
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`8c3b196c`; collated from changes/15295-golfer-collar-head-follow.md)
- **Summary:** Test every replaced face when guarding the iso-line cut's drawn surface, so an intact cut is not called a hole
- **Next step:** Shipped in PR #16058.

### DL-#15274 · Matching Pipeline Option --Placement-Passes Re-Places Markers on Their Segments From the Solved Swing and Solves Again

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15274
- **Branch:** merged via #15286
- **PR:** #15286
- **Paths:** see #15286
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`66405823`; collated from changes/15274-matching-pipeline-option-placement-passe.md)
- **Summary:** Matching pipeline option --placement-passes re-places markers on their segments from the solved swing and solves again
- **Next step:** Shipped in PR #15286.

### DL-#15267 · Place Markers on Their Segments From a Whole Solved Swing (Place_Markers_Over_Swing), With Frame-Count and Move Limits as Settings

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15267
- **Branch:** merged via #15269
- **PR:** #15269
- **Paths:** see #15269
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`77829230`; collated from changes/15267-place-markers-on-their-segments-from-a-w.md)
- **Summary:** Place markers on their segments from a whole solved swing (place_markers_over_swing), with frame-count and move limits as settings
- **Next step:** Shipped in PR #15269.

### DL-#15185 · Add TaperedGripProfile SDF, Gradient, and Shared Surface Mesh With Flared Butt Cap for Grip Obstacle and Rendering

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15185
- **Branch:** merged via #16043
- **PR:** #16043, #16353
- **Paths:** see #16043
- **Started:** 2026-12-04
- **Last verified:** 2026-12-07 (`88745b79`; collated from changes/15185-derive-the-tapered-grip-obstacle-profile.md)
- **Summary:** Add TaperedGripProfile SDF, gradient, and shared surface mesh with flared butt cap for grip obstacle and rendering
- **Next step:** Shipped in PR #16043.

### DL-#15184 · Add Finger Adduction Contact Solver and Neighbor Surface-Gap Measurement for Grip Side-Closing

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15184
- **Branch:** merged via #16044
- **PR:** #16044
- **Paths:** see #16044
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`8f4f1b04`; collated from changes/15184-finger-adduction-contact.md)
- **Summary:** Add finger adduction contact solver and neighbor surface-gap measurement for grip side-closing
- **Next step:** Shipped in PR #16044.

### DL-#15180 · Add Switchable SoftPadBulgeConfig and Apply_Soft_Pad_Flatten_and_Bulge Corrective for Pressed Grip Pads

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15180
- **Branch:** merged via #16045
- **PR:** #16045, #16232, #16244
- **Paths:** see #16045
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`bff776b3`; collated from changes/15180-enclosed-volume-diagnostic-for-the-soft.md)
- **Summary:** Add switchable SoftPadBulgeConfig and apply_soft_pad_flatten_and_bulge corrective for pressed grip pads
- **Next step:** Shipped in PR #16045.

### DL-#15151 · Replace Shadow Robot Shell Visuals With Organic Cupped Skin Loft, Bilateral Contact Closure, and 1024Px Evidence; Register Shadow on the Shared ADR-0057 Hand Backend Registry (Opt-In, Capsule Stays the Default) and Pass the Conformance Contract

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15151
- **Branch:** merged via #15143
- **PR:** #15143
- **Paths:** see #15143
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`92164c33`; collated from changes/15151-shadow-humanized-grip-wrap.md)
- **Summary:** Replace Shadow robot shell visuals with organic cupped skin loft, bilateral contact closure, and 1024px evidence; register Shadow on the shared ADR-0057 hand backend registry (opt-in, capsule stays the default) and pass the conformance contract
- **Next step:** Shipped in PR #15143.

### DL-#15145 · Fix Procedural_Skin Scale, Coherent Skeleton Chaining, Curved Cupped Palm Slab With Dorsal Knuckle Valleys, Distal Pad Wrap, Opposed Thumb, Vardon Overlap Curl, and Smooth 2X2 SSAA Backend Comparison Renders

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15145
- **Branch:** merged via #15146
- **PR:** #15146
- **Paths:** see #15146
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`7dbfc119`; collated from changes/15145-procedural-lofted-skin-palm-and-scale.md)
- **Summary:** Fix procedural_skin scale, coherent skeleton chaining, curved cupped palm slab with dorsal knuckle valleys, distal pad wrap, opposed thumb, Vardon overlap curl, and smooth 2x2 SSAA backend comparison renders
- **Next step:** Shipped in PR #15146.

### DL-#15014 · Source-Inspection Guard Tests Resolve the Repository From the Test File Instead of the Working Directory

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15014
- **Branch:** merged via #16009
- **PR:** #16009, #16300, #16403, #16411
- **Paths:** see #16009
- **Started:** 2026-12-04
- **Last verified:** 2026-12-08 (`37356df9`; collated from changes/15014-mjcf-exporter-writes-multi-axis-urdf-rpy.md)
- **Summary:** Source-inspection guard tests resolve the repository from the test file instead of the working directory
- **Next step:** Shipped in PR #16009.

### DL-#14951 · Strict Health Probe, Mutex-Safe Supervisor, and Merged Dynamic Port API

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #14951
- **Branch:** merged via #14964
- **PR:** #14964
- **Paths:** see #14964
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`33c2e3fb`; collated from changes/14951-wire-tauri-supervised-backend-port-into.md)
- **Summary:** Strict health probe, mutex-safe supervisor, and merged dynamic port API
- **Next step:** Shipped in PR #14964.

### DL-#14750 · Default Native_Viewer_Export to Modern Skinned_Human Grip, Skinned_Cc0 Body, and Skinned_Hand_Wrists Revision.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #14750
- **Branch:** merged via #16060
- **PR:** #16060
- **Paths:** see #16060
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`0a976056`; collated from changes/14750-modern-grip-native-export-default.md)
- **Summary:** Default native_viewer_export to modern skinned_human grip, skinned_cc0 body, and skinned_hand_wrists revision.
- **Next step:** Shipped in PR #16060.

### DL-#13997 · Add Thumb-Web Shell and Complete #13997 Acceptance Tests (270° Coverage, Tapered Grip Clearance).

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #13997
- **Branch:** merged via #14798
- **PR:** #14798
- **Paths:** see #14798
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`c75bf6cc`; collated from changes/13997-grip-shell-coverage-gap-test-fix.md)
- **Summary:** Add thumb-web shell and complete #13997 acceptance tests (270° coverage, tapered grip clearance).
- **Next step:** Shipped in PR #14798.

### DL-#13869 · Drop Architecture-Budget Waivers That Already Meet the Limit or Were Split Locally, Without Extending Any Expiry.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #13869
- **Branch:** merged via #16138
- **PR:** #16138
- **Paths:** see #16138
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`f9732dab`; collated from changes/13869-dec31-architecture-budget-removals.md)
- **Summary:** Drop architecture-budget waivers that already meet the limit or were split locally, without extending any expiry.
- **Next step:** Shipped in PR #16138.

### DL-#15808 · Canonical-V2 Solution Bundles Can Record a Preregistered Admission Block: Controller, Interval, Per-Frame Validity, and Separate Torque Channels.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15808
- **Branch:** merged via #15810
- **PR:** #15810, #15812, #15843, #15992, #16000
- **Paths:** see #15810
- **Started:** 2026-11-27
- **Last verified:** 2026-12-04 (`39e74aef`; collated from changes/15808-wp2-nullspace-allocation-replay.md)
- **Summary:** Canonical-v2 solution bundles can record a preregistered admission block: controller, interval, per-frame validity, and separate torque channels.
- **Next step:** Shipped in PR #15810.

### DL-#15794 · Implement Immutable Serializable SimulationOutput (#15731) and DynamicsQuery Interface (WP B2, Panel Th_Bd39271e0dc6)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15794
- **Branch:** merged via #15796
- **PR:** #15796, #15813, #16215, #16049
- **Paths:** see #15796
- **Started:** 2026-11-27
- **Last verified:** 2026-12-04 (`a74d5874`; collated from changes/15794-registered-parity-budget-call-site-enforcement.md)
- **Summary:** Implement immutable serializable SimulationOutput (#15731) and DynamicsQuery interface (WP B2, Panel th_bd39271e0dc6)
- **Next step:** Shipped in PR #15796.

### DL-#15776 · Extend SimulationOutput With GRF/CoP/CoG Contract Fields and Add Deterministic Frame-Level Replay Harness (WP-1)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15776
- **Branch:** merged via #15791
- **PR:** #15791, #15997
- **Paths:** see #15791
- **Started:** 2026-11-27
- **Last verified:** 2026-12-04 (`318f83fd`; collated from changes/15776-wp3-grf-hysteresis-butterworth.md)
- **Summary:** Extend SimulationOutput with GRF/CoP/CoG contract fields and add deterministic frame-level replay harness (WP-1)
- **Next step:** Shipped in PR #15791.

### DL-#15724 · Swing Report Package Command Line: Python3 -m Src.Tools.Swing_Report_Package Lists the Catalog, Dry-Runs or Runs a Default, Named or Custom Package With Key Phases From the Bundle (SRP-5 Slice 2)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15724
- **Branch:** merged via #15771
- **PR:** #15771, #15755, #15775, #15773, #15774, #16088, #16286
- **Paths:** see #15771
- **Started:** 2026-11-27
- **Last verified:** 2026-12-06 (`880f5f51`; collated from changes/15724-swing-report-package-cli-builds-charts-a.md)
- **Summary:** Swing report package command line: python3 -m src.tools.swing_report_package lists the catalog, dry-runs or runs a default, named or custom package with key phases from the bundle (SRP-5 slice 2)
- **Next step:** Confirm CI on the parameter-budget fix, then merge.

### DL-#15723 · Swing Report Package: Catalog of Package Items (Videos, Case Grids, Phase Sheets) With a Default Package and Request Files That Include, Exclude and Override

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15723
- **Branch:** merged via #15727
- **PR:** #15727, #16089
- **Paths:** see #15727
- **Started:** 2026-11-27
- **Last verified:** 2026-12-04 (`261ec336`; collated from changes/15723-srp-4-planner-completed-on-main-catalog.md)
- **Summary:** Swing report package: catalog of package items (videos, case grids, phase sheets) with a default package and request files that include, exclude and override
- **Next step:** Shipped in PR #15727.

### DL-#15722 · Exported Clips Write a Frame-Times Sidecar; HUD Explains Withheld Shading at Ball Contact; Colour Key Rows Get Solid Swatches

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15722
- **Branch:** merged via #15736
- **PR:** #15736, #15747, #16187
- **Paths:** see #15736
- **Started:** 2026-11-27
- **Last verified:** 2026-12-04 (`5cc5a27d`; collated from changes/15722-swing-report-package-one-freeze-frame-sh.md)
- **Summary:** Exported clips write a frame-times sidecar; HUD explains withheld shading at ball contact; colour key rows get solid swatches
- **Next step:** Shipped in PR #15736.

### DL-#15721 · Swing Report Package: Key Swing Phases (Address, Shaft Parallel, Top, Lead Arm Parallel, Impact, Follow-Through) Detected From Body Positions, Rules in Settings

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15721
- **Branch:** merged via #15726
- **PR:** #15726, #16150
- **Paths:** see #15726
- **Started:** 2026-11-27
- **Last verified:** 2026-12-04 (`1946fded`; collated from changes/15721-each-key-phase-now-carries-its-rul.md)
- **Summary:** Swing report package: key swing phases (address, shaft parallel, top, lead arm parallel, impact, follow-through) detected from body positions, rules in settings
- **Next step:** Shipped in PR #15726.

### DL-#15720 · Native Viewer Export: --Ztcf-Zvcf-Hands Midhands Draws Both Hands' Load on the Club as One Equivalent Force Plus Couple at the Hand Midpoint, per ZTCF/ZVCF Case

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15720
- **Branch:** merged via #15759
- **PR:** #15759, #16163
- **Paths:** see #15759
- **Started:** 2026-11-27
- **Last verified:** 2026-12-04 (`1319cc1b`; collated from changes/15720-native-viewer-export-ztcf-zvcf-hands-com.md)
- **Summary:** Native viewer export: --ztcf-zvcf-hands midhands draws both hands' load on the club as one equivalent force plus couple at the hand midpoint, per ZTCF/ZVCF case
- **Next step:** Shipped in PR #15759.

### DL-#15682 · Mirror_Spec_to_Left_Handed Reflects a Right-Handed Full-Body Spec Through the Sagittal X-Z Plane; the Right Hand Carries the Club

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15682
- **Branch:** merged via #15683
- **PR:** #15683, #16207, #16003, #16237
- **Paths:** see #15683
- **Started:** 2026-11-27
- **Last verified:** 2026-12-04 (`007d890a`; collated from changes/15682-grip-config-keeps-skinned-wrists.md)
- **Summary:** mirror_spec_to_left_handed reflects a right-handed full-body spec through the sagittal x-z plane; the right hand carries the club
- **Next step:** Shipped in PR #15683.

### DL-#15650 · Resolve Four Mypy Arg-Type and Operator Errors in cross_engine_replay.py That Blocked Pre-Push Hooks

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15650
- **Branch:** merged via #15653
- **PR:** #15653, #15883
- **Paths:** see #15653
- **Started:** 2026-11-27
- **Last verified:** 2026-12-04 (`4dda9dd1`; collated from changes/15650-prepush-mypy-stub-divergence-followup.md)
- **Summary:** Resolve four mypy arg-type and operator errors in cross_engine_replay.py that blocked pre-push hooks
- **Next step:** Shipped in PR #15653.

### DL-#15522 · Add Headless Qt End-to-End Tests Driving the Ball Flight GUI Simulate Click Through Real Physics

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15522
- **Branch:** merged via #15543
- **PR:** #15543, #15631, #15577, #15574, #15568, #15647, #15633, #15634, #15622, #15641, #15630, #15593, #15628, #15640, #15614, #15649, #15618, #15621, #15637, #15561, #15636, #15612, #15563, #15643, #15645, #15601, #15599, #15579, #15605, #15627, #15638, #15588, #15639, #15591, #15607, #15644, #15608, #15582, #16036, #15632, #15620, #15635, #16393, #16407, #16410, #16414, #16412, #16423, #16424
- **Paths:** see #15543
- **Started:** 2026-11-27
- **Last verified:** 2026-12-09 (`08fab209`; collated from changes/15522-add-offscreen-pyqt6-e2e-tests-for-modele.md)
- **Summary:** Add headless Qt end-to-end tests driving the Ball Flight GUI Simulate click through real physics
- **Next step:** Shipped in PR #15543.

### DL-#15299 · Add a Chest Depth Scale and a Thigh-Front Shift to the CC0 Body Skin Fit as Named Settings, Neutral by Default and Set by the Showpiece Profile

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15299
- **Branch:** merged via #15325
- **PR:** #15325, #15324, #15317, #15321, #15335, #15314, #15384, #15331, #15316, #15367, #15366, #15303, #15310, #15309, #15328, #15338, #15313, #15336, #15370, #15308, #15386, #15307, #15365, #15371, #15375, #15356, #15376, #15385, #15360, #15353, #15369, #15379, #15347, #15341, #15339, #15349, #15363, #15305, #15326, #15311, #16006
- **Paths:** see #15325
- **Started:** 2026-11-27
- **Last verified:** 2026-12-04 (`d710fa29`; collated from changes/15299-golfer-limb-proportion-audit.md)
- **Summary:** Add a chest depth scale and a thigh-front shift to the CC0 body skin fit as named settings, neutral by default and set by the showpiece profile
- **Next step:** Shipped in PR #15325.

### DL-#15251 · Skinned Human Hands Selectable on the Golfer's Club, Squared to the Clubface (Subject.Hand_Visual_Backend)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15251
- **Branch:** merged via #15288
- **PR:** #15288, #16162
- **Paths:** see #15288
- **Started:** 2026-11-27
- **Last verified:** 2026-12-04 (`69c4040a`; collated from changes/15251-every-mujoco-export-seats-the-trail-arm.md)
- **Summary:** Skinned human hands selectable on the golfer's club, squared to the clubface (subject.hand_visual_backend)
- **Next step:** Shipped in PR #15288.

### DL-#15150 · Add a Dispersion-on-the-Hole Still (--Hole, --Hole-Preset) to the Shot Dispersion CLI

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15150
- **Branch:** merged via #15507
- **PR:** #15507, #15441, #15192, #15476, #15758, #15423, #15738, #15472, #15797, #15783, #15789, #15458, #15674, #15394, #15479, #15381, #15802, #15798, #15681, #15510, #15417, #15432, #15413, #15407, #15465, #15515, #15481, #15746, #15754, #15753, #15740, #15478, #15487, #15795, #15714, #15428, #15437, #15374, #15449, #15457, #15456, #15436, #15716, #15739, #15412, #15415, #15434, #15464, #15784, #15728, #15719, #15422, #15533, #15520, #15528, #15526, #15519, #15532, #15470, #15408, #15387, #15455, #15411, #15402, #15433, #15799, #15421, #15420, #15426, #15410, #15424, #15790, #15469, #15484, #15453, #15401, #15779, #15483, #15509, #15418, #15718, #15769, #15517, #15467, #15461, #15756, #15504, #15438, #15792, #15414, #15406, #15405, #15430, #15440, #15508, #15745, #15785, #15752, #15730, #15516, #15642, #15549, #15540, #15566, #15547, #15557, #15529, #15553, #15536, #15480, #15511, #15514, #15477, #15378, #15712, #15425, #15380, #15675, #15463, #15780, #15679, #15777, #15801, #15737, #15197, #15459, #15451, #15419, #15442, #15382, #15388, #15404, #15729, #15301, #15505, #15717, #15416, #15350, #15355, #15359, #15708, #15503, #15709, #15743, #15452
- **Paths:** see #15507
- **Started:** 2026-11-27
- **Last verified:** 2026-12-04 (`ebe48c01`; collated from changes/15150-rewrite-the-native-export-quick-start-an.md)
- **Summary:** Add a dispersion-on-the-hole still (--hole, --hole-preset) to the shot dispersion CLI
- **Next step:** Shipped in PR #15507.

### DL-#15029 · Wave-0 Budget Expiry Cohort Closure Tests; Confirm Gates Past 2026-11-30.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15029
- **Branch:** cursor/budget-wave0-reconcile-88ba
- **PR:** #15162, #15174, #16194, #16191, #16231, #16236, #16197, #16241, #16193, #16196, #16240, #16208, #16238, #16224, #16256, #16217, #16218, #16214, #16221, #16260, #16254, #16198, #16223, #16226, #16245, #16220, #16219
- **Paths:** see #15162
- **Started:** 2026-11-27
- **Last verified:** 2026-12-06 (`d4a46ee1`; collated from changes/15029-split-anthropometric-candidate-into-cohe.md)
- **Summary:** Wave-0 budget expiry cohort closure tests; confirm gates past 2026-11-30.
- **Next step:** Shipped in PR #15162.

### DL-#14756 · Cross-Engine Replay Parity Reports Use Aligned Marker Trajectories, Not Aggregate RMSE Deltas.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #14756
- **Branch:** merged via #15165
- **PR:** #15165, #15373, #15587, #15613, #15594, #15602, #15578, #15576, #15580, #15558
- **Paths:** see #15165
- **Started:** 2026-11-27
- **Last verified:** 2026-12-04 (`2c61f34a`; collated from changes/14756-replay-loader-integrity.md)
- **Summary:** Cross-engine replay parity reports use aligned marker trajectories, not aggregate RMSE deltas.
- **Next step:** Independent exact-head review and CI; leave PR unarmed per owner instruction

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
