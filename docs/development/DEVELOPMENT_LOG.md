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
- **PR:** #16717, #16655
- **Paths:** see #16717
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`1a778bae`; collated from changes/16383-package-root-rename-readiness-tooling.md)
- **Summary:** Add the pyproject.toml side of the 16383 rename-prep ledger: a ruled-surface scanner plus CI gate that inventories every package-root site in the build, packaging, lint, type and test configuration, failing closed on any surface or value shape that has no ruling.
- **Next step:** Independent exact-head review of the ledger PR, then arm it; the rename itself still waits for the post-v3.0-rc window and the upstream_drift name claim to be cleared.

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
- **PR:** #16795, #16870, #16899
- **Paths:** see #16795
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`90f9d626`; collated from changes/15793-feat-opensim-parity-fail-closed-osim-xml.md)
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
- **PR:** #16592, #16820
- **Paths:** see #16592
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`6f054c17`; collated from changes/15329-add-the-blended-trail-wrist-cuff-surface.md)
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
- **PR:** #16888, #16768
- **Paths:** see #16888
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`a522256b`; collated from changes/12724-nsx-95-the-served-strategy-section-ranks.md)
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
- **PR:** #16526, #16625, #16641, #16912, #16667, #16816, #16760, #16718, #16654, #16665, #16845, #16833, #16840, #16676
- **Paths:** see #16526
- **Started:** 2026-12-13
- **Last verified:** 2026-12-20 (`86f5916c`; collated from changes/16390-wp3-multiview-triangulation.md)
- **Summary:** Add club-shaft 2-D keypoint tracking core (masked, never bridged) with model_scenario provenance for the keypoint-to-IK pipeline
- **Next step:** Independent exact-head re-review of #16676; IK/inverse-dynamics wiring and the AffineDrift v1 publication slice remain in epic #16390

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
- **PR:** #16500, #16823
- **Paths:** see #16500
- **Started:** 2026-12-13
- **Last verified:** 2026-12-20 (`30bc911b`; collated from changes/16382-v3-rc-release-gate-validator.md)
- **Summary:** Best-match model features (GRF/CoP glyphs, shaft deflection, jump-to-impact) wired into the real playback GUI
- **Next step:** Merge PR 16500.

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
- **PR:** #16573, #16587, #16913, #16712
- **Paths:** see #16573
- **Started:** 2026-12-13
- **Last verified:** 2026-12-20 (`acca2d6a`; collated from changes/15829-wp2-rollout-invariance-gate.md)
- **Summary:** WP-3 asset governance: CC0/MIT SHA-256 manifest, external heavy-asset fetch, 512 KB guard under ui/assets
- **Next step:** independent exact-head review by a non-Qwen provider, then arm via safe_arm_pr.py

### DL-#15685 · Feedback-Tracked Kinetic Match (K1 Receipt + Tracked Bundle) Behind CLI, REST and MCP; Procedure Doc in Exporter README

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15685
- **Branch:** muse/15685-kinetic-match-ogl15685
- **PR:** #16574, #16584, #16787, #16892, #16909, #16924, #16773, #16663, #16808, #16866, #16686
- **Paths:** see #16574
- **Started:** 2026-12-13
- **Last verified:** 2026-12-20 (`fc58fad0`; collated from changes/15685-score-feedback-kinetic-matches-against-t.md)
- **Summary:** Feedback-tracked kinetic match (K1 receipt + tracked bundle) behind CLI, REST and MCP; procedure doc in exporter README
- **Next step:** Independent exact-head review of PR 16773.

### DL-#14559 · SHOW-C3: The Spline_Trust_Region Backend Declares Its Facade and Fails Closed Instead of Reaching Scipy as an Unknown Method

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #14559
- **Branch:** feat/14559-show-c3-trust-region
- **PR:** #16590, #14687, #16832, #16714
- **Paths:** see #16590
- **Started:** 2026-12-13
- **Last verified:** 2026-12-20 (`20192e5f`; collated from changes/14559-show-c3-matched-swing-acceptance.md)
- **Summary:** SHOW-C3: the spline_trust_region backend declares its facade and fails closed instead of reaching scipy as an unknown method
- **Next step:** Run full_body_ladder_run --acceptance once the re-anchored fit bundle lands; the committed v2 spec is refused by the baseline-physical guard at 138.7 mph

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
- **PR:** #16385, #16404, #16421, #16505, #16409
- **Paths:** see #16385
- **Started:** 2026-12-08
- **Last verified:** 2026-12-13 (`bb1ba1ca`; collated from changes/15765-secrets-fail-closed.md)
- **Summary:** Run security-scans on push to main despite the fast tier and enforce it in quality-gate.
- **Next step:** Merge the PR after CI.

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
- **PR:** #15616, #16836
- **Paths:** see #15616
- **Started:** 2026-12-07
- **Last verified:** 2026-12-20 (`19aae50c`; collated from changes/15493-slice-3-sensitivity-audit-decompose-a-re.md)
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
- **PR:** #16307, #16661, #16708
- **Paths:** see #16307
- **Started:** 2026-12-06
- **Last verified:** 2026-12-20 (`81a2cc6d`; collated from changes/14727-state-the-clubface-of-the-rendered-show.md)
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

### DL-#16929 · Fix(Model-Generation): Far COM Is Not Stable on Degenerate Support (FC-020); Mark TestStaticStability Unit and Cast Mock Links for Mypy

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16929
- **Branch:** merged via #16929
- **PR:** #16929
- **Paths:** see #16929
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`1024b9d8`; collated from changes/16929-fix-model-generation-far-com-is-not-stab.md)
- **Summary:** fix(model-generation): far COM is not stable on degenerate support (FC-020); mark TestStaticStability unit and cast mock links for mypy
- **Next step:** Shipped in PR #16929.

### DL-#16917 · Renew Dec31 Sunset Cohort: Shadow 2027-04-30, Ownership 2027-03-31, Scoped Evidence Waivers 2027-02-26 (Refs #16917)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16917
- **Branch:** merged via #16918
- **PR:** #16918
- **Paths:** see #16918
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`ded6ed65`; collated from changes/16917-renew-dec31-sunset-cohort-shadow-2027-04.md)
- **Summary:** Renew Dec31 sunset cohort: shadow 2027-04-30, ownership 2027-03-31, scoped evidence waivers 2027-02-26 (Refs #16917)
- **Next step:** Shipped in PR #16918.

### DL-#16905 · Normalize CRLF Line Endings in Scripts/Ci/advisory_delta.py and Its Test so Fresh Checkouts Stay Clean for the Companion Check

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16905
- **Branch:** merged via #16923
- **PR:** #16923, #16907
- **Paths:** see #16923
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`a4af1e4e`; collated from changes/16905-npm-advisory-delta-gate.md)
- **Summary:** Normalize CRLF line endings in scripts/ci/advisory_delta.py and its test so fresh checkouts stay clean for the companion check
- **Next step:** Shipped in PR #16923.

### DL-#16904 · Heal a ThemeManager Bound to a Deleted Window Before the Cross-Engine Dashboard Applies Its Theme

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16904
- **Branch:** merged via #16906
- **PR:** #16906
- **Paths:** see #16906
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`e8a17a0d`; collated from changes/16904-heal-a-thememanager-bound-to-a-deleted-w.md)
- **Summary:** Heal a ThemeManager bound to a deleted window before the cross-engine dashboard applies its theme
- **Next step:** Shipped in PR #16906.

### DL-#16873 · CI Standard No Longer Forces Its UI-Changed Flag on Merge_Group Runs, so the Live Npm Audit Cannot Block Every Merge Queue Entry; the Audit Now Runs on Pull_Request Only and as an Advisory Scheduled Job

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16873
- **Branch:** merged via #16873
- **PR:** #16873
- **Paths:** see #16873
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`ab9222db`; collated from changes/16873-merge-group-ui-audit-gate.md)
- **Summary:** CI Standard no longer forces its UI-changed flag on merge_group runs, so the live npm audit cannot block every merge queue entry; the audit now runs on pull_request only and as an advisory scheduled job
- **Next step:** Shipped in PR #16873.

### DL-#16854 · Headless Capture_Rig Step 2/3 Readback Verifier and Preview_Only Tier Lock

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16854
- **Branch:** merged via #16890
- **PR:** #16890, #16863, #16947
- **Paths:** see #16890
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`dd6b67f2`; collated from changes/16854-wire-simple-mode-steps-2-and-3-into-the.md)
- **Summary:** Headless capture_rig Step 2/3 readback verifier and preview_only tier lock
- **Next step:** Shipped in PR #16890.

### DL-#16853 · Capture_Rig: Record --Hackmotion Supervises the Hacking-Motion API V1 Sidecar (Stdin Token, Kill-on-Close Job or Parent-PID Watchdog, Loud Port Collision), Owns Session/Swing UUIDs, Prompts Windowed Wrist Taps and Writes an Imu Manifest Block With Partial_Imu and ADR-0041 Timing Quality

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16853
- **Branch:** merged via #16857
- **PR:** #16857
- **Paths:** see #16857
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`c15f9436`; collated from changes/16853-hackmotion-supervisor.md)
- **Summary:** capture_rig: record --hackmotion supervises the hacking-motion API v1 sidecar (stdin token, kill-on-close job or parent-PID watchdog, loud port collision), owns session/swing UUIDs, prompts windowed wrist taps and writes an imu manifest block with partial_imu and ADR-0041 timing quality
- **Next step:** Shipped in PR #16857.

### DL-#16852 · Capture_Rig P1: Match MLM2PRO Shots to Marked Swings by Host Receipt Time, Delivery Delay Labelled Unknown, Ambiguity Reported Not Guessed

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16852
- **Branch:** merged via #16910
- **PR:** #16910
- **Paths:** see #16910
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`8c4e086b`; collated from changes/16852-capture-rig-p1-match-mlm2pro-shots-to-ma.md)
- **Summary:** capture_rig P1: match MLM2PRO shots to marked swings by host receipt time, delivery delay labelled unknown, ambiguity reported not guessed
- **Next step:** Shipped in PR #16910.

### DL-#16851 · Capture_Rig P1: camera_health.py (FPS/Drop Counters, Skew, Throttled HUD Cadence, Live Verdict), Settings-Backed

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16851
- **Branch:** merged via #16862
- **PR:** #16862
- **Paths:** see #16862
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`d125d9f9`; collated from changes/16851-capture-rig-p1-camera-health-py-fps-drop.md)
- **Summary:** capture_rig P1: camera_health.py (FPS/drop counters, skew, throttled HUD cadence, live verdict), settings-backed
- **Next step:** Shipped in PR #16862.

### DL-#16850 · Capture_Rig Simple Mode: Plan Resolver (Exact View-Set Match, No Nearest Plan), Step 4 Record and Step 5 Review Widgets, Resume-at-Record

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16850
- **Branch:** merged via #16855
- **PR:** #16855
- **Paths:** see #16855
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`b2096a07`; collated from changes/16850-capture-rig-simple-mode-plan-resolver-ex.md)
- **Summary:** capture_rig Simple mode: plan resolver (exact view-set match, no nearest plan), Step 4 Record and Step 5 Review widgets, resume-at-Record
- **Next step:** Shipped in PR #16855.

### DL-#16849 · Capture_Rig: Simple Mode Shell (QStackedWidget Over the Shared Controller), 5-Step Stepper, Connect Step With Live/Stalled/Missing Camera Chips and Bounded Bind Timeout, Persistent Error Banner; Steps 2-3 Follow In #16854

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16849
- **Branch:** merged via #16861
- **PR:** #16861
- **Paths:** see #16861
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`efaa700c`; collated from changes/16849-capture-rig-simple-mode-shell-qstackedwi.md)
- **Summary:** capture_rig: Simple mode shell (QStackedWidget over the shared controller), 5-step stepper, Connect step with Live/Stalled/Missing camera chips and bounded bind timeout, persistent error banner; Steps 2-3 follow in #16854
- **Next step:** Shipped in PR #16861.

### DL-#16847 · Capture_Rig: Headless Doctor Preflight Subcommand (Detect-Only Code 10, 750Ex Port, Venv, OneDrive, Topology, Exposure, Disk Checks)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16847
- **Branch:** merged via #16859
- **PR:** #16859, #16868
- **Paths:** see #16859
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`2118cd9a`; collated from changes/16847-capture-rig-turnkey-launcher.md)
- **Summary:** capture_rig: headless doctor preflight subcommand (detect-only Code 10, 750ex port, venv, OneDrive, topology, exposure, disk checks)
- **Next step:** Shipped in PR #16859.

### DL-#16806 · Fix(Ci): Anchor Code-Quality Review Diff at Merge Base so Stale PR Branches Do Not Audit Main-Side Files

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16806
- **Branch:** merged via #16903
- **PR:** #16903
- **Paths:** see #16903
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`e298aceb`; collated from changes/16806-fix-ci-anchor-code-quality-review-diff-a.md)
- **Summary:** fix(ci): anchor code-quality review diff at merge base so stale PR branches do not audit main-side files
- **Next step:** Shipped in PR #16903.

### DL-#16772 · Replace Removed Club_Swing_Dataset .mat References With a Documented Synthetic Fixture Pair

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16772
- **Branch:** claude/16772-synthetic-club-swing-fixtures
- **PR:** #16774
- **Paths:** see #16774
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`fe39e59a`; collated from changes/16772-replace-removed-club-swing-dataset-mat-r.md)
- **Summary:** Replace removed club_swing_dataset .mat references with a documented synthetic fixture pair
- **Next step:** Shipped in PR #16774.

### DL-#16755 · Add Hash-Pinned Golden JSON Fixtures for the Event-Section Impact Outcome Map (Panel Th_Bba5775c13e7): Live-Wired Deterministic Export of Nominal, Null-Space Face-Closure and Grazing Cases Under a Canonical Float64/12-Decimal Quantisation, With SHA-256 Tamper Detection, Pre-Coercion Bool/NaN/Inf Rejection and a Subprocess PyQt6-Freeze Guard.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16755
- **Branch:** lane/qwen-ud16755
- **PR:** #16761
- **Paths:** tests/unit/loop_nullspace/test_impact_outcome_map.py,tests/fixtures/loop_nullspace/impact_outcome_map_golden.json
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`498e2a73`; collated from changes/16755-export-hash-pinned-golden-json-fixtures.md)
- **Summary:** Add hash-pinned golden JSON fixtures for the event-section impact outcome map (panel th_bba5775c13e7): live-wired deterministic export of nominal, null-space face-closure and grazing cases under a canonical float64/12-decimal quantisation, with SHA-256 tamper detection, pre-coercion bool/NaN/Inf rejection and a subprocess PyQt6-freeze guard.
- **Next step:** Independent non-Qwen exact-head review, then arm via safe_arm_pr.py.

### DL-#16743 · Full-Src Mypy Baseline Matches Diagnostics by Path and Message Instead of Line, the Prerequisite for Gating Pull Requests on It

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16743
- **Branch:** claude/2327-16743-mypy-baseline-pr-gate
- **PR:** #16794, #16775, #16750
- **Paths:** scripts/ci/run_full_mypy_baseline.py,tests/unit/scripts/test_run_full_mypy_baseline.py
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`3f1f7cfb`; collated from changes/16743-re-pin-the-manufactured-solution-record.md)
- **Summary:** Full-src mypy baseline matches diagnostics by path and message instead of line, the prerequisite for gating pull requests on it
- **Next step:** Watch one scheduled CI Optional Stack run go green; CI Standard and Heavy Integration Tests stay under #16743 until their own lanes report.

### DL-#16739 · Adopts the Two-Schema Angular-Speed and Energy-Transfer Reporting Standard

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16739
- **Branch:** merged via #16751
- **PR:** #16751
- **Paths:** see #16751
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`4b42771b`; collated from changes/16739-two-schema-reporting-standard.md)
- **Summary:** Adopts the Two-Schema Angular-Speed and Energy-Transfer Reporting Standard
- **Next step:** Shipped in PR #16751.

### DL-#16738 · MuJoCo Runs 2, 4, 5 Executed: Run 2 Fails Its Effect Gate in All Ground Modes (A 0.05 N s Grip Pulse Moves Only Directional Mobility by >5%); Run 4 Passes (Closure <=1%, Ideal 0 J vs Damped Dissipation); Run 5 Passes (Torso, Arm, Club)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16738
- **Branch:** merged via #16780
- **PR:** #16780, #16754
- **Paths:** see #16780
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`d2a7a57c`; collated from changes/16738-verification-runs-protocol-runs-2-4-5.md)
- **Summary:** MuJoCo Runs 2, 4, 5 executed: Run 2 fails its effect gate in all ground modes (a 0.05 N s grip pulse moves only directional mobility by >5%); Run 4 passes (closure <=1%, ideal 0 J vs damped dissipation); Run 5 passes (torso, arm, club)
- **Next step:** Shipped in PR #16780.

### DL-#16737 · Run 3 Blocked Results Now Carry a Diagnostic Relaxed_Start_Probe: Lifting the 5 Degree Start Bound Alone Still Fails the Noise-Floor Gate on the Exported Golfer (Eta_Floor Measured in the Probe), so Unblocking Needs a Feasible Grip From the Exporter.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16737
- **Branch:** merged via #16779
- **PR:** #16779, #16749
- **Paths:** see #16779
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`0754675c`; collated from changes/16737-run-3-equal-work-trial-harness-on-couple.md)
- **Summary:** Run 3 blocked results now carry a diagnostic relaxed_start_probe: lifting the 5 degree start bound alone still fails the noise-floor gate on the exported golfer (eta_floor measured in the probe), so unblocking needs a feasible grip from the exporter.
- **Next step:** Shipped in PR #16779.

### DL-#16736 · Added the MuJoCo Asteroid Free-Body Mass-Ratio X Force-Line Sweep (Run 1)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16736
- **Branch:** merged via #16756
- **PR:** #16756
- **Paths:** see #16756
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`cf17340e`; collated from changes/16736-added-the-mujoco-asteroid-free-body-mass.md)
- **Summary:** Added the MuJoCo asteroid free-body mass-ratio x force-line sweep (Run 1)
- **Next step:** Shipped in PR #16756.

### DL-#16735 · Add the Fail-Closed Cross-Run Rollup Gate for MuJoCo Verification Runs 1-5 Over #16739 Two-Schema Receipts

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16735
- **Branch:** merged via #16825
- **PR:** #16825, #16834, #16824
- **Paths:** see #16825
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`e6418baa`; collated from changes/16735-run-5-segment-angular-speeds-reported-as.md)
- **Summary:** Add the fail-closed cross-run rollup gate for MuJoCo verification Runs 1-5 over #16739 Two-Schema receipts
- **Next step:** Shipped in PR #16825.

### DL-#16730 · Canonical Capsule Size[1] Is a Half-Length; the URDF Exporter Now Writes 2 * Size[1] as the Length of Its Substitute URDF Cylinder, While MJCF Passes the Size Through Unchanged. the Convention Is Documented on Geometry and in the Canonical YAML Header and Pinned Against the Spec's Limb Offsets and Inertias.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16730
- **Branch:** merged via #16733
- **PR:** #16733
- **Paths:** see #16733
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`7e0d3487`; collated from changes/16730-urdf-capsule-cylinder-length-doubled.md)
- **Summary:** Canonical capsule size[1] is a half-length; the URDF exporter now writes 2 * size[1] as the length of its substitute URDF cylinder, while MJCF passes the size through unchanged. The convention is documented on Geometry and in the canonical YAML header and pinned against the spec's limb offsets and inertias.
- **Next step:** Shipped in PR #16733.

### DL-#16729 · DriftControlDecomposer Zeroes Actuator Torque for the Drift Path Instead of Commanding Ctrl=0

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16729
- **Branch:** merged via #16734
- **PR:** #16734
- **Paths:** see #16734
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`fce6e564`; collated from changes/16729-drift-path-zero-actuator-torque.md)
- **Summary:** DriftControlDecomposer zeroes actuator torque for the drift path instead of commanding ctrl=0
- **Next step:** Shipped in PR #16734.

### DL-#16721 · Added a License-Free Quantitative Parity Audit Comparing the Planar MuJoCo WSCG BASE/ZTCF/ZVCF/DELTA Tables With the Archived MATLAB Reference on Planarity, Grip Separation, Delta/Work Bookkeeping, Force Share, Cancellation and Additivity.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16721
- **Branch:** feat/16721-wscg-mujoco
- **PR:** #16746, #16725
- **Paths:** see #16746
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`816fec2b`; collated from changes/16721-ported-the-wscg-2d-ztcf-zvcf-presentatio.md)
- **Summary:** Added a license-free quantitative parity audit comparing the planar MuJoCo WSCG BASE/ZTCF/ZVCF/DELTA tables with the archived MATLAB reference on planarity, grip separation, delta/work bookkeeping, force share, cancellation and additivity.
- **Next step:** Shipped in PR #16746.

### DL-#16720 · Optimize WSCG Presentation Tables With a Strict CSV Parity Harness and a Shared Row Extractor

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16720
- **Branch:** merged via #16722
- **PR:** #16722, #16762
- **Paths:** see #16722
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`b0b78a3b`; collated from changes/16720-wscg-single-entry-point.md)
- **Summary:** Optimize WSCG presentation tables with a strict CSV parity harness and a shared row extractor
- **Next step:** Shipped in PR #16722.

### DL-#16719 · Cross-Host Determinism Benchmark for NecroMatcher Phase 1

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16719
- **Branch:** claude/adoring-curie-9jxwpm
- **PR:** #16934, #16769, #16747, #16723, #16771, #16778, #16740, #16817, #16946, #16884
- **Paths:** see #16934
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`e245e686`; collated from changes/16719-staging-face-orchestrator.md)
- **Summary:** Adds model_appearance/face_determinism.py: a cross-host determinism benchmark for the likeness QC gate that pins the SFace ONNX sha256 (from the provenance manifest), OpenCV build, 5-point alignment template digest and thread count, and fails closed on any pin mismatch, verdict disagreement or SFace-cosine/landmark-RMS spread past stated Phase 1 bounds.
- **Next step:** MediaPipe Face Landmarker and OpenCV Zoo SFace adapters feeding the aligned views, the out-of-process headless Blender albedo bake, and the checkpoint-level license manifest.

### DL-#16704 · Incorporate Ben Hogan Rev9 Hm08 Face Refinement Assets and Contract Tests

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16704
- **Branch:** merged via #16705
- **PR:** #16705
- **Paths:** see #16705
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`b0696452`; collated from changes/16704-incorporate-ben-hogan-rev9-hm08-face-ref.md)
- **Summary:** Incorporate Ben Hogan rev9 hm08 face refinement assets and contract tests
- **Next step:** Shipped in PR #16705.

### DL-#16701 · Build_Hooks Fetches the Exact Pinned Tools Gitlink When a CI/Release Build Finds Vendor/Ud-Tools Empty, Then Re-Verifies It

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16701
- **Branch:** merged via #16793
- **PR:** #16793, #16865, #16776, #16784, #16703
- **Paths:** see #16793
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`7ab278e0`; collated from changes/16701-repair-the-weekly-heavy-integration-test.md)
- **Summary:** build_hooks fetches the exact pinned Tools gitlink when a CI/release build finds vendor/ud-tools empty, then re-verifies it
- **Next step:** Shipped in PR #16793.

### DL-#16692 · Added Camera Frustum Parity and NaN-Free Mesh Vertex-Normal Contracts for Headless vs Interactive Viewports

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16692
- **Branch:** merged via #16748
- **PR:** #16748, #16709
- **Paths:** see #16748
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`2f028c35`; collated from changes/16692-separation-lint.md)
- **Summary:** added camera frustum parity and NaN-free mesh vertex-normal contracts for headless vs interactive viewports
- **Next step:** Shipped in PR #16748.

### DL-#16633 · Converge Syngas Water Calculator Copies on Pinned Tools so Curve Rows Are Unit-Tagged

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16633
- **Branch:** merged via #16658
- **PR:** #16658, #16634
- **Paths:** see #16658
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`311d0ee1`; collated from changes/16633-unit-tag-syngas-water-content-curve-rows.md)
- **Summary:** Converge syngas water calculator copies on pinned Tools so curve rows are unit-tagged
- **Next step:** Shipped in PR #16658.

### DL-#16532 · Move 16 Unattributed Club_Swing_Dataset .mat Payloads and .MATLABDriveTag Markers to UD_Capture_Data_Private; Add Provenance README, Gitignore Guard, and Repo-Hygiene CI Test; Empty the #16527 Hold Inventory Pin so the Guard Still Rejects a Re-Added Payload

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16532
- **Branch:** merged via #16599
- **PR:** #16599
- **Paths:** see #16599
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`fff0d684`; collated from changes/16532-move-16-unattributed-club-swing-dataset.md)
- **Summary:** Move 16 unattributed club_swing_dataset .mat payloads and .MATLABDriveTag markers to UD_Capture_Data_Private; add provenance README, gitignore guard, and repo-hygiene CI test; empty the #16527 hold inventory pin so the guard still rejects a re-added payload
- **Next step:** Shipped in PR #16599.

### DL-#16492 · Add Read-Only Phase 1 Hygiene Gate for Mypy/Numpy/Pytest Toolchain, Unbounded Core Xfails and Shadow-Waiver TTL/Ratchet

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16492
- **Branch:** claude/16492-phase1-hygiene-gate
- **PR:** #16822
- **Paths:** scripts/ci/check_phase1_toolchain_hygiene_16492.py,tests/ci/test_phase1_toolchain_hygiene_16492.py
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`a685405b`; collated from changes/16492-phase1-toolchain-shadow-waiver-gate.md)
- **Summary:** Add read-only Phase 1 hygiene gate for mypy/numpy/pytest toolchain, unbounded core xfails and shadow-waiver TTL/ratchet
- **Next step:** Shipped in PR #16822.

### DL-#16346 · Add the OpenSim 4.6 Finite-State and Realization-Stage Guard (AC-04)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16346
- **Branch:** merged via #16770
- **PR:** #16770, #16830, #16842, #16741, #16922, #16757
- **Paths:** see #16770
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`b823bc04`; collated from changes/16346-wp-2-muscle-abi-capability-probed-opensi.md)
- **Summary:** Add the OpenSim 4.6 finite-state and realization-stage guard (AC-04)
- **Next step:** Shipped in PR #16770.

### DL-#16159 · Add Phase P3 Versioned Dataset Export and #13777/#14475 Warm-Start Benchmark Gate

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16159
- **Branch:** merged via #16932
- **PR:** #16932, #16846, #16800, #16724
- **Paths:** see #16932
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`ec302316`; collated from changes/16159-swing-perturbation-dataset-v1-contract.md)
- **Summary:** Add Phase P3 versioned dataset export and #13777/#14475 warm-start benchmark gate
- **Next step:** Shipped in PR #16932.

### DL-#16153 · Add B2/B4 Driver-Impact, Tee-Height and Grip-Weld QC Gate (Unqualified, Owner Decision 3A Hold Kept)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16153
- **Branch:** merged via #16797
- **PR:** #16797, #16828, #16799, #16759
- **Paths:** see #16797
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`35b3304f`; collated from changes/16153-fix-native-viewer-export-hand-arrow-gain.md)
- **Summary:** Add B2/B4 driver-impact, tee-height and grip-weld QC gate (unqualified, Owner Decision 3A hold kept)
- **Next step:** Shipped in PR #16797.

### DL-#16152 · Add the ADR-0062 P4 Consumer-Side Contract That Publishes a D4 Zvcf/2 Control Split and Refuses One Whose Parts Do Not Sum to Zvcf/2

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16152
- **Branch:** claude/16152-zvcf-partition-consumer-contract
- **PR:** #16871, #16696, #16837, #16813, #16869, #16867, #16792
- **Paths:** see #16871
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`cee8f4fc`; collated from changes/16152-pinocchio-closed-loop-zvcf-p2.md)
- **Summary:** Add the ADR-0062 P4 consumer-side contract that publishes a D4 zvcf/2 control split and refuses one whose parts do not sum to zvcf/2
- **Next step:** Shipped in PR #16871.

### DL-#15920 · Refine Golfer Portrait and Build Likenesses: Provenance, Receipts, Coloring and Unmeasured Moe Norman Mass

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15920
- **Branch:** merged via #16710
- **PR:** #16710, #16702
- **Paths:** see #16710
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`3b1b75c6`; collated from changes/15920-validate-the-twelve-golfer-catalog-contr.md)
- **Summary:** Refine golfer portrait and build likenesses: provenance, receipts, coloring and unmeasured Moe Norman mass
- **Next step:** Shipped in PR #16710.

### DL-#15899 · Bind Delivered Golfer Models to Their Verified Necromatcher Binding

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15899
- **Branch:** merged via #16653
- **PR:** #16653, #16679, #16716
- **Paths:** see #16653
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`a54b360a`; collated from changes/15899-harden-the-shared-impact-window-contract.md)
- **Summary:** Cross-bind the verified Necromatcher native binding hash to the packaged MJCF in bundle build and verify
- **Next step:** Shipped in PR #16653.

### DL-#15824 · Add Shaft-Flex/Gravity Trajectory Roll-Up Consistency Auditor With Fail-Closed DbC and SHA-256 Receipt (Slice 5)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15824
- **Branch:** merged via #16815
- **PR:** #16815, #16841, #16648
- **Paths:** see #16815
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`3d104a15`; collated from changes/15824-ledger-contract-validators.md)
- **Summary:** Add shaft-flex/gravity trajectory roll-up consistency auditor with fail-closed DbC and SHA-256 receipt (slice 5)
- **Next step:** Shipped in PR #16815.

### DL-#15808 · Recompute-Verify Admitted Evidence Records (Verify_Admitted_Evidence) With Forged-Record Rejection

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15808
- **Branch:** merged via #16937
- **PR:** #16937, #16843, #16677, #16915, #16777, #16826
- **Paths:** see #16937
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`bd824639`; collated from changes/15808-wp-4-admitted-interval-evidence-record-d.md)
- **Summary:** Recompute-verify admitted evidence records (verify_admitted_evidence) with forged-record rejection
- **Next step:** Pass the bundle's swing-phase windows into BaselineAdmissionInput when the canonical-v2 baseline is admitted

### DL-#15800 · Add DbC-Validated AffineDrift Fixture Exporter and Pilot Fixture

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15800
- **Branch:** merged via #16675
- **PR:** #16675, #16864
- **Paths:** see #16675
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`cd5ef0e2`; collated from changes/15800-derive-the-affinedriftcompareviewer-affi.md)
- **Summary:** Add DbC-validated AffineDrift fixture exporter and pilot fixture
- **Next step:** Shipped in PR #16675.

### DL-#15794 · B4 Import-Lint Ratchet: Shared Analysis, Reporting and Playback May Not Import a Physics Engine Directly; the Five Existing Pairs Are Grandfathered With Reasons and the Baseline Can Only Shrink.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15794
- **Branch:** merged via #16809
- **PR:** #16809, #16798, #16715, #16683, #16839
- **Paths:** see #16809
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`150599e7`; collated from changes/15794-v2-parity-scorecard.md)
- **Summary:** B4 import-lint ratchet: shared analysis, reporting and playback may not import a physics engine directly; the five existing pairs are grandfathered with reasons and the baseline can only shrink.
- **Next step:** Wire the generator's --check into the parity CI job

### DL-#15787 · Add Frozen WP-2 Phase Alignment Map With Forged-Record Verifier

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15787
- **Branch:** merged via #16938
- **PR:** #16938, #16844, #16796, #16805, #16788
- **Paths:** see #16938
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`55f732f8`; collated from changes/15787-path-impact-gate.md)
- **Summary:** Add frozen WP-2 phase alignment map with forged-record verifier
- **Next step:** Shipped in PR #16938.

### DL-#15786 · Add Register_Subject_Profile With Mass-Closure Verification and Manifest Round-Trip Persistence

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15786
- **Branch:** merged via #16818
- **PR:** #16818, #16807, #16713, #16939
- **Paths:** see #16818
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`048931de`; collated from changes/15786-wp1-subject-profiles.md)
- **Summary:** Add register_subject_profile with mass-closure verification and manifest round-trip persistence
- **Next step:** Shipped in PR #16818.

### DL-#15776 · Enforce Exact Net-Wrench Preservation With Temporal Regularization in OpenSim Musculoskeletal_Grf

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15776
- **Branch:** merged via #16804
- **PR:** #16804, #16745, #16645, #16657, #16835, #16911, #16936, #16872
- **Paths:** see #16804
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`a5025f19`; collated from changes/15776-wp3-per-stance-interval-filter.md)
- **Summary:** Enforce exact net-wrench preservation with temporal regularization in OpenSim musculoskeletal_grf
- **Next step:** Shipped in PR #16804.

### DL-#15443 · Fail-Closed SI to Imperial Dimensional Gate for Flight and Rollout Results (Slice 3)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15443
- **Branch:** merged via #16785
- **PR:** #16785
- **Paths:** see #16785
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`968d5323`; collated from changes/15443-fail-closed-si-to-imperial-dimensional-g.md)
- **Summary:** Fail-closed SI to imperial dimensional gate for flight and rollout results (slice 3)
- **Next step:** Shipped in PR #16785.

### DL-#15296 · Add Sealed Phased Kinematic-Fit Receipt Gate (Lead Elbow Flexion at Address/Impact, Whole-Swing/Address/To-Impact Marker RMS Non-Regression and Ceiling) Reading the Shared Segment-Fit Tolerances

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15296
- **Branch:** merged via #16821
- **PR:** #16821, #16588, #16707, #16802
- **Paths:** see #16821
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`7cb9ba36`; collated from changes/15296-wire-marker-arm-sizing-armsizing-into-se.md)
- **Summary:** Add sealed phased kinematic-fit receipt gate (lead elbow flexion at address/impact, whole-swing/address/to-impact marker RMS non-regression and ceiling) reading the shared segment-fit tolerances
- **Next step:** Shipped in PR #16821.

### DL-#15291 · Post-Impact Lead-Leg Fit: Non-Widening Lower-Limb ROM Guard, Seber-Bounded Per-Side Tibial Torsion Validation and Fit, and Swing Phase-Split Diagnostics With a Fail-Closed Acceptance Gate

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15291
- **Branch:** merged via #16659
- **PR:** #16659
- **Paths:** see #16659
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`301cc4ce`; collated from changes/15291-post-impact-lead-leg-fit.md)
- **Summary:** Post-impact lead-leg fit: non-widening lower-limb ROM guard, Seber-bounded per-side tibial torsion validation and fit, and swing phase-split diagnostics with a fail-closed acceptance gate
- **Next step:** Shipped in PR #16659.

### DL-#15279 · Add Scapula-Follow and Girdle Skin-Gap/Stretch Evaluator With Analytic-Only Mass Guardrail for Skinned_Cc0

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15279
- **Branch:** merged via #16831
- **PR:** #16831, #16806
- **Paths:** see #16831
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`d3ad8a55`; collated from changes/15279-trunk-and-shoulder-girdle-mass-audit-aga.md)
- **Summary:** Add scapula-follow and girdle skin-gap/stretch evaluator with analytic-only mass guardrail for skinned_cc0
- **Next step:** Shipped in PR #16831.

### DL-#15277 · Add a Pure Settings-Driven Address Posture Refit Projector: Damped Spine Projection, Grip Compensation, Stationary-Feet Checks

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15277
- **Branch:** merged via #16941
- **PR:** #16941, #16908
- **Paths:** see #16941
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`d25025df`; collated from changes/15277-address-posture-settings.md)
- **Summary:** Add a pure settings-driven address posture refit projector: damped spine projection, grip compensation, stationary-feet checks
- **Next step:** Shipped in PR #16941.

### DL-#15259 · Compiled-Model Physics Fingerprint and Appearance-Only Equivalence Gate (Qpos0, Masses, Inertias, Joint Ranges, Contact Pairs)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15259
- **Branch:** merged via #16819
- **PR:** #16819
- **Paths:** see #16819
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`dc60a5fa`; collated from changes/15259-compiled-model-physics-fingerprint-and-a.md)
- **Summary:** Compiled-model physics fingerprint and appearance-only equivalence gate (qpos0, masses, inertias, joint ranges, contact pairs)
- **Next step:** Shipped in PR #16819.

### DL-#15251 · Add Skinned-Hand Clubface-Squared Grip Frame and Forearm-Cut Alignment Validator

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15251
- **Branch:** merged via #16933
- **PR:** #16933, #16660
- **Paths:** see #16933
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`f466ee80`; collated from changes/15251-refit-the-arms-over-the-whole-swing-onto.md)
- **Summary:** Add skinned-hand clubface-squared grip frame and forearm-cut alignment validator
- **Next step:** Shipped in PR #16933.

### DL-#15019 · Agent API V1 Request Schema Validation and Structured Error Envelope for Ud-Sim-Mcp (Slice 1)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15019
- **Branch:** merged via #16783
- **PR:** #16783
- **Paths:** see #16783
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`b60dea63`; collated from changes/15019-agent-api-v1-request-schema-validation-a.md)
- **Summary:** Agent API v1 request schema validation and structured error envelope for ud-sim-mcp (slice 1)
- **Next step:** Shipped in PR #16783.

### DL-#15008 · Induced-Acceleration Gravity-Sign and 2-Link Pendulum Audit Gate (Slice 2)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15008
- **Branch:** gemini/induced-accel-gravity-audit-15008
- **PR:** #16901
- **Paths:** src/shared/python/physics/induced_accel_gravity_audit.py src/shared/python/physics/__init__.py tests/unit/physics/test_induced_accel_gravity_audit_15008.py
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`f2634621`; collated from changes/15008-induced-acceleration-gravity-sign-and-2.md)
- **Summary:** Induced-acceleration gravity-sign and 2-link pendulum audit gate (Slice 2)
- **Next step:** Shipped in PR #16901.

### DL-#14918 · Stage 1 Slice 1 (#14918): Immutable Evidence-Gated AdmittedAnchor Contract (Q, V, a, Tau, Lambda) Preserving the acceptance.py G1/G2/G3 Horizon Locks, Plus a Deterministic Open-Loop RK4 Independent Replay Verifier That Fails Closed on Feedback Leakage, State Resets, Bool/Non-Finite Coercion, Manifold Breaks, Q-Only Fits, Solver Stagnation and Gate Downgrades. Refs Epic #14918; Closing Slices for S1-2/S1-4 Remain Open.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #14918
- **Branch:** qwen-ud-14918-stage1-anchor-replay
- **PR:** #16744
- **Paths:** src/shared/python/motion_matching/anchor_contract.py,src/shared/python/motion_matching/independent_replay.py,src/shared/python/motion_matching/__init__.py,tests/motion_matching/test_stage1_anchor_gate_and_replay_14918.py
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`b7c38724`; collated from changes/14918-stage-1-slice-1-14918-immutable-evidence.md)
- **Summary:** Stage 1 Slice 1 (#14918): immutable evidence-gated AdmittedAnchor contract (q, v, a, tau, lambda) preserving the acceptance.py G1/G2/G3 horizon locks, plus a deterministic open-loop RK4 independent replay verifier that fails closed on feedback leakage, state resets, bool/non-finite coercion, manifold breaks, q-only fits, solver stagnation and gate downgrades. Refs epic #14918; closing slices for S1-2/S1-4 remain open.
- **Next step:** Slice 2: warm_start_qualifier wiring for Stage-2 NSX consumers; independent exact-head review by a non-Qwen provider, then arm.

### DL-#14917 · Add a Solver-Free Strategy Frontier Pareto Oracle (Slice 2): Drops Infeasible and Abstained Points, Extracts a Deterministic Non-Dominated Front and Checks Relaxing a Constraint Never Worsens It

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #14917
- **Branch:** claude/2259-14917-frontier-oracle
- **PR:** #16790, #16935, #16814, #16914
- **Paths:** see #16790
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`6b5e21c3`; collated from changes/14917-event-section-nonlinear-oracle.md)
- **Summary:** Add a solver-free strategy frontier Pareto oracle (slice 2): drops infeasible and abstained points, extracts a deterministic non-dominated front and checks relaxing a constraint never worsens it
- **Next step:** Shipped in PR #16790.

### DL-#14893 · E7 Load Admission Primitives and Latency Budget Gate

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #14893
- **Branch:** merged via #16885
- **PR:** #16885
- **Paths:** see #16885
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`52b10d8a`; collated from changes/14893-load-latency-budget-gate-for-the-e7-assu.md)
- **Summary:** E7 load admission primitives and latency budget gate
- **Next step:** Shipped in PR #16885.

### DL-#13777 · Add Paired ML Warm-Start Benchmark Comparison Ledger (Mjx_Benchmark_Lbfgs60 Warm vs Cold) With Pinned Baselines and G1 Gate

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #13777
- **Branch:** gemini/ml-warmstart-ledger-13777
- **PR:** #16876
- **Paths:** src/shared/python/neural_motion/benchmark_comparison_ledger.py,tests/unit/neural_motion/test_benchmark_comparison_ledger_13777.py
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`81406b0f`; collated from changes/13777-add-paired-ml-warm-start-benchmark-compa.md)
- **Summary:** Add paired ML warm-start benchmark comparison ledger (mjx_benchmark_lbfgs60 warm vs cold) with pinned baselines and G1 gate
- **Next step:** Shipped in PR #16876.

### DL-#13191 · Add HRG-H3 Palm-Thumb Retention Grip Topology and Contract

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #13191
- **Branch:** merged via #16685
- **PR:** #16685
- **Paths:** see #16685
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`9a8d8fd8`; collated from changes/13191-add-hrg-h3-palm-thumb-retention-grip-top.md)
- **Summary:** Add HRG-H3 palm-thumb retention grip topology and contract
- **Next step:** Shipped in PR #16685.

### DL-#13045 · Bound OpenSim Lift Render Worker Timeout Inside CI Pytest-Timeout Watchdog

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #13045
- **Branch:** merged via #16726
- **PR:** #16726
- **Paths:** see #16726
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`cd9683d7`; collated from changes/13045-bound-opensim-lift-render-worker-timeout.md)
- **Summary:** Bound OpenSim lift render worker timeout inside CI pytest-timeout watchdog
- **Next step:** Shipped in PR #16726.

### DL-#13044 · Predictive Moco Receipt Records the Convergence Strategy and Run Budget

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #13044
- **Branch:** merged via #16881
- **PR:** #16881
- **Paths:** src/engines/physics_engines/opensim/python/msk_lift_predictive.py, scripts/measure_opensim_predictive_deadlift.py, tests/unit/lifting/test_opensim_predictive_deadlift.py, docs/research/lift_models/lift_models.tex
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`94ea1e85`; collated from changes/13044-predictive-strategy-run-budget.md)
- **Summary:** Predictive Moco receipt records the convergence strategy and run budget
- **Next step:** Owner decision on the convergence strategy, then a converged stage 1 and stage 2 receipt

### DL-#12770 · Add SPN-14B Slice C Same-Swing OpenSim 4.6 Runner, Y_up_Rh to Z_up_Rh Bushing Transforms, and Stop-Wrench Separation Bridge

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #12770
- **Branch:** merged via #16891
- **PR:** #16891
- **Paths:** see #16891
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`f51c377f`; collated from changes/12770-add-spn-14b-slice-c-same-swing-opensim-4.md)
- **Summary:** Add SPN-14b Slice C same-swing OpenSim 4.6 runner, y_up_rh to z_up_rh bushing transforms, and stop-wrench separation bridge
- **Next step:** Shipped in PR #16891.

### DL-#12755 · Record the Owner-Run Licensed Spine Inventory Acceptance as Deferred (DV-12755) and Correct Stale Bruno Asset Statements in the Research Reference

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #12755
- **Branch:** merged via #16878
- **PR:** #16878
- **Paths:** see #16878
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`85c1705a`; collated from changes/12755-record-the-owner-run-licensed-spine-inve.md)
- **Summary:** Record the owner-run licensed spine inventory acceptance as deferred (DV-12755) and correct stale Bruno asset statements in the research reference
- **Next step:** Shipped in PR #16878.

### DL-#12726 · Add the Fail-Closed VAR-07 Private Capture Receipt Provenance Preflight (Scripts/Ci/verify_12726_receipt_provenance.py).

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #12726
- **Branch:** merged via #16856
- **PR:** #16856
- **Paths:** see #16856
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`c0538c58`; collated from changes/12726-add-the-fail-closed-var-07-private-captu.md)
- **Summary:** Add the fail-closed VAR-07 private capture receipt provenance preflight (scripts/ci/verify_12726_receipt_provenance.py).
- **Next step:** Shipped in PR #16856.

### DL-#12723 · NSX-94: Flag Every Swept Frame in the Co-Contraction Trade-Off Evidence

- **State:** shipped
- **Owner:** qwen
- **Issue:** #12723
- **Branch:** oll/12723-nsx94-variance-curve
- **PR:** #16887
- **Paths:** src/shared/python/loop_nullspace/nsx94_tradeoff_report.py,tests/unit/loop_nullspace/test_nsx94_engine_tradeoff_report.py,docs/research/loop_nullspace/evidence/nsx94_cocontraction_tradeoff.json
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`d7998817`; collated from changes/12723-nsx-94-report-now-records-qualified-not.md)
- **Summary:** NSX-94 report now records qualified/NOT_QUALIFIED frame accounting per engine, with the MyoSuite row regenerated on the pinned elbow at the #13717 torques (2/5/200 N m).
- **Next step:** Shipped in PR #16887.

### DL-#12692 · Check_Swing_Provenance Fails Closed on Missing_for_Regeneration Notes

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #12692
- **Branch:** merged via #16880
- **PR:** #16880
- **Paths:** see #16880
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`f0156f21`; collated from changes/12692-check-swing-provenance-fails-closed-on-m.md)
- **Summary:** check_swing_provenance fails closed on missing_for_regeneration notes
- **Next step:** Shipped in PR #16880.

### DL-#12690 · R9c: Receipt the MATLAB R2025b Run of Test_Gs3dx_Appearance and Gate It Headlessly (Release, Every Case Passed, Appearance Hash Current)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #12690
- **Branch:** merged via #16767
- **PR:** #16767, #16894
- **Paths:** see #16767
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`18f88746`; collated from changes/12690-simscape-evidence-bundle-verifier.md)
- **Summary:** R9c: receipt the MATLAB R2025b run of test_gs3dx_appearance and gate it headlessly (release, every case passed, appearance hash current)
- **Next step:** Shipped in PR #16767.

### DL-#12642 · Add Check_Swing_Provenance Validator: Metric-Based Regeneration Verdict (0.1 mm), Fail-Closed Hashes

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #12642
- **Branch:** merged via #16766
- **PR:** #16766, #16781
- **Paths:** see #16766
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`4ea2c659`; collated from changes/12642-swing-provenance-metrics-fail-closed.md)
- **Summary:** Add check_swing_provenance validator: metric-based regeneration verdict (0.1 mm), fail-closed hashes
- **Next step:** Shipped in PR #16766.

### DL-#12593 · Add NSX R2 Four-Way Rank/Nullity Decomposition and Multiplier-Gauge Verifier: Orthogonal Actuation Projectors With Dimension Conservation, Multiplier-Gauge KKT Invariance, Constraint Row-Basis Gauge Comparison, Fail-Closed DbC

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #12593
- **Branch:** merged via #16902
- **PR:** #16902
- **Paths:** see #16902
- **Started:** 2026-12-20
- **Last verified:** 2026-12-20 (`11c446db`; collated from changes/12593-add-nsx-r2-four-way-rank-nullity-decompo.md)
- **Summary:** Add NSX R2 four-way rank/nullity decomposition and multiplier-gauge verifier: orthogonal actuation projectors with dimension conservation, multiplier-gauge KKT invariance, constraint row-basis gauge comparison, fail-closed DbC
- **Next step:** Shipped in PR #16902.

### DL-#16432 · Integrate the Validated Gemini Tasks Byron_Nelson Rev2_Hm08 Appearance Drop With Contract Tests

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16432
- **Branch:** qwen/16432-byron-nelson-hm08
- **PR:** #16439, #16437, #16438, #16440, #16499, #16643, #16928, #16791, #16650
- **Paths:** assets/player_models/gemini_tasks/byron_nelson/rev2_hm08/,tests/unit/model_appearance/test_gemini_tasks_byron_nelson_rev2_hm08.py,.prettierignore,pyproject.toml
- **Started:** 2026-12-13
- **Last verified:** 2026-12-20 (`40cbedfe`; collated from changes/16432-headsettings-enforces-its-vocabulary-ran.md)
- **Summary:** Integrate the validated Gemini Tasks byron_nelson rev2_hm08 appearance drop with contract tests
- **Next step:** Shipped in PR #16439.

### DL-#16430 · Enforce the GolfPose Legal Hold and Timebase Honesty Gates in a Downstream Kinematics Consumer With Zero-Mock Tests.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16430
- **Branch:** feat/16430-golfpose-hold-timebase
- **PR:** #16627, #16556, #16642
- **Paths:** see #16627
- **Started:** 2026-12-13
- **Last verified:** 2026-12-20 (`b44cb377`; collated from changes/16430-wire-fitted-golfpose-swings-into-downstr.md)
- **Summary:** Enforce the GolfPose legal hold and timebase honesty gates in a downstream kinematics consumer with zero-mock tests.
- **Next step:** Shipped in PR #16627.

### DL-#15684 · Club-Fitting Outputs Carry EI Provenance and the Owner Disclosures From the Flex Sweep Into the Shaft Report

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15684
- **Branch:** merged via #16576
- **PR:** #16576, #16586, #16582, #16801, #16649, #16811, #16803, #16786
- **Paths:** see #16576
- **Started:** 2026-12-13
- **Last verified:** 2026-12-20 (`2f427e61`; collated from changes/15684-headless-shaft-flex-control-contract-val.md)
- **Summary:** club-fitting outputs carry EI provenance and the owner disclosures from the flex sweep into the shaft report
- **Next step:** Shipped in PR #16576.

### DL-#15297 · Wrist Zero Can Be Turned Onto the Skinned Forearm Cuffs, the Arm Refit Holds Humeral Twist Near the Fit, and the Address Audit Covers the Subtalar Joints

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15297
- **Branch:** merged via #16594
- **PR:** #16594, #16688
- **Paths:** see #16594
- **Started:** 2026-12-13
- **Last verified:** 2026-12-20 (`10a676d8`; collated from changes/15297-isb-address-position-review.md)
- **Summary:** Wrist zero can be turned onto the skinned forearm cuffs, the arm refit holds humeral twist near the fit, and the address audit covers the subtalar joints
- **Next step:** Merge PR #16688.

### DL-#12583 · Add MATLAB-Free Simscape Slx Probe Inventory (Defusedxml) Reproducing DV-12583 Structural Blockers for GS3DX_Slim

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #12583
- **Branch:** merged via #16521
- **PR:** #16521, #16889
- **Paths:** see #16521
- **Started:** 2026-12-13
- **Last verified:** 2026-12-20 (`d4732d14`; collated from changes/12583-nsx-55-small-export-operator-provenance.md)
- **Summary:** Add MATLAB-free Simscape slx probe inventory (defusedxml) reproducing DV-12583 structural blockers for GS3DX_Slim
- **Next step:** Shipped in PR #16521.

### DL-#12553 · Enforce Fail-Closed DbC Citation, Location, and Assumed Status Validation in Loop_Nullspace.Capacity

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #12553
- **Branch:** merged via #16554
- **PR:** #16554, #16442, #16764
- **Paths:** see #16554
- **Started:** 2026-12-13
- **Last verified:** 2026-12-20 (`efb0421d`; collated from changes/12553-nsx04-cited-value-table-covers-every-ver.md)
- **Summary:** Enforce fail-closed DbC citation, location, and assumed status validation in loop_nullspace.capacity
- **Next step:** Shipped in PR #16554.

### DL-#12737 · SPN-0B Extraction Blocks Name Their Locator and Access Channel; a Test Fails Closed on Verified Blocks Without Rows or a Primary Channel

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #12737
- **Branch:** merged via #16250
- **PR:** #16250, #16291, #16298, #16765
- **Paths:** see #16250
- **Started:** 2026-12-04
- **Last verified:** 2026-12-20 (`03b0ac5e`; collated from changes/12737-point-b2-at-the-single-bruno-2015-supple.md)
- **Summary:** SPN-0b extraction blocks name their locator and access channel; a test fails closed on verified blocks without rows or a primary channel
- **Next step:** Shipped in PR #16250.

### DL-#14561 · Continuation Report Flags Rungs Binding on Assumed (Uncited) Limits and Lists Joints Whose ROM Is Unchecked

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #14561
- **Branch:** merged via #16246
- **PR:** #16246, #16292, #16829, #16827
- **Paths:** see #16246
- **Started:** 2026-12-04
- **Last verified:** 2026-12-20 (`9ce0e099`; collated from changes/14561-show-c5-closure-kernel-strict-speed-devi.md)
- **Summary:** Continuation report flags rungs binding on assumed (uncited) limits and lists joints whose ROM is unchecked
- **Next step:** Shipped in PR #16246.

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
