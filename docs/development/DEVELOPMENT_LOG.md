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
- **PR:** #16620
- **Paths:** see #16620
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`6cc7919f`; collated from changes/16613-type-limiter-limit-with-paramspec-typeva.md)
- **Summary:** Type limiter.limit with ParamSpec/TypeVar and clear auth.py type debt surfaced by the touched-file mypy gate.
- **Next step:** Merge after exact-head review.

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
- **PR:** #16526, #16625
- **Paths:** see #16526
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`d00367e5`; collated from changes/16390-wp1-permissive-preview.md)
- **Summary:** Add club-shaft 2-D keypoint tracking core (masked, never bridged) with model_scenario provenance for the keypoint-to-IK pipeline
- **Next step:** Feed tracked shaft geometry into the image-space IK seed and the browser quick preview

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
- **PR:** #16433, #16623
- **Paths:** assets/club_heads/candidates,tests/unit/assets/test_driver_460cc_candidates_16387.py
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`f0edbb0b`; collated from changes/16387-stage-wp-2-brand-free-3-wood-and-3-hybri.md)
- **Summary:** Stage brand-free 460 cc driver candidates v2 and v3 for owner visual review
- **Next step:** Owner reviews both preview sheets; promote one head in a follow-up PR.

### DL-#16382 · Best-Match Model Features (GRF/CoP Glyphs, Shaft Deflection, Jump-to-Impact) Wired Into the Real Playback GUI

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16382
- **Branch:** claude/16382-best-match-real-gui
- **PR:** #16500
- **Paths:** see #16500
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`bcd694fb`; collated from changes/16382-best-match-model-features-grf-cop-glyphs.md)
- **Summary:** Best-match model features (GRF/CoP glyphs, shaft deflection, jump-to-impact) wired into the real playback GUI
- **Next step:** Merge PR 16500.

### DL-#16344 · Add MultiSenseGolf CC0 Shot-Outcome Adapter Importing Annotation Table Into Canonical SI Shots

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16344
- **Branch:** feat/16344-multisense-golf-adapter
- **PR:** #16446, #16452, #16509
- **Paths:** see #16446
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`720cecf5`; collated from changes/16344-validate-multisense-identity-cells.md)
- **Summary:** Add MultiSenseGolf CC0 shot-outcome adapter importing annotation table into canonical SI shots
- **Next step:** Merge the PR.

### DL-#15829 · WP-3 Asset Governance: CC0/MIT SHA-256 Manifest, External Heavy-Asset Fetch, 512 KB Guard Under Ui/Assets

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15829
- **Branch:** feat/15829-asset-governance
- **PR:** #16573, #16587
- **Paths:** see #16573
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`aa007b9e`; collated from changes/15829-wp-3-asset-governance-detail-tests.md)
- **Summary:** WP-3 asset governance: CC0/MIT SHA-256 manifest, external heavy-asset fetch, 512 KB guard under ui/assets
- **Next step:** Activates once WP-3 (#16573) lands; WP-1/WP-2/WP-4 onward remain in epic #15829

### DL-#15685 · Feedback-Tracked Kinetic Match (K1 Receipt + Tracked Bundle) Behind CLI, REST and MCP; Procedure Doc in Exporter README

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15685
- **Branch:** muse/15685-kinetic-match-ogl15685
- **PR:** #16574, #16584
- **Paths:** see #16574
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`4037ff40`; collated from changes/15685-tracker-settings-plumbing.md)
- **Summary:** Feedback-tracked kinetic match (K1 receipt + tracked bundle) behind CLI, REST and MCP; procedure doc in exporter README
- **Next step:** Stack the K1 feedback-tracked match on this branch, then tune tracker settings on a real best match

### DL-#14559 · SHOW-C3: The Spline_Trust_Region Backend Declares Its Facade and Fails Closed Instead of Reaching Scipy as an Unknown Method

- **State:** in_progress
- **Owner:** unassigned
- **Issue:** #14559
- **Branch:** feat/14559-show-c3-trust-region
- **PR:** #16590, #14687
- **Paths:** see #16590
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`0218c824`; collated from changes/14559-show-c3c-3b-2-guarded-real-run-entry-poi.md)
- **Summary:** SHOW-C3: the spline_trust_region backend declares its facade and fails closed instead of reaching scipy as an unknown method
- **Next step:** Wire the held full-body ladder real run once A6 lands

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

### DL-#9406 · Align CodeMap Pages With Shipped CLI and Tools Package

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #9406
- **Branch:** merged via #16427
- **PR:** #16427
- **Paths:** see #16427
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`c393cfc3`; collated from changes/9406-align-codemap-pages-with-shipped-cli-and.md)
- **Summary:** Align CodeMap Pages With Shipped CLI and Tools Package
- **Next step:** Shipped in PR #16427.

### DL-#16611 · Add Report-Only Suite-Marker Baseline Tracking Workflow With Hard-Fail Collection-Error Flip

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16611
- **Branch:** merged via #16628
- **PR:** #16628
- **Paths:** see #16628
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`ea626a97`; collated from changes/16611-add-report-only-suite-marker-baseline-tr.md)
- **Summary:** Add report-only suite-marker baseline tracking workflow with hard-fail collection-error flip
- **Next step:** Shipped in PR #16628.

### DL-#16609 · Add StrictPhysicalModel Base and Migrate Core Physical-State/Config Schemas

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16609
- **Branch:** refactor/16609-strict-physical-model
- **PR:** #16615
- **Paths:** src/shared/python/motion_pipeline/contracts.py,src/shared/python/motion_pipeline/orchestrator.py
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`4e7d2285`; collated from changes/16609-add-strictphysicalmodel-base-and-migrate.md)
- **Summary:** Add StrictPhysicalModel base and migrate core physical-state/config schemas
- **Next step:** Shipped in PR #16615.

### DL-#16608 · Label Example 02 as an Analytical Toy Model

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16608
- **Branch:** fix/16608-drag-factor
- **PR:** #16614
- **Paths:** examples/02_parameter_sweeps.py,examples/README.md,tests/unit/examples/test_parameter_sweeps_example.py
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`ca9f02b2`; collated from changes/16608-label-examples-02-parameter-sweeps-py-as.md)
- **Summary:** Label examples/02_parameter_sweeps.py as analytical_toy: explicit banner, fixed drag factor constant, DbC range helpers, and tests; results now save under the analytical_toy engine.
- **Next step:** Shipped in PR #16614.

### DL-#16607 · Add a Repo-Wide Anti-Stub AST Gate That Flags Backend Methods Silently Falling Back to Constant Placeholders, With a Shrink-Only Allowlist Holding the Capsuled-Hand Torque-Limit Return.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16607
- **Branch:** merged via #16622
- **PR:** #16622
- **Paths:** see #16622
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`7cf54c70`; collated from changes/16607-add-a-repo-wide-anti-stub-ast-gate-that.md)
- **Summary:** Add a repo-wide anti-stub AST gate that flags backend methods silently falling back to constant placeholders, with a shrink-only allowlist holding the capsuled-hand torque-limit return.
- **Next step:** Shipped in PR #16622.

### DL-#16606 · Standardize STANDARD_GRAVITY on the Canonical GRAVITY_M_S2, Replace the Putting Studio's Shaft-Torque Gravity Literal With PuttingPhysics.GRAVITY_M_S2, Extend the Scoped Gravity Literal Guard to MJCF/URDF/SDF Declarations, and Add a MuJoCo/Drake/Pinocchio Total-Mass Parity Test.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16606
- **Branch:** fix/16606-gravity-parity
- **PR:** #16617
- **Paths:** see #16617
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`0381a23d`; collated from changes/16606-gravity-parity.md)
- **Summary:** Standardize STANDARD_GRAVITY on the canonical GRAVITY_M_S2, replace the putting studio's shaft-torque gravity literal with PuttingPhysics.GRAVITY_M_S2, extend the scoped gravity literal guard to MJCF/URDF/SDF declarations, and add a MuJoCo/Drake/Pinocchio total-mass parity test.
- **Next step:** Shipped in PR #16617.

### DL-#16553 · Examples/01_basic_simulation.py Steps Real MuJoCo When Available and Labels the Analytic Fallback Honestly

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16553
- **Branch:** merged via #16559
- **PR:** #16559
- **Paths:** see #16559
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`a554832c`; collated from changes/16553-examples-01-basic-simulation-py-steps-re.md)
- **Summary:** examples/01_basic_simulation.py steps real MuJoCo when available and labels the analytic fallback honestly
- **Next step:** Shipped in PR #16559.

### DL-#16552 · Add Fast Un-Mocked Core Physics DbC/Conservation Suite (Analytical, Production DoublePendulumDynamics, and Real MuJoCo C-Engine) and Wire It Into the Existing Shadow Workflow-Consolidation Pilot Without Duplicating Workflows

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16552
- **Branch:** test/16552-core-physics-unmocked-suite
- **PR:** #16630, #16577, #16621
- **Paths:** tests/engines/test_core_physics_unmocked_16552.py,.github/workflows/shadow-workflow-consolidation.yml,tests/ci/test_shadow_workflow_consolidation.py
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`36d33a60`; collated from changes/16552-zero-extras-container-example.md)
- **Summary:** Add fast un-mocked core physics DbC/conservation suite (analytical, production DoublePendulumDynamics, and real MuJoCo C-engine) and wire it into the existing shadow workflow-consolidation pilot without duplicating workflows
- **Next step:** Shipped in PR #16630.

### DL-#16550 · Fix Pip Install -E .[All] by Excluding the Unpublished Rust Extra, Document Vendor/Ud-Tools Submodule Init, and Add CITATION.Cff

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16550
- **Branch:** merged via #16565
- **PR:** #16565
- **Paths:** see #16565
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`0910483f`; collated from changes/16550-fix-install-all-citation.md)
- **Summary:** Fix pip install -e .[all] by excluding the unpublished Rust extra, document vendor/ud-tools submodule init, and add CITATION.cff
- **Next step:** Shipped in PR #16565.

### DL-#16549 · Capture Evidence Integrity Guards

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16549
- **Branch:** qwen/16549-capture-evidence-integrity
- **PR:** #16570
- **Paths:** src/shared/python/evidence_integrity/,scripts/ci/validate_committed_evidence.py,tests/unit/evidence_integrity/
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`d71a2219`; collated from changes/16549-add-evidence-integrity-fail-closed-guard.md)
- **Summary:** Add evidence_integrity fail-closed guards for 0-byte captures, empty-file SHA-256, machine-local waiver paths and epoch-zero UTC fallbacks
- **Next step:** Independent exact-head review, then arm by a non-author reviewer

### DL-#16548 · Fix Body_Part_Shapes Foot X/Z Axes and Torso/Hand/Head Mesh Alignment, Add Sha256/Bytes Pins and Coordinate-Frame Metadata, Report AABB Extents in MeshShape, and Add an Offline Asset-Manifest Validator Test

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16548
- **Branch:** merged via #16571
- **PR:** #16571, #16572
- **Paths:** see #16571
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`476b6c16`; collated from changes/16548-normalize-rev2-hm08-manifest-paths-to-po.md)
- **Summary:** Fix body_part_shapes foot X/Z axes and torso/hand/head mesh alignment, add sha256/bytes pins and coordinate-frame metadata, report AABB extents in MeshShape, and add an offline asset-manifest validator test
- **Next step:** Shipped in PR #16571.

### DL-#16546 · Fix Shadow_Hand Scene_Both Repeated Default Class via Per-Hand Defaults Fragments and Add Scene Compile CI Smoke Test.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16546
- **Branch:** merged via #16591
- **PR:** #16591
- **Paths:** see #16591
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`09c93cb4`; collated from changes/16546-fix-shadow-hand-scene-both-repeated-defa.md)
- **Summary:** Fix shadow_hand scene_both repeated default class via per-hand defaults fragments and add scene compile CI smoke test.
- **Next step:** Shipped in PR #16591.

### DL-#16543 · Wire Joint Damping Torque Into Pinocchio Semi-Implicit and RK4 Steppers

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16543
- **Branch:** merged via #16563
- **PR:** #16563
- **Paths:** see #16563
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`5bcd5313`; collated from changes/16543-wire-joint-damping-torque-into-pinocchio.md)
- **Summary:** Wire joint damping torque into Pinocchio semi-implicit and RK4 steppers
- **Next step:** Shipped in PR #16563.

### DL-#16542 · Separate ADR-0062 Torque Response From Rest Acceleration for Four Engines and Check a Physical Pendulum in CI.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16542
- **Branch:** merged via #16567
- **PR:** #16567
- **Paths:** see #16567
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`54b244fd`; collated from changes/16542-separate-adr-0062-torque-response-from-r.md)
- **Summary:** Separate ADR-0062 torque response from rest acceleration for four engines and check a physical pendulum in CI.
- **Next step:** Shipped in PR #16567.

### DL-#16541 · Correct MuJoCo Kinetic Energy, Quaternion Perturbations and Club-Head Virtual Work.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16541
- **Branch:** merged via #16585
- **PR:** #16585
- **Paths:** see #16585
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`ef1ea1b9`; collated from changes/16541-correct-mujoco-kinetic-energy-quaternion.md)
- **Summary:** Correct MuJoCo kinetic energy, quaternion perturbations and club-head virtual work.
- **Next step:** Shipped in PR #16585.

### DL-#16537 · Replace Tautological 0.0 Superposition Residual With MuJoCo Data.Qacc Oracle in Drift_Control/Counterfactuals; Seeded-Bug Tests on Contact-Free Fixture

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16537
- **Branch:** merged via #16580
- **PR:** #16580
- **Paths:** see #16580
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`9fd12fdb`; collated from changes/16537-replace-tautological-0-0-superposition-r.md)
- **Summary:** Replace tautological 0.0 superposition residual with MuJoCo data.qacc oracle in drift_control/counterfactuals; seeded-bug tests on contact-free fixture
- **Next step:** Shipped in PR #16580.

### DL-#16536 · Enforce Mypy in Makefile via Baseline Runner, Reconcile F841/F401/BLE001 Policy, Raise Field-Specific Torque-Spec Errors in Hand_Mobility

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16536
- **Branch:** merged via #16562
- **PR:** #16562
- **Paths:** see #16562
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`56798c20`; collated from changes/16536-enforce-mypy-in-makefile-via-baseline-ru.md)
- **Summary:** Enforce mypy in Makefile via baseline runner, reconcile F841/F401/BLE001 policy, raise field-specific torque-spec errors in hand_mobility
- **Next step:** Shipped in PR #16562.

### DL-#16531 · Enforce Legal Containment: Hold Permission-Only Golfpose_Nycu_Local, Clear the Verified CC0-1.0 MultiSense Hold, Reconcile All 21 License-Ledger Gaps, and Gate Wheel/Sdist Artifacts Against Held Dataset Payloads.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16531
- **Branch:** merged via #16560
- **PR:** #16560
- **Paths:** see #16560
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`920c0b02`; collated from changes/16531-enforce-legal-containment-hold-permissio.md)
- **Summary:** Enforce legal containment: hold permission-only golfpose_nycu_local, clear the verified CC0-1.0 MultiSense hold, reconcile all 21 license-ledger gaps, and gate wheel/sdist artifacts against held dataset payloads.
- **Next step:** Shipped in PR #16560.

### DL-#16529 · Make the Sim_Run Worker Load the Real Engine Runtime, Refuse Engines Without One, and Only Report Success After an Advancing Finite Step With a Runtime Version and a Control-Responsive Trajectory.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16529
- **Branch:** merged via #16603
- **PR:** #16603
- **Paths:** src/sim_run/worker.py,tests/unit/sim_run/test_worker.py
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`47dd0726`; collated from changes/16529-sim-run-worker-fails-loud-on-unsupported.md)
- **Summary:** Make the sim_run worker load the real engine runtime, refuse engines without one, and only report success after an advancing finite step with a runtime version and a control-responsive trajectory.
- **Next step:** Shipped in PR #16603.

### DL-#16528 · Label the README Parity GIF REJECTED, Correct the Readiness and Engine-Capability Claims, and Add a CI Doc-vs-Artifact Truth Gate With TDD Tests

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16528
- **Branch:** merged via #16561
- **PR:** #16561
- **Paths:** see #16561
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`d99ffed8`; collated from changes/16528-readme-parity-truth-gate.md)
- **Summary:** Label the README parity GIF REJECTED, correct the readiness and engine-capability claims, and add a CI doc-vs-artifact truth gate with TDD tests
- **Next step:** Shipped in PR #16561.

### DL-#16525 · Add Deterministic Five-Keyframe QC Selection and Labelled Fit-Still Export for NecroMatcher.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16525
- **Branch:** feat/16525-five-keyframe-qc
- **PR:** #16602
- **Paths:** src/shared/python/workspace/necromatcher_qc_stills.py,src/shared/python/workspace/__init__.py,tests/unit/workspace/test_necromatcher_qc_stills.py,docs/evidence/necromatcher_qc
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`f298de3d`; collated from changes/16525-add-deterministic-five-keyframe-qc-selec.md)
- **Summary:** Add deterministic five-keyframe QC selection and labelled fit-still export for NecroMatcher.
- **Next step:** Shipped in PR #16602.

### DL-#16515 · Fix(Impact): Report ResolvedImpact.Separation_Speed_Mps From the Contact-Point Club Velocity, Not the Club COM, With DbC Postconditions and Off-Centre Regression Tests

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16515
- **Branch:** merged via #16516
- **PR:** #16516
- **Paths:** see #16516
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`61dfaebd`; collated from changes/16515-fix-impact-report-resolvedimpact-separat.md)
- **Summary:** fix(impact): report ResolvedImpact.separation_speed_mps from the contact-point club velocity, not the club COM, with DbC postconditions and off-centre regression tests
- **Next step:** Shipped in PR #16516.

### DL-#16514 · Integrate Compute_Impulse_Metrics With Per-Interval Sample Spacing so Non-Uniform Sample Times Are Exact, and Enforce Monotonic-Time and Impulse-Sign Contracts.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16514
- **Branch:** merged via #16519
- **PR:** #16519
- **Paths:** see #16519
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`826bcf29`; collated from changes/16514-integrate-compute-impulse-metrics-with-p.md)
- **Summary:** Integrate compute_impulse_metrics with per-interval sample spacing so non-uniform sample times are exact, and enforce monotonic-time and impulse-sign contracts.
- **Next step:** Shipped in PR #16519.

### DL-#16497 · Strip Src/Shared/Python/Calc_Backend (Tools Canonical per #16492) and Add Fail-Closed Recurrence Guard; Update Seam Ruling, Divergence Shards, and Baselines.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16497
- **Branch:** merged via #16498
- **PR:** #16498
- **Paths:** see #16498
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`8105049b`; collated from changes/16497-strip-src-shared-python-calc-backend-too.md)
- **Summary:** Strip src/shared/python/calc_backend (Tools canonical per #16492) and add fail-closed recurrence guard; update seam ruling, divergence shards, and baselines.
- **Next step:** Shipped in PR #16498.

### DL-#16485 · Raise Cargo Net Retry/Timeout and Retry Each Maturin Crate Build in the Dockerfile so Transient Crates.Io Stalls No Longer Kill Docker CI; the Dockerfile Contract Accepts the Bounded Retry Loop as Fail-Closed

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16485
- **Branch:** merged via #16488
- **PR:** #16488
- **Paths:** see #16488
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`5d4bffaf`; collated from changes/16485-raise-cargo-net-retry-timeout-and-retry.md)
- **Summary:** Raise Cargo net retry/timeout and retry each maturin crate build in the Dockerfile so transient crates.io stalls no longer kill Docker CI; the Dockerfile contract accepts the bounded retry loop as fail-closed
- **Next step:** Shipped in PR #16488.

### DL-#16478 · Baghouse Endpoint Fails Closed (422) on Non-Finite Outputs, Naming Scalar and Nested Fields

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16478
- **Branch:** merged via #16482
- **PR:** #16482
- **Paths:** see #16482
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`3015d569`; collated from changes/16478-baghouse-endpoint-fails-closed-422-on-no.md)
- **Summary:** Baghouse endpoint fails closed (422) on non-finite outputs, naming scalar and nested fields
- **Next step:** Shipped in PR #16482.

### DL-#16476 · Shard the Calc_Backend Flare Divergence Entries so Publish Divergence Inventory Is Green on Main Again

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16476
- **Branch:** merged via #16496
- **PR:** #16496, #16484, #16477, #16481, #16508
- **Paths:** see #16496
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`2814c191`; collated from changes/16476-shard-retarget-py-inventory-merge-queue.md)
- **Summary:** Shard the calc_backend flare divergence entries so Publish Divergence Inventory is green on main again
- **Next step:** Shipped in PR #16496.

### DL-#16467 · README Curb-Appeal: Release Badge, Hero GIF, Forces/Torques 60/40 Split-Pane GIF, Multi-Backend GIF

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16467
- **Branch:** merged via #16469
- **PR:** #16469
- **Paths:** see #16469
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`d30daab4`; collated from changes/16467-readme-curb-appeal-release-badge-hero-gi.md)
- **Summary:** README curb-appeal: release badge, hero GIF, forces/torques 60/40 split-pane GIF, multi-backend GIF
- **Next step:** Shipped in PR #16469.

### DL-#16466 · Reproducible MuJoCo Showcase GIF Pipeline Guards

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16466
- **Branch:** feat/showcase-16466
- **PR:** #16475
- **Paths:** see #16475
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`c41d1a86`; collated from changes/16466-reproducible-mujoco-showcase-gif-pipelin.md)
- **Summary:** Reproducible MuJoCo showcase GIF pipeline guards
- **Next step:** Shipped in PR #16475.

### DL-#16464 · DTW Alignment, Per-Site RMSE Comparison, and RMSE Heatmap for Motion-Matched Trajectories

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16464
- **Branch:** muse/16464-dtw-comparison
- **PR:** #16471
- **Paths:** see #16471
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`921c2dd4`; collated from changes/16464-dtw-comparison.md)
- **Summary:** DTW alignment, per-site RMSE comparison, and RMSE heatmap for motion-matched trajectories
- **Next step:** Shipped in PR #16471.

### DL-#16463 · Two-Stage MuJoCo Retargeter (Umeyama Scale/Root, ADR-0059 Coupled-Trunk IK) With Synthetic RMSE Contract Tests

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16463
- **Branch:** merged via #16502
- **PR:** #16502
- **Paths:** see #16502
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`a072e826`; collated from changes/16463-two-stage-mujoco-retargeter-umeyama-scal.md)
- **Summary:** Two-stage MuJoCo retargeter (Umeyama scale/root, ADR-0059 coupled-trunk IK) with synthetic RMSE contract tests
- **Next step:** Shipped in PR #16502.

### DL-#16462 · Motion Datasets Canonical Swing Schema and Inspector CLI

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16462
- **Branch:** subq/16462-swing-schema
- **PR:** #16472
- **Paths:** src/shared/python/motion_datasets/__init__.py,src/shared/python/motion_datasets/canonical.py,src/shared/python/motion_datasets/inspect_html.py,src/shared/python/motion_datasets/cli.py,tests/shared/python/motion_datasets,pyproject.toml,docs/agents/shared-infrastructure.md,docs/agents/shared-infrastructure/part-02-sidekick-ai-chat-agentic-assistant.md,docs/user_guide/launchers.md
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`d28c91c1`; collated from changes/16462-motion-datasets-canonical-swing.md)
- **Summary:** Add the SI-unit, Z-up, right-handed CanonicalSwingTrajectory interchange schema (strict stream shapes, finite samples, monotonic time, ordered events, gravity pinned to -Z, canonical SHA-256 fingerprint), a deterministic dependency-free HTML inspector, the ud-swing inspect CLI (exit codes 0/1/2/3), and 81 contract tests.
- **Next step:** Shipped in PR #16472.

### DL-#16461 · Unified Local-Only Dataset Registry, ArtifactSink, CI Denylist, Hold Guards and Golden Swing Fixture (#16461, PR #16474 CI Fix).

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16461
- **Branch:** merged via #16474
- **PR:** #16474
- **Paths:** see #16474
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`fbad183a`; collated from changes/16461-unified-local-only-dataset-registry-arti.md)
- **Summary:** Unified local-only dataset registry, ArtifactSink, CI denylist, hold guards and golden swing fixture (#16461, PR #16474 CI fix).
- **Next step:** Shipped in PR #16474.

### DL-#16455 · Flare Endpoint Fails Closed (422) When Design, Radiation-Zone, or Combustion-Efficiency Outputs Are Non-Finite

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16455
- **Branch:** merged via #16487
- **PR:** #16487
- **Paths:** see #16487
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`2faab09b`; collated from changes/16455-flare-fails-closed-on-non-finite-outputs.md)
- **Summary:** flare endpoint fails closed (422) when design, radiation-zone, or combustion-efficiency outputs are non-finite
- **Next step:** Shipped in PR #16487.

### DL-#16453 · Acid-Gas-Dewpoint Router Fails Closed With 422 on Non-Finite Pressure Outputs Instead of 200 With Null Fields

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16453
- **Branch:** merged via #16468
- **PR:** #16468
- **Paths:** see #16468
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`5c104034`; collated from changes/16453-actionlint-bootstrap-downloads-into-isol.md)
- **Summary:** acid-gas-dewpoint router fails closed with 422 on non-finite pressure outputs instead of 200 with null fields
- **Next step:** Shipped in PR #16468.

### DL-#16451 · Fail Closed With HTTP 422 CALCULATION_ERROR on Non-Finite Pressure-Drop Outputs; Bump Ud-Tools Pin to Tools A239d250d

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16451
- **Branch:** merged via #16470
- **PR:** #16470
- **Paths:** see #16470
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`3ac2e792`; collated from changes/16451-fail-closed-with-http-422-calculation-er.md)
- **Summary:** Fail closed with HTTP 422 CALCULATION_ERROR on non-finite pressure-drop outputs; bump ud-tools pin to Tools a239d250d
- **Next step:** Shipped in PR #16470.

### DL-#16448 · Fail Closed With HTTP 422 on Non-Finite WGS Reactor Equilibrium/Sizing Outputs and Map Sizing ArithmeticError to 422 (Pair of Tools#6309)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16448
- **Branch:** merged via #16450
- **PR:** #16450
- **Paths:** see #16450
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`6f4e7621`; collated from changes/16448-fail-closed-with-http-422-on-non-finite.md)
- **Summary:** Fail closed with HTTP 422 on non-finite WGS reactor equilibrium/sizing outputs and map sizing ArithmeticError to 422 (pair of Tools#6309)
- **Next step:** Shipped in PR #16450.

### DL-#16432 · Integrate the Validated Gemini Tasks Byron_Nelson Rev2_Hm08 Appearance Drop With Contract Tests

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16432
- **Branch:** qwen/16432-byron-nelson-hm08
- **PR:** #16439, #16437, #16438, #16440, #16499
- **Paths:** assets/player_models/gemini_tasks/byron_nelson/rev2_hm08/,tests/unit/model_appearance/test_gemini_tasks_byron_nelson_rev2_hm08.py,.prettierignore,pyproject.toml
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`61f06165`; collated from changes/16432-replay-the-measured-c3d-driver-swing-on.md)
- **Summary:** Integrate the validated Gemini Tasks byron_nelson rev2_hm08 appearance drop with contract tests
- **Next step:** Shipped in PR #16439.

### DL-#16431 · GolfPose PR1: Golfpose_V1 Contract, Adapter and EULA Leak Scanners

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16431
- **Branch:** merged via #16513
- **PR:** #16513
- **Paths:** see #16513
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`e7e777fc`; collated from changes/16431-golfpose-pr1-golfpose-v1-contract-adapte.md)
- **Summary:** GolfPose PR1: golfpose_v1 contract, adapter and EULA leak scanners
- **Next step:** Shipped in PR #16513.

### DL-#16430 · Enforce the GolfPose Legal Hold and Timebase Honesty Gates in a Downstream Kinematics Consumer With Zero-Mock Tests.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16430
- **Branch:** feat/16430-golfpose-hold-timebase
- **PR:** #16627, #16556
- **Paths:** see #16627
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`4125d963`; collated from changes/16430-golfpose-pr2-confidence-gated-golfpose-v.md)
- **Summary:** Enforce the GolfPose legal hold and timebase honesty gates in a downstream kinematics consumer with zero-mock tests.
- **Next step:** Shipped in PR #16627.

### DL-#15684 · Club-Fitting Outputs Carry EI Provenance and the Owner Disclosures From the Flex Sweep Into the Shaft Report

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15684
- **Branch:** merged via #16576
- **PR:** #16576, #16586, #16582
- **Paths:** see #16576
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`5b510a3d`; collated from changes/15684-feature-parity-registration.md)
- **Summary:** club-fitting outputs carry EI provenance and the owner disclosures from the flex sweep into the shaft report
- **Next step:** Shipped in PR #16576.

### DL-#15297 · Wrist Zero Can Be Turned Onto the Skinned Forearm Cuffs, the Arm Refit Holds Humeral Twist Near the Fit, and the Address Audit Covers the Subtalar Joints

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15297
- **Branch:** merged via #16594
- **PR:** #16594
- **Paths:** see #16594
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`0bd12813`; collated from changes/15297-wrist-zero-can-be-turned-onto-the-skinne.md)
- **Summary:** Wrist zero can be turned onto the skinned forearm cuffs, the arm refit holds humeral twist near the fit, and the address audit covers the subtalar joints
- **Next step:** Shipped in PR #16594.

### DL-#15131 · Add Pluggable Per-Finger Clamp Controller Interface With Provider-Resolved Force Limits, Hysteretic Release, Registry, and MuJoCo Reference Implementation (GB7)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15131
- **Branch:** merged via #16510
- **PR:** #16510
- **Paths:** see #16510
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`02e2364c`; collated from changes/15131-add-pluggable-per-finger-clamp-controlle.md)
- **Summary:** Add pluggable per-finger clamp controller interface with provider-resolved force limits, hysteretic release, registry, and MuJoCo reference implementation (GB7)
- **Next step:** Shipped in PR #16510.

### DL-#13763 · HRG-HX6 Licensing Decision ADR for Hand Shape and Size Assets

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #13763
- **Branch:** merged via #16443
- **PR:** #16443
- **Paths:** see #16443
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`a18407da`; collated from changes/13763-hrg-hx6-licensing-decision-adr-for-hand.md)
- **Summary:** HRG-HX6 licensing decision ADR for hand shape and size assets
- **Next step:** Shipped in PR #16443.

### DL-#12583 · Add MATLAB-Free Simscape Slx Probe Inventory (Defusedxml) Reproducing DV-12583 Structural Blockers for GS3DX_Slim

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #12583
- **Branch:** merged via #16521
- **PR:** #16521
- **Paths:** see #16521
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`f1428d63`; collated from changes/12583-add-dependency-free-simscape-slx-probe-i.md)
- **Summary:** Add MATLAB-free Simscape slx probe inventory (defusedxml) reproducing DV-12583 structural blockers for GS3DX_Slim
- **Next step:** Shipped in PR #16521.

### DL-#12553 · Enforce Fail-Closed DbC Citation, Location, and Assumed Status Validation in Loop_Nullspace.Capacity

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #12553
- **Branch:** merged via #16554
- **PR:** #16554, #16442
- **Paths:** see #16554
- **Started:** 2026-12-13
- **Last verified:** 2026-12-13 (`07edec0e`; collated from changes/12553-nsx04-torque-capacity-drop.md)
- **Summary:** Enforce fail-closed DbC citation, location, and assumed status validation in loop_nullspace.capacity
- **Next step:** Shipped in PR #16554.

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

### DL-#16082 · Wire the Closed-Loop Dual-Grip Projection Into the Native_Viewer_Export MuJoCo Worker Behind --Closed-Loop-Grip (#16082).

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16082
- **Branch:** merged via #16114
- **PR:** #16114, #16111, #16090, #16127, #16095, #16099, #16094, #16085, #16084, #16092, #16110, #16091, #16131, #16501
- **Paths:** see #16114
- **Started:** 2026-12-04
- **Last verified:** 2026-12-13 (`7d94a53a`; collated from changes/16082-skinned-body-builds-for-driver-v2-every.md)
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

### DL-#16055 · Pin the Driver_V2_Bundle Lead-Foot Unloading and the Post-Impact Lead-Side CoP Shift as #16055 Defect-2 Evidence, With a Net-CoP Load-Weighted Centroid Invariant on the Real Bundle

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16055
- **Branch:** merged via #16100
- **PR:** #16100, #16067, #16293, #16365, #16503
- **Paths:** see #16100
- **Started:** 2026-12-04
- **Last verified:** 2026-12-13 (`90ba1875`; collated from changes/16055-best-match-driver-render-strikes-the-bal.md)
- **Summary:** Pin the driver_v2_bundle lead-foot unloading and the post-impact lead-side CoP shift as #16055 defect-2 evidence, with a net-CoP load-weighted centroid invariant on the real bundle
- **Next step:** Shipped in PR #16100.

### DL-#16054 · Eliminate Real GRF/Force/Torque Arrow Flicker on Exported Driver_V2_Bundle Renders by Fixing Hysteresis Absent-State Tracking, Raw Floor Clamping, Short-Burst Deglitching, and Extra_Arrows Interpolation

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16054
- **Branch:** merged via #16061
- **PR:** #16061, #16294, #16445
- **Paths:** see #16061
- **Started:** 2026-12-04
- **Last verified:** 2026-12-13 (`c9b38b60`; collated from changes/16054-ghost-force-arrows-and-torque-arcs-hidde.md)
- **Summary:** Eliminate real GRF/force/torque arrow flicker on exported driver_v2_bundle renders by fixing hysteresis absent-state tracking, raw floor clamping, short-burst deglitching, and extra_arrows interpolation
- **Next step:** Shipped in PR #16061.

### DL-#15448 · Add Versioned RenderRigSettings Schema (Render-Rig-V1), MuJoCo Scene_Lighting Bridge, and Reference-Calibrated Frame Qualification

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15448
- **Branch:** merged via #16002
- **PR:** #16002, #16199, #16339, #16518
- **Paths:** see #16002
- **Started:** 2026-12-04
- **Last verified:** 2026-12-13 (`16ecc21c`; collated from changes/15448-calibrate-render-rig-luminance-and-contr.md)
- **Summary:** Add versioned RenderRigSettings schema (render-rig-v1), MuJoCo scene_lighting bridge, and reference-calibrated frame qualification
- **Next step:** Shipped in PR #16002.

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

### DL-#15522 · Add Headless Qt End-to-End Tests Driving the Ball Flight GUI Simulate Click Through Real Physics

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15522
- **Branch:** merged via #15543
- **PR:** #15543, #15631, #15577, #15574, #15568, #15647, #15633, #15634, #15622, #15641, #15630, #15593, #15628, #15640, #15614, #15649, #15618, #15621, #15637, #15561, #15636, #15612, #15563, #15643, #15645, #15601, #15599, #15579, #15605, #15627, #15638, #15588, #15639, #15591, #15607, #15644, #15608, #15582, #16036, #15632, #15620, #15635, #16393, #16407, #16410, #16414, #16412, #16423, #16424, #16512, #16447, #16583, #16444
- **Paths:** see #15543
- **Started:** 2026-11-27
- **Last verified:** 2026-12-13 (`814a9097`; collated from changes/15522-pose-subscriber-qtest-e2e.md)
- **Summary:** Add headless Qt end-to-end tests driving the Ball Flight GUI Simulate click through real physics
- **Next step:** Shipped in PR #15543.

### DL-#15299 · Add a Chest Depth Scale and a Thigh-Front Shift to the CC0 Body Skin Fit as Named Settings, Neutral by Default and Set by the Showpiece Profile

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #15299
- **Branch:** merged via #15325
- **PR:** #15325, #15324, #15317, #15321, #15335, #15314, #15384, #15331, #15316, #15367, #15366, #15303, #15310, #15309, #15328, #15338, #15313, #15336, #15370, #15308, #15386, #15307, #15365, #15371, #15375, #15356, #15376, #15385, #15360, #15353, #15369, #15379, #15347, #15341, #15339, #15349, #15363, #15305, #15326, #15311, #16006, #16434
- **Paths:** see #15325
- **Started:** 2026-11-27
- **Last verified:** 2026-12-13 (`a0645266`; collated from changes/15299-integrate-rev1-body-segment-norms-drop-a.md)
- **Summary:** Add a chest depth scale and a thigh-front shift to the CC0 body skin fit as named settings, neutral by default and set by the showpiece profile
- **Next step:** Shipped in PR #15325.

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
