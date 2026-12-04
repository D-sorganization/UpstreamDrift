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

### DL-#3125 · Trim AGENTS.md to the 3,000-Word Fleet Budget Under Repository_Management#3125 Lever 4, Moving Detail to Docs Pages.

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #3125
- **Branch:** qwen/ud-agents-md-4k-trim
- **PR:** #16135, #16137
- **Paths:** see #16135
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`e34c6fb2`; collated from changes/3125-drop-agents-md-size-gate.md)
- **Summary:** Trim AGENTS.md to the 3,000-word fleet budget under Repository_Management#3125 Lever 4, moving detail to docs pages.
- **Next step:** Independent exact-head review by another provider, then merge.

### DL-#16184 · Check the Inertia Triangle Inequality on Principal Moments so a Rotated Non-Physical Tensor Is Rejected. Pairs Tools #6228.

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16184
- **Branch:** cursor/pair-6228-inertia-triangle
- **PR:** #16188
- **Paths:** see #16188
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`765b1014`; collated from changes/16184-check-the-inertia-triangle-inequality-on.md)
- **Summary:** Check the inertia triangle inequality on principal moments so a rotated non-physical tensor is rejected. Pairs Tools #6228.
- **Next step:** Review the paired Tools #6228 and this port together.

### DL-#16157 · Repair Dead Rust Dispatch in Fsp_Integration (Top-Level Upstream_Physics Import) and Inverse_Dyn_Pinocchio (Native Inverse_Dynamics Outer Loop); Delete Dead Muscle_Equilibrium Dispatch (Python Newton Root Beats Crate Secant Tolerance)

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16157
- **Branch:** qwen/16157-rust-dispatch
- **PR:** #16161
- **Paths:** see #16161
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`16da73b2`; collated from changes/16157-repair-dead-rust-dispatch-in-fsp-integra.md)
- **Summary:** Repair dead Rust dispatch in fsp_integration (top-level upstream_physics import) and inverse_dyn_pinocchio (native inverse_dynamics outer loop); delete dead muscle_equilibrium dispatch (Python Newton root beats crate secant tolerance)
- **Next step:** Independent exact-head PASS from a non-Qwen provider, then merge queue

### DL-#16152 · ADR-0062 Locks Canonical Zvcf/2 (H B Tau), Ztcf/1, Zvbl/1, Zvcp/1, Affine Drift/Control Sub-Components and the Engine Capability Contract (P0)

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16152
- **Branch:** docs/16152-zvcf-v2-p0-adr
- **PR:** #16154, #16156, #16185, #16225, #16228, #16183, #16186
- **Paths:** see #16154
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`f0330227`; collated from changes/16152-p2-pinocchio-zvcf-v2-parity-oracle.md)
- **Summary:** ADR-0062 locks canonical zvcf/2 (H B tau), ztcf/1, zvbl/1, zvcp/1, affine drift/control sub-components and the engine capability contract (P0)
- **Next step:** P2: adapters two at a time (pendulum and putting green first), reproducing the P1 oracles or failing closed.

### DL-#16139 · Check Reviewed Test Retirements at PR Time and Rebalance Three Unit Shards

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16139
- **Branch:** fix/16139-pr-deletions-shard-balance
- **PR:** #16140
- **Paths:** see #16140
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`874c01c2`; collated from changes/16139-check-reviewed-test-retirements-at-pr-ti.md)
- **Summary:** Check Reviewed Test Retirements at PR Time and Rebalance Three Unit Shards
- **Next step:** Review PR and observe complete per-shard CI timings; auto-merge remains off.

### DL-#16120 · ImpactForce.at_Address Now Takes the Lane Calibrated Ground Plane and Rejects a Replay Ball Whose Implied Tee Height Leaves the Legal Range 0 to 101.6 mm, Naming the Measured Height; Pipeline Replay Passes Lane.Ground.Height_m and the Same-Input Closed Loop Resolves Contact.Ground.Height_m From the Run Spec, Refusing an Uncalibrated Plane (TDD, Bounds Mutation-Probed)

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16120
- **Branch:** qwen/16120-ball-tee-contract
- **PR:** #16123
- **Paths:** see #16123
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`654dc757`; collated from changes/16120-impactforce-at-address-now-takes-the-lan.md)
- **Summary:** ImpactForce.at_address now takes the lane calibrated ground plane and rejects a replay ball whose implied tee height leaves the legal range 0 to 101.6 mm, naming the measured height; pipeline replay passes lane.ground.height_m and the same-input closed loop resolves contact.ground.height_m from the run spec, refusing an uncalibrated plane (TDD, bounds mutation-probed)
- **Next step:** Independent exact-head review by a non-Qwen provider, then arm via automerge_guard

### DL-#16117 · Club_Forces Showcase Clips Request the Strict Pinocchio ZTCF/ZVCF Audit and the Manifest Records It per Clip (Schema V2)

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16117
- **Branch:** qwen/16117-showcase-strict-ztcf
- **PR:** #16122
- **Paths:** see #16122
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`e1a58594`; collated from changes/16117-club-forces-showcase-clips-request-the-s.md)
- **Summary:** club_forces showcase clips request the strict Pinocchio ZTCF/ZVCF audit and the manifest records it per clip (schema v2)
- **Next step:** independent exact-head review, then the merge queue

### DL-#16116 · Qc Trace Frame-Gap Check Forgives at Most 2 Ulp of the Largest Reported Stamp, so Exact 60 Fps Clips No Longer Read as Dropped Frames

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16116
- **Branch:** qwen/16116-trace-gap-float-tolerance
- **PR:** #16121
- **Paths:** see #16121
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`0c830b9d`; collated from changes/16116-qc-trace-frame-gap-check-forgives-at-mos.md)
- **Summary:** qc trace frame-gap check forgives at most 2 ulp of the largest reported stamp, so exact 60 fps clips no longer read as dropped frames
- **Next step:** Independent exact-head review by a non-Qwen provider, then arm via automerge_guard

### DL-#16113 · PR-1 of 16112: Stature-Scaled GripSpec Landmarks and Seating Lines, Bounded Roll-Independent Wrist-Set Prior, Generic Weak/Neutral/Strong Overlap Presets With Address V-Rays Measured Against Chin and Right-Eye Landmarks

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16113
- **Branch:** qwen/ud-16113-grip-foundation
- **PR:** #16115
- **Paths:** src/shared/python/grip_spec/landmarks.py,src/shared/python/grip_spec/wrist_set.py,src/shared/python/grip_spec/overlap.py,tests/unit/grip_spec
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`fc7d6595`; collated from changes/16113-grip-landmarks-wrist-set-overlap-presets.md)
- **Summary:** PR-1 of 16112: stature-scaled GripSpec landmarks and seating lines, bounded roll-independent wrist-set prior, generic weak/neutral/strong overlap presets with address V-rays measured against chin and right-eye landmarks
- **Next step:** independent exact-head review, then automerge_guard; PR-2 16114 consumes the landmark set for the curl builders

### DL-#16109 · Native_Viewer_Export Verifies Strict Exporter Wiring at the Run_Export Entry Point and Aborts on a Legacy Grip or Norm_Share Fallback.

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16109
- **Branch:** qwen/16109-1819
- **PR:** #16125, #16119, #16132
- **Paths:** see #16125
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`9c733ca9`; collated from changes/16109-telemetry-sidecar-frame-loop.md)
- **Summary:** native_viewer_export verifies strict exporter wiring at the run_export entry point and aborts on a legacy grip or norm_share fallback.
- **Next step:** Independent non-Qwen exact-head review of qwen/16109-telemetry-sidecar; resolve the qc_gates/__init__.py add/add with held lanes 16101/16103 at whichever merge order occurs.

### DL-#16097 · Full_Body_Mjcf Gains Club_Hand_Partition so the Compiled MuJoCo Club Subtree Carries the Sourced Club Inertial Instead of Club Plus Welded Hands, and the 2000 Titleist 975D / Dynamic Gold X100 Driver Is Registered as a Sourced ClubSpec Restatement

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16097
- **Branch:** qwen/16097-975d-mjcf-club
- **PR:** #16098
- **Paths:** src/engines/physics_engines/mujoco/python/full_body_mjcf.py,src/shared/python/motion_matching/club_models.py,src/shared/python/biomechanics/club_inertia_partition.py,src/shared/python/model_appearance/player_models.py,src/shared/python/model_appearance/player_stature.py,tests/unit/engines/mujoco/test_full_body_mjcf_club_partition.py
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`87818e14`; collated from changes/16097-full-body-mjcf-club-hand-partition-and.md)
- **Summary:** full_body_mjcf gains club_hand_partition so the compiled MuJoCo club subtree carries the sourced club inertial instead of club plus welded hands, and the 2000 Titleist 975D / Dynamic Gold X100 driver is registered as a sourced ClubSpec restatement
- **Next step:** non-Qwen exact-head review; the Tiger 2000 archive re-pin stays open on the steel shaft-material gap and the hash-bound fitted review pose

### DL-#16073 · Extract the Five Mandated Visual-QC Keyframes in the Tiger 2000 Render Path and Record the Measured Five-Keyframe QC Result, Which Does Not Satisfy the Delivery Gate

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16073
- **Branch:** qwen/ud-16073-visualqc
- **PR:** #16126, #16074, #16108
- **Paths:** see #16126
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`0e04c12f`; collated from changes/16073-repair-16073-post-merge-facing-residuals.md)
- **Summary:** extract the five mandated visual-QC keyframes in the Tiger 2000 render path and record the measured five-keyframe QC result, which does not satisfy the delivery gate
- **Next step:** independent non-Qwen exact-head review of the follow-up PR; five-keyframe visual QC stays gated on 15837

### DL-#16042 · Let a Fit Preview Opt Into a Verified VFS Visual Package

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16042
- **Branch:** qwen/16042-fit-preview-visual-package
- **PR:** #16083
- **Paths:** see #16083
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`5c95d776`; collated from changes/16042-let-a-fit-preview-opt-into-a-verified-vfs.md)
- **Summary:** Let a fit preview opt into a verified VFS visual package
- **Next step:** Independent exact-head review, then arm; Linux still needed for the POSIX safe-open read path.

### DL-#16001 · Refine Modern Golfer Grooming From Official Profile Portraits

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #16001
- **Branch:** feat/16001-modern-portrait-grooming
- **PR:** #16005
- **Paths:** src/config/player_appearance_presets.json,tests/unit/model_appearance/test_modern_golfer_grooming.py,docs/research/modern_golfer_grooming,docs/development/evidence/16001-modern-grooming
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`a75d2311`; collated from changes/16001-modern-golfer-grooming.md)
- **Summary:** Refine modern golfer grooming from official profile portraits
- **Next step:** Review source-limited native desktop and phone previews and merge the scoped grooming presets

### DL-#15996 · Add Safe Binding for Verified MuJoCo Visual Packages

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15996
- **Branch:** feat/15996-necromatcher-vfs-binding
- **PR:** #16034
- **Paths:** see #16034
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`77d50856`; collated from changes/15996-add-safe-binding-for-verified-mujoco-vis.md)
- **Summary:** Add safe binding for verified MuJoCo visual packages
- **Next step:** Review the package registration and native binding API against focused package and legacy binding tests.

### DL-#15993 · Verify Explicit MuJoCo VFS Packages by Exact Asset Hashes

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15993
- **Branch:** feat/15993-vfs-package
- **PR:** #15995
- **Paths:** src/shared/python/workspace/necromatcher_vfs.py,tests/unit/workspace/test_necromatcher_vfs_package.py,docs/development/necromatcher-vfs.tex
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`2d92cf10`; collated from changes/15993-bind-optional-mujoco-vfs-package.md)
- **Summary:** Verify explicit MuJoCo VFS packages by exact asset hashes
- **Next step:** Review package integrity, visual-only boundaries, and native physics parity.

### DL-#15987 · Add Complete-Roster Golfer Digest CLI With Independent Export Determinism Checks

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15987
- **Branch:** feat/15987-golfer-digest-cli
- **PR:** #16008, #16077
- **Paths:** scripts/finalize_golfer_delivery.py,scripts/golfer_reviewed_digest.py,tests/unit/model_appearance/test_finalize_golfer_delivery.py,tests/unit/model_appearance/test_golfer_reviewed_digest.py,docs/development/golfer-delivery.md
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`4255ef50`; collated from changes/15987-scope-the-reviewed-digest-scratch-root-m.md)
- **Summary:** Add complete-roster golfer digest CLI with independent export determinism checks
- **Next step:** Independent exact-head review, then arm squash auto-merge.

### DL-#15984 · Print Scratch Golfer Delivery Output and Validate Failure Paths

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15984
- **Branch:** codex/15984-runner-reporting
- **PR:** #15985, #16076
- **Paths:** scripts/prepare_golfer_delivery.py,tests/unit/model_appearance/test_prepare_golfer_delivery.py
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`a9b46446`; collated from changes/15984-scratch-output-path-resolved.md)
- **Summary:** Print scratch golfer delivery output and validate failure paths
- **Next step:** Independent exact-head review of the resolved-path follow-up, then merge queue.

### DL-#15976 · Gate Final Golfer Delivery on Verified Provenance

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15976
- **Branch:** codex/15976-final-delivery-gate
- **PR:** #15986
- **Paths:** see #15986
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`ecaf8012`; collated from changes/15976-gate-final-golfer-delivery-on-verified-p.md)
- **Summary:** Gate final golfer delivery on verified provenance
- **Next step:** Merge, then add the digest CLI and export determinism in #15987.

### DL-#15973 · Scratch Delivery Runner Labels Optional Import Verification as Verified or Not_Run in the Manifest and Defaults MUJOCO_GL to a Platform-Valid Backend.

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15973
- **Branch:** qwen/15973-scratch-delivery-runner
- **PR:** #16075, #15974
- **Paths:** scripts/prepare_golfer_delivery.py,tests/unit/model_appearance/test_prepare_golfer_delivery.py,docs/development/golfer-delivery.md
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`9140feb2`; collated from changes/15973-preserve-private-golfer-delivery-runner.md)
- **Summary:** Scratch delivery runner labels optional import verification as verified or not_run in the manifest and defaults MUJOCO_GL to a platform-valid backend.
- **Next step:** Review the scratch runner; strict final gating follows in #15976

### DL-#15967 · Refine Source-Guided Modern Golfer Palettes and Appearance-Only Builds

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15967
- **Branch:** feat/15967-modern-appearance
- **PR:** #15969
- **Paths:** src/config/player_appearance_presets.json,tests/unit/model_appearance/test_modern_golfer_profiles.py,evidence/appearance/modern-golfer-palettes
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`66bb6125`; collated from changes/15967-modern-golfer-appearance-palettes.md)
- **Summary:** Refine source-guided modern golfer palettes and appearance-only builds
- **Next step:** Review the native before/after appearance previews and merge the scoped palette/build changes

### DL-#15966 · Refine Watson 1980 Visual Palette and Build Candidate

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15966
- **Branch:** feat/15966-watson-1980
- **PR:** #15968
- **Paths:** src/config/player_appearance_presets.json,tests/unit/model_appearance/test_watson_1980_palette.py,scripts/render_watson_1980.py,docs/development/player-models.tex
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`fa8e55cf`; collated from changes/15966-refine-watson-1980-visual-palette-and-bu.md)
- **Summary:** Refine Watson 1980 visual palette and build candidate
- **Next step:** Review dated reference and native physics parity.

### DL-#15960 · Add an Opt-In Baseball Cap With a Lower Crown and Visible Bill While Preserving Existing Cap Styles.

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15960
- **Branch:** feat/15960-baseball-cap-shape
- **PR:** #15963
- **Paths:** see #15963
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`ecfaba3a`; collated from changes/15960-add-an-opt-in-baseball-cap-with-a-lower.md)
- **Summary:** Add an opt-in baseball cap with a lower crown and visible bill while preserving existing cap styles.
- **Next step:** Merge the PR.

### DL-#15959 · Add Bounded CC0 Local Face Detail Controls for Golfer Candidates

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15959
- **Branch:** feat/15959-cc0-face-detail
- **PR:** #15962
- **Paths:** assets/head_cc0,src/shared/python/model_appearance/head_detail.py,src/shared/python/model_appearance/head_mesh.py,src/shared/python/model_appearance/schema.py,tests/unit/model_appearance/test_head_detail.py,docs/research/cc0_face_detail
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`261709fe`; collated from changes/15959-add-bounded-cc0-local-face-detail-contro.md)
- **Summary:** Add bounded CC0 local face detail controls for golfer candidates
- **Next step:** Review native face and physics evidence.

### DL-#15958 · Refine Source-Guided Historical Portrait Candidates

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15958
- **Branch:** feat/15958-historical-appearance
- **PR:** #15989
- **Paths:** src/config/player_appearance_presets.json,tests/unit/model_appearance/test_historical_portrait_candidates.py,scripts/render_historical_portraits.py,docs/development/player-models.tex
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`1c43b8c3`; collated from changes/15958-historical-portrait-candidates.md)
- **Summary:** Refine source-guided historical portrait candidates
- **Next step:** Review tentative visual candidates and native physics parity.

### DL-#15956 · Apply Source-Indexed, Bounded Height/Mass Frame Priors to the Four Contemporary Golfer Candidates While Keeping Visual Body Build Independent.

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15956
- **Branch:** feat/15956-modern-frame-priors
- **PR:** #15961
- **Paths:** see #15961
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`b603b261`; collated from changes/15956-contemporary-frame-priors.md)
- **Summary:** Apply source-indexed, bounded height/mass frame priors to the four contemporary golfer candidates while keeping visual body build independent.
- **Next step:** Independent exact-head review; no source changes to fitted reference-skin physics.

### DL-#15954 · Apply Source-Attributed Physical Frame Priors to Historical Players

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15954
- **Branch:** feat/15954-historical-frame
- **PR:** #15955
- **Paths:** src/config/player_appearance_presets.json,tests/unit/model_appearance/test_historical_frame_priors.py,docs/development/player-models.tex
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`058ccae3`; collated from changes/15954-apply-source-attributed-physical-frame-p.md)
- **Summary:** Apply source-attributed physical frame priors to historical players
- **Next step:** Review source selection and native invariance evidence.

### DL-#15947 · Separate Visual Body Build From a Source-Attributed Sized-Model Frame Prior

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15947
- **Branch:** feat/15947-frame-prior
- **PR:** #15949
- **Paths:** src/shared/python/model_appearance/player_models.py,tests/unit/model_appearance/test_player_frame_prior.py,tests/unit/model_appearance/test_player_frame_inertia.py,docs/development/player-models.tex
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`65454eba`; collated from changes/15947-separate-visual-body-build-from-a-source.md)
- **Summary:** Separate visual body build from a source-attributed sized-model frame prior
- **Next step:** Review source assumptions and native physics tests.

### DL-#15941 · Restore Compilation of the Player Model Research Reference

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15941
- **Branch:** fix/15941-player-latex
- **PR:** #15942
- **Paths:** docs/development/player-models.tex
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`30837312`; collated from changes/15941-fix-player-model-reference-latex.md)
- **Summary:** Restore compilation of the player model research reference
- **Next step:** Review the LaTeX math package fix

### DL-#15935 · Fix Qt-Safe Dashboard Teardown Callback

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15935
- **Branch:** fix/15935-qt-destruction-callback
- **PR:** #15939
- **Paths:** see #15939
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`20b7b025`; collated from changes/15935-fix-qt-safe-dashboard-teardown-callback.md)
- **Summary:** Fix Qt-safe dashboard teardown callback
- **Next step:** Merge the teardown fix after CI.

### DL-#15929 · Necromatcher Model Bundle Storage

- **State:** in_review
- **Owner:** codex
- **Issue:** #15929
- **Branch:** feat/15929-necromatcher-atomic-bundles
- **PR:** #15930
- **Paths:** src/shared/python/workspace/necromatcher.py,tests/unit/workspace/test_necromatcher_catalog_bundle.py
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`aa211b53`; collated from changes/15929-add-atomic-hash-bound-necromatcher-model.md)
- **Summary:** Add atomic hash-bound Necromatcher model bundle persistence
- **Next step:** Merge the atomic library bundle prerequisite before opening catalog import.

### DL-#15928 · Add Bounded, Visibly Irregular Short-Curl Relief to the Existing Closed Scalp Hair Shell

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15928
- **Branch:** feat/15928-visible-curls
- **PR:** #15953
- **Paths:** src/shared/python/model_appearance/head_hair.py,src/shared/python/model_appearance/head_hair_styles.py,src/shared/python/model_appearance/schema.py,src/shared/python/model_appearance/appearance_v1.schema.json,tests/unit/model_appearance/test_hair_styles.py,scripts/render_hair_styles.py,docs/research/tousled_wave_hair_reference/tousled_wave_hair_reference.tex,docs/development/evidence/appearance/short_curls/,changes/15928-short-curl-relief.md
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`cc4a118e`; collated from changes/15928-short-curl-relief.md)
- **Summary:** Add bounded, visibly irregular short-curl relief to the existing closed scalp hair shell
- **Next step:** Confirm exact-head hairstyle, native-physics, documentation, and architecture checks; inspect desktop and phone previews.

### DL-#15927 · Add Opt-In Dense Short Beard Appearance

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15927
- **Branch:** feat/15927-rahm-full-beard
- **PR:** #15944
- **Paths:** src/shared/python/model_appearance/appearance_v1.schema.json,src/shared/python/model_appearance/head.py,src/shared/python/model_appearance/head_features.py,src/shared/python/model_appearance/head_mesh.py,src/shared/python/model_appearance/library.py,src/shared/python/model_appearance/schema.py,tests/unit/model_appearance/test_short_beard.py,docs/development/full_body_models/appearance_reference/short_beard.tex,docs/development/evidence/appearance/dense_short_beard/render_preview.py,docs/development/evidence/appearance/dense_short_beard/desktop_front.png,docs/development/evidence/appearance/dense_short_beard/desktop_profile.png,docs/development/evidence/appearance/dense_short_beard/phone_front.png,docs/development/evidence/appearance/dense_short_beard/phone_profile.png
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`4a659398`; collated from changes/15927-add-dense-short-beard-style.md)
- **Summary:** Add opt-in dense short beard appearance
- **Next step:** Review Rahm reference render and verify unchanged native physics

### DL-#15919 · Estimate Sized Golfer Limb Inertias From Joint Axes

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15919
- **Branch:** feat/15919-limb-frame-inertia
- **PR:** #15943
- **Paths:** src/shared/python/model_appearance/player_frame_inertia.py,src/shared/python/model_appearance/player_stature.py,tests/unit/model_appearance/test_player_limb_inertia.py,docs/development/player-limb-inertia.tex
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`7ca587b3`; collated from changes/15919-estimate-sized-golfer-limb-inertias-from.md)
- **Summary:** Estimate sized golfer limb inertias from joint axes
- **Next step:** Review limb frames and native inertia evidence

### DL-#15918 · Necromatcher Catalog Import

- **State:** in_progress
- **Owner:** unassigned
- **Issue:** #15918
- **Branch:** feat/15918-necromatcher-model-import
- **PR:** #15957
- **Paths:** see #15957
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`7a0d9305`; collated from changes/15918-safely-import-catalog-models-into-a-sele.md)
- **Summary:** Safely import catalog models into a selected Necromatcher library
- **Next step:** Verify source hashes and native binding for sized and appearance-only imports.

### DL-#15909 · Estimate Sized Golfer Torso Inertias From Frame Build

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15909
- **Branch:** feat/15909-frame-inertia
- **PR:** #15915
- **Paths:** src/shared/python/model_appearance/player_frame_inertia.py,src/shared/python/model_appearance/player_stature.py,src/shared/python/model_appearance/player_models.py,tests/unit/model_appearance/test_player_frame_inertia.py,docs/development/player-models.tex
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`f52c1801`; collated from changes/15909-estimate-sized-golfer-torso-inertias-fro.md)
- **Summary:** Estimate sized golfer torso inertias from frame build
- **Next step:** Review inertia estimate and native dynamics evidence

### DL-#15908 · Add Four Historical Golfer Appearance Candidates

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15908
- **Branch:** feat/15908-historic-profiles
- **PR:** #15914
- **Paths:** src/config/player_appearance_presets.json,tests/unit/model_appearance/test_historic_golfer_profiles.py,tests/unit/model_appearance/test_player_profiles.py,docs/development/player-models.tex
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`b180af2c`; collated from changes/15908-add-four-historical-golfer-appearance-ca.md)
- **Summary:** Add four historical golfer appearance candidates
- **Next step:** Review sourced profiles and provisional Moe mass

### DL-#15907 · Add Watson Norman and Knudson Golfer Profiles

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15907
- **Branch:** feat/15907-classic-profiles
- **PR:** #15912
- **Paths:** src/config/player_appearance_presets.json,tests/unit/model_appearance/test_classic_golfer_profiles.py,tests/unit/model_appearance/test_player_profiles.py,docs/development/player-models.tex
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`0630ca92`; collated from changes/15907-add-watson-norman-and-knudson-golfer-pro.md)
- **Summary:** Add Watson Norman and Knudson golfer profiles
- **Next step:** Review catalog and produce verified native models

### DL-#15903 · Add Conforming Short Beard Visual Style

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15903
- **Branch:** feat/15903-short-beard
- **PR:** #15921
- **Paths:** src/shared/python/model_appearance/library.py,src/shared/python/model_appearance/head.py,src/shared/python/model_appearance/head_features.py,src/shared/python/model_appearance/head_mesh.py,src/shared/python/model_appearance/schema.py,src/shared/python/model_appearance/appearance_v1.schema.json,tests/unit/model_appearance/test_short_beard.py,docs/development/full_body_models/appearance_reference/short_beard.tex
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`fcc58c3e`; collated from changes/15903-add-conforming-short-beard-visual-style.md)
- **Summary:** Add conforming short beard visual style
- **Next step:** Review native beard renders and physics evidence

### DL-#15901 · Add a Closed-Shell Tousled-Wave Hairstyle

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15901
- **Branch:** feat/15901-wavy-hair
- **PR:** #15922
- **Paths:** src/shared/python/model_appearance/head_hair.py, src/shared/python/model_appearance/head_hair_styles.py, src/shared/python/model_appearance/schema.py, src/shared/python/model_appearance/appearance_v1.schema.json, tests/unit/model_appearance/test_hair_styles.py, docs/research/tousled_wave_hair_reference/tousled_wave_hair_reference.tex
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`181c9697`; collated from changes/15901-tousled-wave-hairstyle.md)
- **Summary:** Add a closed-shell tousled-wave hairstyle
- **Next step:** Confirm the exact pull request head passes code-quality, architecture-budget, documentation, and hairstyle tests.

### DL-#15900 · Add Bounded Visual Golfer Body Build Control

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15900
- **Branch:** feat/15900-body-build
- **PR:** #15904
- **Paths:** src/shared/python/model_appearance/body_skin_fit.py,src/shared/python/model_appearance/schema.py,src/shared/python/model_appearance/appearance_v1.schema.json,src/engines/physics_engines/mujoco/python/body_skin_layer.py,tests/unit/model_appearance/test_body_build.py,docs/development/player-models.tex
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`8597637e`; collated from changes/15900-add-bounded-visual-golfer-body-build-con.md)
- **Summary:** Add bounded visual golfer body build control
- **Next step:** Review native skin and physics evidence

### DL-#15899 · Add Portable Source-Attributed Golfer Delivery Bundle Packager and Verifier (#15899, Epic #15894)

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15899
- **Branch:** qwen/15894-15899-delivery-verify
- **PR:** #16086
- **Paths:** see #16086
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`60d2c26c`; collated from changes/15899-add-portable-source-attributed-golfer-de.md)
- **Summary:** Add portable source-attributed golfer delivery bundle packager and verifier (#15899, epic #15894)
- **Next step:** Independent exact-head review of PR; operator-reviewed final digest still gates the final bundle publication

### DL-#15898 · Record Private Reference Footage for Additional Golfers

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15898
- **Branch:** docs/15898-golfer-footage
- **PR:** #15910
- **Paths:** docs/development/historical_capture/golfer-expansion-acquisition-2026-11-27.json,docs/development/historical_capture/golfer-expansion-acquisition-2026-11-27.md
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`f4c03954`; collated from changes/15898-record-private-reference-footage-for-add.md)
- **Summary:** Record private reference footage for additional golfers
- **Next step:** Review source provenance and use clips in model validation

### DL-#15896 · Add Four Contemporary Golfer Appearance Profiles

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15896
- **Branch:** feat/15896-modern-golfers
- **PR:** #15906
- **Paths:** src/config/player_appearance_presets.json,tests/unit/model_appearance/test_modern_golfer_profiles.py,tests/unit/model_appearance/test_player_profiles.py
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`d7fa34ea`; collated from changes/15896-add-four-contemporary-golfer-appearance.md)
- **Summary:** Add four contemporary golfer appearance profiles
- **Next step:** Review sourced candidates and generate verified models

### DL-#15895 · Add a Source-Attributed Mac O'Grady Appearance Profile

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15895
- **Branch:** feat/15894-golfer-expansion
- **PR:** #15902
- **Paths:** [src/config/player_appearance_presets.json, tests/unit/model_appearance/test_player_profiles.py, docs/development/player-models.tex]
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`e3ecff6e`; collated from changes/15895-add-mac-ogrady-appearance-profile.md)
- **Summary:** Add a source-attributed Mac O'Grady appearance profile
- **Next step:** Review the Mac O'Grady profile and merge the pull request.

### DL-#15882 · Rotate SPEC.md Change-Log Archive Wave 4

- **State:** in_review
- **Owner:** qwen-oglaptop-4
- **Issue:** #15882
- **Branch:** qwen-oglaptop-4/15882-spec-archive-wave4
- **PR:** #15983
- **Paths:** SPEC.md,docs/spec/CHANGELOG_ARCHIVE.md,tests/unit/repo_hygiene/test_spec_archive.py
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`0f847d02`; collated from changes/15882-rotate-spec-md-archive-wave4.md)
- **Summary:** Rotate SPEC.md change-log archive wave 4
- **Next step:** Merge; SPEC.md keeps 79 KB of headroom until wave 5.

### DL-#15865 · Narrow Snead Straw Brim and Tip Period Caps Forward

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15865
- **Branch:** feat/15865-cap-fit
- **PR:** #15866
- **Paths:** src/shared/python/model_appearance/head_cap.py,tests/unit/model_appearance/test_period_hats.py,docs/development/full_body_models/appearance_reference/period_hats.tex
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`7c7f0af2`; collated from changes/15865-narrow-snead-straw-brim-and-tip-period-c.md)
- **Summary:** Narrow Snead straw brim and tip period caps forward
- **Next step:** Review native cap fit and render evidence

### DL-#15860 · Reaction_Zvcf Counts Gravity Once, in the Drift, by Solving the Control Reaction With Bias and Closure Drift Held at Zero

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15860
- **Branch:** fix/fc-017-reaction-zvcf
- **PR:** #15870
- **Paths:** see #15870
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`b32ede36`; collated from changes/15860-reaction-zvcf-gravity-once.md)
- **Summary:** reaction_zvcf counts gravity once, in the drift, by solving the control reaction with bias and closure drift held at zero
- **Next step:** Merge PR 15870 after exact-head CI is green.

### DL-#15858 · ReplayHarness Gates Base-of-Support Foot Selection on Aggregated Per-Foot Normal Load, so a Foot Loaded Across Sub-Threshold Contacts Stays in the Double-Support Hull

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15858
- **Branch:** claude/15858-bilateral-cop-bos-hull
- **PR:** #15868
- **Paths:** see #15868
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`41ece1a2`; collated from changes/15858-cop-hull-per-foot-load-aggregation.md)
- **Summary:** ReplayHarness gates base-of-support foot selection on aggregated per-foot normal load, so a foot loaded across sub-threshold contacts stays in the double-support hull
- **Next step:** Merge PR 15868 after exact-head CI is green.

### DL-#15854 · Add Appearance-Only Cap-Style Overrides to Player Exports

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15854
- **Branch:** feat/15854-cap-options
- **PR:** #15857
- **Paths:** `src/shared/python/model_appearance/player_models.py`, `scripts/export_player_models.py`, `tests/unit/model_appearance/test_player_models.py`, `docs/development/player-models.tex`, and `AGENT_HANDOFF.md`.
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`d6b548c3`; collated from changes/15854-add-appearance-only-cap-style-overrides.md)
- **Summary:** Add appearance-only cap-style overrides to player exports
- **Next step:** Merge the validated cap-style exporter override.

### DL-#15849 · Refine Five Historical Golfer Faces and Hair From Portrait References While Preserving Physical Models.

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15849
- **Branch:** qwen/15849-legend-portraits
- **PR:** #16093
- **Paths:** src/config/player_appearance_presets.json,scripts/refresh_player_skins.py,assets/player_models/legends,docs/development/legend-portrait-revision.tex
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`930809cf`; collated from changes/15849-refine-legend-portraits.md)
- **Summary:** Refine five historical golfer faces and hair from portrait references while preserving physical models.
- **Next step:** Independent exact-head review of the refreshed delivery, then arm squash auto-merge.

### DL-#15848 · Add Visual-Only Period-Inspired Hair Silhouettes

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15848
- **Branch:** feat/15848-hair-styles
- **PR:** #15851
- **Paths:** [src/shared/python/model_appearance, scripts/render_hair_styles.py, tests/unit/model_appearance/test_hair_styles.py]
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`7ea66ae5`; collated from changes/15848-add-period-inspired-hair-styles.md)
- **Summary:** Add visual-only period-inspired hair silhouettes
- **Next step:** Use the shared silhouettes in the verified legend portrait delivery.

### DL-#15847 · Add Bounded Visual Facial Sculpt Controls and Optional Moustache Geometry

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15847
- **Branch:** feat/15847-head-sculpt
- **PR:** #15855
- **Paths:** src/shared/python/model_appearance,tests/unit/model_appearance,docs/development/portrait-sculpt.tex,docs/development/evidence/appearance/portrait_sculpt
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`8fd22f99`; collated from changes/15847-bounded-portrait-sculpt.md)
- **Summary:** Add bounded visual facial sculpt controls and optional moustache geometry
- **Next step:** Merge the shared controls, then tune and verify five golfer likenesses in #15849.

### DL-#15837 · Score the Markerless Null Baseline on the Same Population as the Candidate

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15837
- **Branch:** qwen-ct-1/15837-null-population-fix
- **PR:** #15917, #15844, #16141, #16155, #15951, #15950, #15877, #15876, #15878, #15885, #15890
- **Paths:** see #15917
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`faa661ad`; collated from changes/15837-wp6-track-d-pd-controller.md)
- **Summary:** Score the markerless null baseline on the same population as the candidate
- **Next step:** Merge Track D controller PR and integrate with WP6 scorecard.

### DL-#15830 · Pin the Ud-Sim --Help Cold-Start Import Boundary as a Regression Guard

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15830
- **Branch:** fix/ud-sim-headless-import-boundary-15830
- **PR:** #15978
- **Paths:** see #15978
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`dcf18108`; collated from changes/15830-ud-sim-cli-headless-boundary.md)
- **Summary:** Pin the ud-sim --help cold-start import boundary as a regression guard
- **Next step:** Merge PR 15978 once SPEC freshness is green.

### DL-#15805 · WP-1: Clubhead Orientation Audit, Displacement-Derived Forward Travel Vectors, and Headless Orthographic Verification Frame

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15805
- **Branch:** ag/15805-wp1-clubhead-orientation
- **PR:** #15925, #15923, #15926, #15924, #15988, #15991
- **Paths:** see #15925
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`3b6a27f1`; collated from changes/15805-wp6-matched-camera-verification.md)
- **Summary:** WP-1: clubhead orientation audit, displacement-derived forward travel vectors, and headless orthographic verification frame
- **Next step:** Review and merge WP-6 matched-camera verification PR

### DL-#15793 · Freeze MuJoCo Canonical-V2 / Capture-A Reference Fixture Schema and Integrity Checks (A1)

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15793
- **Branch:** ag/15793-a1-canonical-v2-fixture
- **PR:** #15934, #15842, #15931, #15990, #15994, #16209, #16212
- **Paths:** see #15934
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`ec4bbf74`; collated from changes/15793-a5-track-b-mass-inertia-delta.md)
- **Summary:** Freeze MuJoCo canonical-v2 / capture-A reference fixture schema and integrity checks (A1)
- **Next step:** Merge, then land the RRA mass-adjustment and residual bounds contract.

### DL-#15788 · Eliminate GRF, Force, and Torque Arrow Flicker via Time Interpolation, Butterworth Filtering, and Hysteresis

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15788
- **Branch:** ag/15788-arrow-flicker-interpolation
- **PR:** #15946
- **Paths:** see #15946
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`210f0bd8`; collated from changes/15788-arrow-flicker-interpolation.md)
- **Summary:** Eliminate GRF, force, and torque arrow flicker via time interpolation, Butterworth filtering, and hysteresis
- **Next step:** Merge after CI green

### DL-#15787 · Add Native Canonical-V2 TW_ProV1 Trial Contract and SHA-256-Pinned Threshold Fixture (CO-10 T2-WP1)

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15787
- **Branch:** ag/15787-wp1-canonical-v2-trial
- **PR:** #15880, #15873, #15887, #15889, #15891
- **Paths:** see #15880
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`009841fc`; collated from changes/15787-wp7-matrix-report-package.md)
- **Summary:** Add native canonical-v2 TW_ProV1 trial contract and SHA-256-pinned threshold fixture (CO-10 T2-WP1)
- **Next step:** Review workbook matrix qualification, #15725 comparison payload, and non-gating #15837 shaft cross-check under #15787.

### DL-#15735 · Add SRP-8 Single-Pass Multi-Camera and Phase-Still GPU Multiplexer

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15735
- **Branch:** ag/15735-srp8-gpu-multiplexer
- **PR:** #15975
- **Paths:** src/tools/swing_report_package/gpu_multiplexer.py,tests/unit/tools/swing_report_package/test_gpu_multiplexer_15735.py
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`c260f72d`; collated from changes/15735-srp8-gpu-multiplexer.md)
- **Summary:** Add SRP-8 single-pass multi-camera and phase-still GPU multiplexer
- **Next step:** Review SRP-8 DAG multiplexing, failure isolation, checkpointing, and parity checks.

### DL-#15734 · Add SRP-7 Registry-Generated SOPs, Biomechanical Semantic Glossary, and List/Describe CLI.

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15734
- **Branch:** ag/15734-srp7-registry-sops-glossary
- **PR:** #15936
- **Paths:** see #15936
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`dea3b78a`; collated from changes/15734-srp7-registry-sops-glossary.md)
- **Summary:** Add SRP-7 registry-generated SOPs, biomechanical semantic glossary, and list/describe CLI.
- **Next step:** Merge after CI green.

### DL-#15693 · Add Slice 5 Null-Space Strategy Energy/Momentum Ledger Comparison on #15494 Bundles; Remediated Exact-Head Review Findings (Ranking Restricted to Complete Rows, Provenance Carried Into Metrics Output, _Max_Res/_Ang_Imp Fail-Closed Guards Pinned by Tests)

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15693
- **Branch:** ag/15693-ledger-slice5-nullspace-comparison
- **PR:** #16007
- **Paths:** src/shared/python/physics/energy_ledger_nullspace_comparison.py,tests/unit/physics/test_energy_ledger_nullspace_comparison_15693.py,docs/shared_tools/divergence_inventory.v2.jsonl
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`6fb8e2a1`; collated from changes/15693-energy-ledger-nullspace-comparison.md)
- **Summary:** Add Slice 5 null-space strategy energy/momentum ledger comparison on #15494 bundles; remediated exact-head review findings (ranking restricted to complete rows, provenance carried into metrics output, _max_res/_ang_imp fail-closed guards pinned by tests)
- **Next step:** Independent non-Qwen exact-head re-review of the remediated head, then author-model label and arm (#15693, Refs #15688)

### DL-#15692 · Add 3D Viewer Overlay Linkage, 2-Family Cap, ZTCF+ZVCF Gating, and #15663 Audit

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15692
- **Branch:** ag/15692-ledger-slice4-viewer-linkage
- **PR:** #16004
- **Paths:** src/shared/python/physics/energy_ledger_viewer_linkage.py,tests/unit/physics/test_energy_ledger_viewer_linkage_15692.py,docs/shared_tools/divergence_inventory.v2.jsonl
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`73f59854`; collated from changes/15692-energy-ledger-viewer-linkage.md)
- **Summary:** Add 3D viewer overlay linkage, 2-family cap, ZTCF+ZVCF gating, and #15663 audit
- **Next step:** Review and merge Slice 4 energy ledger 3D viewer overlay linkage (#15692)

### DL-#15691 · Add Synchronized Signed Component Carpets and Cumulative Impulse/Work Waterfalls

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15691
- **Branch:** ag/15691-energy-ledger-carpets-waterfalls
- **PR:** #15981
- **Paths:** src/shared/python/physics/energy_ledger_charts.py,tests/unit/physics/test_energy_ledger_charts_15691.py,docs/shared_tools/divergence_inventory.v2.jsonl
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`1f04d4a4`; collated from changes/15691-energy-ledger-carpets-waterfalls.md)
- **Summary:** Add synchronized signed component carpets and cumulative impulse/work waterfalls
- **Next step:** Review and merge Slice 3 energy ledger carpets and waterfalls (#15691, Refs #15688)

### DL-#15690 · Add Per-Segment & System Momentum/Energy Balance Evaluator and Versioned Tolerance Policies

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15690
- **Branch:** ag/15690-energy-ledger-evaluator
- **PR:** #15972
- **Paths:** src/shared/python/physics/energy_ledger_evaluator.py,tests/unit/physics/test_energy_ledger_evaluator_15690.py,docs/shared_tools/divergence_inventory.v2.jsonl
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`fff198ed`; collated from changes/15690-energy-ledger-evaluator.md)
- **Summary:** Add per-segment & system momentum/energy balance evaluator and versioned tolerance policies
- **Next step:** Review and merge Slice 2 energy ledger evaluator (#15690, Refs #15688)

### DL-#15689 · Add Engine-Agnostic Momentum & Energy Ledger Contract, Adapters, and Analytic Fixtures

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15689
- **Branch:** ag/15689-energy-ledger-contract
- **PR:** #15911
- **Paths:** src/shared/python/physics/energy_ledger_contract.py,tests/unit/physics/test_energy_ledger_contract.py
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`a4b50c0e`; collated from changes/15689-energy-ledger-contract.md)
- **Summary:** Add engine-agnostic momentum & energy ledger contract, adapters, and analytic fixtures
- **Next step:** Review and merge Slice 1 energy ledger contract (#15689, Refs #15688)

### DL-#15673 · Migrate Baked Legacy Specs to SubjectProfile Presets and Canonical-V2 Model Pins

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15673
- **Branch:** ag/15673-legacy-spec-migration
- **PR:** #15980
- **Paths:** src/shared/python/motion_matching/legacy_spec_migration.py,tests/unit/motion_matching/test_legacy_spec_migration_15673.py
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`ec4063a7`; collated from changes/15673-legacy-spec-migration.md)
- **Summary:** Migrate baked legacy specs to SubjectProfile presets and canonical-v2 model pins
- **Next step:** Review and merge PR.

### DL-#15672 · Add ModelDefinition, SubjectProfile, MatchArtifact Contracts and Rebuildable Manifest/Resolver

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15672
- **Branch:** ag/15672-model-library-contracts
- **PR:** #15916
- **Paths:** src/shared/python/motion_matching/model_library_contracts.py,tests/unit/motion_matching/test_model_library_contracts.py
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`f607a6ed`; collated from changes/15672-model-library-contracts.md)
- **Summary:** Add ModelDefinition, SubjectProfile, MatchArtifact contracts and rebuildable manifest/resolver
- **Next step:** Merge PR for #15672

### DL-#15671 · Adds the Content-Hash Dedupe Verdict to the Legacy Spec Inventory: Each Duplicate Is Classified Bundle-Pinned or Reclaimable, Assert_Removal_Safe Fails Closed on Bundle Copies, and Find_Unscanned_Spec_Paths Proves the Inventory Roots Are Complete (27 Copies, 2 Clusters, 58190 Bytes Pinned, 0 Reclaimable)

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15671
- **Branch:** qwen/15671-spec-dedupe-execution
- **PR:** #16087, #16032
- **Paths:** see #16087
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`346a560d`; collated from changes/15671-legacy-spec-inventory-dedupe.md)
- **Summary:** Adds the content-hash dedupe verdict to the legacy spec inventory: each duplicate is classified bundle-pinned or reclaimable, assert_removal_safe fails closed on bundle copies, and find_unscanned_spec_paths proves the inventory roots are complete (27 copies, 2 clusters, 58190 bytes pinned, 0 reclaimable)
- **Next step:** Independent exact-head review by a non-Qwen provider; do not self-verify or arm

### DL-#15669 · Bidirectional Video/Model Overlay & Camera Perspective Matching (Slice 1)

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15669
- **Branch:** feat/15669-video-model-overlay
- **PR:** #15676
- **Paths:** see #15676
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`31be3e0e`; collated from changes/15669-bidirectional-video-model-overlay-camera.md)
- **Summary:** Bidirectional video/model overlay & camera perspective matching (Slice 1)
- **Next step:** Merge the PR.

### DL-#15667 · Carry Optional GolferModelLock in ModelPackEntry and ModelRegistry With Canonical Lock Validation

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15667
- **Branch:** ag/15667-golfer-lock-registry
- **PR:** #15970
- **Paths:** see #15970
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`3e4c96f1`; collated from changes/15667-golfer-lock-registry.md)
- **Summary:** Carry optional GolferModelLock in ModelPackEntry and ModelRegistry with canonical lock validation
- **Next step:** Merge after CI green

### DL-#15666 · Add Slice 5 Sequential and Isolated Joint Kinematics With Synthetic Arm+Club FK Fixture

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15666
- **Branch:** ag/15666-sequential-isolated-kinematics
- **PR:** #15938
- **Paths:** see #15938
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`92c16b4c`; collated from changes/15666-sequential-isolated-kinematics.md)
- **Summary:** Add Slice 5 sequential and isolated joint kinematics with synthetic arm+club FK fixture
- **Next step:** Merge after CI green

### DL-#15665 · Flight-UI Slice 4: Add Deterministic Parkland Tree-Lined Fairway Geometry, Showcase Camera Presets, Flight-Arc Framing, and HUD Layout Config.

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15665
- **Branch:** ag/15665-flight-ui-parkland-fairway
- **PR:** #15982
- **Paths:** see #15982
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`aeead7a2`; collated from changes/15665-flight-ui-parkland-fairway.md)
- **Summary:** Flight-UI Slice 4: Add deterministic parkland tree-lined fairway geometry, showcase camera presets, flight-arc framing, and HUD layout config.
- **Next step:** Integrate parkland fairway geometry and showcase camera presets into the interactive Flight-UI viewport (#15660).

### DL-#15664 · Biomechanics Slice 3: Kwon FSP, MacKenzie Net Force, TrackMan & Hogan Planes + WSCG Quiver Overlay

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15664
- **Branch:** ag/15664-biomech-planes-quiver
- **PR:** #15940
- **Paths:** see #15940
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`40db2b41`; collated from changes/15664-biomech-planes-quiver.md)
- **Summary:** Biomechanics Slice 3: Kwon FSP, MacKenzie Net Force, TrackMan & Hogan planes + WSCG quiver overlay
- **Next step:** Merge PR for #15664.

### DL-#15663 · Add Viewer Slice 2 Body-Part Visibility/Opacity, Trace Lines, Frozen Club Strobes, and Curled Torque Arrows

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15663
- **Branch:** ag/15663-viewer-slice2-body-strobes
- **PR:** #15979
- **Paths:** see #15979
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`e3cfc4e7`; collated from changes/15663-viewer-slice2-body-strobes.md)
- **Summary:** Add Viewer Slice 2 body-part visibility/opacity, trace lines, frozen club strobes, and curled torque arrows
- **Next step:** Merge after CI green

### DL-#15662 · Add Versioned Overlay and Geometry Schema Referencing Canonical-V2

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15662
- **Branch:** ag/15662-overlay-geometry-schema
- **PR:** #15905
- **Paths:** src/shared/python/playback/overlay_geometry_schema.py,tests/unit/playback/test_overlay_geometry_schema.py
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`4934de4f`; collated from changes/15662-overlay-geometry-schema.md)
- **Summary:** Add versioned overlay and geometry schema referencing canonical-v2
- **Next step:** Merge the PR.

### DL-#15661 · Add Slice 0 Playback Responsibility Map DAG, Deterministic 60 FPS Whole-Swing Quiver Profiling Fixture, and Fail-Closed Frame Budget Profiler.

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15661
- **Branch:** ag/15661-playback-slice0-profiling
- **PR:** #15937
- **Paths:** see #15937
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`79d2dfbf`; collated from changes/15661-playback-slice0-profiling.md)
- **Summary:** Add Slice 0 playback responsibility map DAG, deterministic 60 FPS whole-swing quiver profiling fixture, and fail-closed frame budget profiler.
- **Next step:** Merge after CI; Slice 1+ will wire plane_quiver_builder and renderer adapters against this responsibility map and 16.67 ms baseline.

### DL-#15447 · Add Adversarial Hand Geometry Audit and 6-View +-45 Deg Contact-Sheet Fixtures

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15447
- **Branch:** ag/15447-hand-backends-adversarial-contact-sheet
- **PR:** #16041
- **Paths:** see #16041
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`45da2b30`; collated from changes/15447-hand-backends-adversarial-contact-sheet.md)
- **Summary:** Add adversarial hand geometry audit and 6-view +-45 deg contact-sheet fixtures
- **Next step:** Merge the PR.

### DL-#15445 · Built-In Hand-Backend Modules Are Now Remembered Only After Register() Returns, so One Failing Module No Longer Freezes the Registry at a Partial Prefix; Adds a Retry Test Pair and a Backend-Set Coverage Floor Guard.

- **State:** in_review
- **Owner:** qwen-og-ud-cfcp-fixes
- **Issue:** #15445
- **Branch:** qwen-og-ud-cfcp-fixes/15445-registry-fail-loud
- **PR:** #16047
- **Paths:** see #16047
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`255fa8db`; collated from changes/15445-registry-fail-loud.md)
- **Summary:** Built-in hand-backend modules are now remembered only after register() returns, so one failing module no longer freezes the registry at a partial prefix; adds a retry test pair and a backend-set coverage floor guard.
- **Next step:** Independent review by a non-Codex provider; no self-arm.

### DL-#15297 · Add Golf Address Joint Norm Audit (#15297) in the Model's Own Sign Space: Ranges Read From HUMAN_RANGES_DEG Rather Than Restated, Each Row's Sense Asserted Against Coordinate_Sign_Map, Elbow and Knee Bands Re-Derived From the Governed Address Bounds and the #12684 Owner Ruling, Marker-Evidence Acceptance Path, and Tests Written From Repository Authorities Instead of the Config Under Audit.

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15297
- **Branch:** ag/15297-address-position-joint-audit
- **PR:** #16038
- **Paths:** see #16038
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`ce721fd2`; collated from changes/15297-address-position-joint-audit.md)
- **Summary:** Add golf address joint norm audit (#15297) in the model's own sign space: ranges read from HUMAN_RANGES_DEG rather than restated, each row's sense asserted against coordinate_sign_map, elbow and knee bands re-derived from the governed address bounds and the #12684 owner ruling, marker-evidence acceptance path, and tests written from repository authorities instead of the config under audit.
- **Next step:** Obtain a fresh independent exact-head review of the remediated head, then let the merge queue take it; wiring the audit into the full C3D address fitting pipeline stays open on #15297.

### DL-#15126 · HRG-GB4 Headless Grip Build Preview From GB-2 Stage Receipts

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15126
- **Branch:** cursor/hrg-gb4-grip-preview-882a
- **PR:** #15140
- **Paths:** see #15140
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`6a5a22cf`; collated from changes/15126-hrg-gb4-grip-preview.md)
- **Summary:** HRG-GB4 headless grip build preview from GB-2 stage receipts
- **Next step:** Stack merge after GB-2 lands; extend stages when GB-3 lands.

### DL-#1488 · Align TaskManager TTL and Eviction Guards With the R03 Terminal-Only Contract and Make This Module's Source Reads CWD-Independent

- **State:** in_review
- **Owner:** qwen-og-ud-15983-16009-audit
- **Issue:** #1488
- **Branch:** qwen-og-ud-audit/1488-taskmanager-expiry-terminal-only
- **PR:** #16051
- **Paths:** tests/unit/test_api_architecture.py
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`c5c44ec6`; collated from changes/1488-taskmanager-expiry-guards.md)
- **Summary:** Align TaskManager TTL and eviction guards with the R03 terminal-only contract and make this module's source reads CWD-independent
- **Next step:** Merge; UD#16009's queue candidate goes green once this lands on main.

### DL-#14738 · Grip-Roll Wording Guard Treats the SPEC Change-Log Archive as History

- **State:** in_review
- **Owner:** qwen-og-ud-15983-16009-audit
- **Issue:** #14738
- **Branch:** qwen-og-ud-audit/14738-spec-changelog-archive-history
- **PR:** #16050
- **Paths:** tests/unit/motion_matching/test_grip_roll_guard.py
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`b6d00a51`; collated from changes/14738-changelog-archive-history.md)
- **Summary:** Grip-roll wording guard treats the SPEC change-log archive as history
- **Next step:** Merge; re-add blocked UD#15983 to the queue.

### DL-#14559 · Add Deterministic Trust-Region Impact Target Optimizer Facade and Reduced-Model Acceptance Tests (SHOW-C3).

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #14559
- **Branch:** ag/14559-trust-region-target-optimiser
- **PR:** #15998
- **Paths:** see #15998
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`8890ff6e`; collated from changes/14559-trust-region-target-optimiser.md)
- **Summary:** Add deterministic trust-region impact target optimizer facade and reduced-model acceptance tests (SHOW-C3).
- **Next step:** Merge PR and verify #14559 acceptance criteria on main.

### DL-#13784 · ML-WS-7: Inverse Regressor Kinematics->Knots With Fail-Closed OOD Rejection.

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #13784
- **Branch:** ag/13784-ml-ws7-inverse-regressor-ood
- **PR:** #15933
- **Paths:** see #15933
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`98b70f81`; collated from changes/13784-ml-ws7-inverse-regressor-ood.md)
- **Summary:** ML-WS-7: Inverse regressor kinematics->knots with fail-closed OOD rejection.
- **Next step:** Review and merge; ML-WS-8 ProposalInitializer can consume OodProposalOutcome.

### DL-#13783 · ML-WS-6: Train Forward Residual Surrogate on Native-Corpus Splits With Epoch Loss Curves, Mean-Baseline Eval, and Proposal-Only Receipt.

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #13783
- **Branch:** ag/13783-ml-ws6-forward-surrogate
- **PR:** #15932
- **Paths:** see #15932
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`db507f09`; collated from changes/13783-ml-ws6-forward-surrogate.md)
- **Summary:** ML-WS-6: Train forward residual surrogate on native-corpus splits with epoch loss curves, mean-baseline eval, and proposal-only receipt.
- **Next step:** Wire trained forward surrogate checkpoint receipts into downstream warm-start benchmark arm (#13786).

### DL-#15836 · Deliver Five Historical Golfer Model Bundles and Catalog-Driven Batch Previews

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15836
- **Branch:** feat/15836-legends-delivery
- **PR:** #15841
- **Paths:** scripts/export_player_models.py,assets/player_models/legends,tests/unit/model_appearance/test_player_export_selection.py
- **Started:** 2026-11-27
- **Last verified:** 2026-11-27 (`b1084002`; collated from changes/15836-deliver-five-historical-golfer-model-bun.md)
- **Summary:** Deliver five historical golfer model bundles and catalog-driven batch previews
- **Next step:** Merge the verified delivery through required checks and the merge queue.

### DL-#15835 · Acquire and Document Private Reference Clips for Five Historical Golf Legends

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15835
- **Branch:** docs/15835-legends-reference-videos
- **PR:** #15839
- **Paths:** docs/development/historical_capture/legend-reference-acquisition-2026-11-26.json,docs/development/historical_capture/legend-reference-acquisition-commands-2026-11-26.md,docs/development/historical-capture-procedure.md,AGENT_HANDOFF.md
- **Started:** 2026-11-27
- **Last verified:** 2026-11-27 (`2863ed86`; collated from changes/15835-legends-reference-footage-acquisition.md)
- **Summary:** Acquire and document private reference clips for five historical golf legends
- **Next step:** Review source identity, time, and rights limitations before any motion analysis.

### DL-#15821 · Calibrate Native Player Stature With Bounded Torso Scaling

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15821
- **Branch:** feat/15821-player-stature
- **PR:** #15823
- **Paths:** see #15823
- **Started:** 2026-11-27
- **Last verified:** 2026-11-27 (`1c6d2171`; collated from changes/15821-calibrate-native-player-stature-with-bou.md)
- **Summary:** Calibrate native player stature with bounded torso scaling
- **Next step:** Integrate calibrated construction into player bundles under #15816

### DL-#15819 · Deliver Portable Player Models and Hash-Bound Native Review Views

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15819
- **Branch:** feat/15819-player-delivery
- **PR:** #15831
- **Paths:** see #15831
- **Started:** 2026-11-27
- **Last verified:** 2026-11-27 (`1892e0bd`; collated from changes/15819-deliver-portable-player-models-and-hash.md)
- **Summary:** Deliver portable player models and hash-bound native review views
- **Next step:** Import candidates into Necromatcher and refit historical motion separately

### DL-#15816 · Build Source-Attributed Tiger Woods and Ben Hogan Skins and Current-Model Candidates

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15816
- **Branch:** feat/15816-player-model-bundles
- **PR:** #15828
- **Paths:** see #15828
- **Started:** 2026-11-27
- **Last verified:** 2026-11-27 (`91f99d7b`; collated from changes/15816-build-source-attributed-tiger-woods-and.md)
- **Summary:** Build source-attributed Tiger Woods and Ben Hogan skins and current-model candidates
- **Next step:** Review native player previews and reference media under #15814

### DL-#15815 · Add Bounded Visual Head Morphology Without Changing Golfer Physics

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15815
- **Branch:** feat/necromatcher-player-skins
- **PR:** #15818
- **Paths:** see #15818
- **Started:** 2026-11-27
- **Last verified:** 2026-11-27 (`306f7e57`; collated from changes/15815-add-bounded-visual-head-morphology-witho.md)
- **Summary:** Add bounded visual head morphology without changing golfer physics
- **Next step:** Review player-specific presets and native renders under #15814

### DL-#15767 · Fail Closed on Simulation WebSocket Auth, the LocalUser ADMIN Bypass, and Legacy REST Prefixes

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15767
- **Branch:** cursor/simulation-ws-auth-15767-8cd0
- **PR:** #15807
- **Paths:** see #15807
- **Started:** 2026-11-27
- **Last verified:** 2026-11-27 (`1524457d`; collated from changes/15767-fail-closed-on-simulation-websocket-auth.md)
- **Summary:** Fail closed on simulation WebSocket auth, the LocalUser ADMIN bypass, and legacy REST prefixes
- **Next step:** Merge the ready PR after CI is green on this head.

### DL-#15765 · CI Standard Runs Workflow Pushes, Code-Quality Failures Fail the Job, and OSV Crashes Are No Longer Swallowed

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15765
- **Branch:** cursor/ci-failure-propagation-15765-6aac
- **PR:** #15806, #15867
- **Paths:** see #15806
- **Started:** 2026-11-27
- **Last verified:** 2026-12-04 (`08a56e12`; collated from changes/15765-public-docstring-and-qt-destroyed.md)
- **Summary:** CI Standard runs workflow pushes, code-quality failures fail the job, and OSV crashes are no longer swallowed
- **Next step:** Merge after CI is green on the head. Do not arm.

### DL-#15764 · Keep Advertised Engines Out of Unsupported_Engines When a Qualification Receipt Is Missing

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15764
- **Branch:** cursor/fix-engine-capability-overlap-ab90
- **PR:** #15804
- **Paths:** see #15804
- **Started:** 2026-11-27
- **Last verified:** 2026-11-27 (`11aca7ba`; collated from changes/15764-keep-advertised-engines-out-of-unsupport.md)
- **Summary:** Keep advertised engines out of unsupported_engines when a qualification receipt is missing
- **Next step:** CI green on the head; do not arm this lane.

### DL-#15762 · Install.Sh Runs Only After a Full Parse, and Tagged Releases Publish Its SHA-256 Checksum Instead of an Unpinned Curl-to-Bash From Main

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15762
- **Branch:** cursor/verified-install-sh-15762-d56f
- **PR:** #15803, #15782
- **Paths:** see #15803
- **Started:** 2026-11-27
- **Last verified:** 2026-11-27 (`fb6e2c9a`; collated from changes/15762-verified-rustup-init.md)
- **Summary:** install.sh runs only after a full parse, and tagged releases publish its SHA-256 checksum instead of an unpinned curl-to-bash from main
- **Next step:** Merge the checksum-verified install.sh pull request.

### DL-#15732 · Fail-Closed Manifest.Json Verifier, Resume Key and Atomic Publish for Swing Report Packages (SRP-6 Slice 1)

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15732
- **Branch:** feat/srp6-manifest-verify-15732
- **PR:** #15772, #15971
- **Paths:** see #15772
- **Started:** 2026-11-27
- **Last verified:** 2026-12-04 (`8b87a5dc`; collated from changes/15732-srp6-regenerate-loadback.md)
- **Summary:** Fail-closed manifest.json verifier, resume key and atomic publish for swing report packages (SRP-6 slice 1)
- **Next step:** Merge after CI green

### DL-#15731 · Add the Engine-Agnostic SimulationOutput Contract and the Analytic Hand-Load Null-Space Solvers

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15731
- **Branch:** cursor/hand-load-nullspace-srp0-f288
- **PR:** #15742, #15913
- **Paths:** see #15742
- **Started:** 2026-11-27
- **Last verified:** 2026-12-04 (`5b2e04dd`; collated from changes/15731-simulation-output-contract.md)
- **Summary:** Add the engine-agnostic SimulationOutput contract and the analytic hand-load null-space solvers
- **Next step:** Merge the validated SimulationOutput contract PR.

### DL-#15725 · Add the Face-On 2D Tip-to-Tail Still for Midhands ZTCF Plus ZVCF Equals Total

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15725
- **Branch:** cursor/hand-load-face-on-stills-c3ae
- **PR:** #15760, #15761
- **Paths:** see #15760
- **Started:** 2026-11-27
- **Last verified:** 2026-11-27 (`bb81bfa6`; collated from changes/15725-encode-the-hand-load-comparison-grid-to.md)
- **Summary:** Add the face-on 2D tip-to-tail still for midhands ZTCF plus ZVCF equals Total
- **Next step:** Review the MP4 writer. Freeze-frame sheets stay with the swing report package.

### DL-#15703 · GUI E2E Gate Crash Under Windows Xdist

- **State:** in_review
- **Owner:** codex-ct-1
- **Issue:** #15703
- **Branch:** codex-ct-1/15703-gui-e2e
- **PR:** #15713
- **Paths:** src/shared/python/simulation_backends/capabilities.py; tests/unit/simulation_backends; tests/ui/tools/simulation_backends
- **Started:** 2026-11-27
- **Last verified:** 2026-11-27 (`1cf4108f`; collated from changes/15703-make-mujoco-capability-probes-safe-under.md)
- **Summary:** Make MuJoCo capability probes safe under headless Windows xdist and use CPU-only MuJoCo mode for GUI tests
- **Next step:** Review and merge the ready PR after exact-head checks pass

### DL-#15539 · Wait for Async Results Load Without Spinning the Qt Event Loop (#15539)

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15539
- **Branch:** codex/15539-results-wait
- **PR:** #15541
- **Paths:** see #15541
- **Started:** 2026-11-27
- **Last verified:** 2026-11-27 (`5a02b0c1`; collated from changes/15539-wait-for-async-results-load-without-spin.md)
- **Summary:** Wait for async results load without spinning the Qt event loop (#15539)
- **Next step:** Review the PR; operator handles merge authorization.

### DL-#15538 · Project Playback Ball Overlay Using the View Look-At (#15538)

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15538
- **Branch:** codex/15538-overlay-lookat
- **PR:** #15542, #15977
- **Paths:** see #15542
- **Started:** 2026-11-27
- **Last verified:** 2026-12-04 (`5de071ee`; collated from changes/15538-project-the-playback-ball-overlay-with-t.md)
- **Summary:** Project playback ball overlay using the view look-at (#15538)
- **Next step:** Independent review at the new head, then the merge queue

### DL-#15524 · Preserve the Simulation Time Origin When Exporting Contact-Interval Playback Frames.

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15524
- **Branch:** codex/15524-impact-playback-timebase
- **PR:** #15581, #15598, #15615, #15572, #15548, #15626, #15589
- **Paths:** see #15581
- **Started:** 2026-11-27
- **Last verified:** 2026-11-27 (`cc53d0ba`; collated from changes/15524-separation-gate.md)
- **Summary:** Preserve the simulation time origin when exporting contact-interval playback frames.
- **Next step:** Independent review; PR intentionally unarmed. Wiring the signal to ImpactZonePlayback (#15615) and the window source (#15598) is a follow-up once those land.

### DL-#15497 · Expose Digest-Covered Bunker Flight and Rollout Traces in Workbench API Records

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15497
- **Branch:** feat/15497-api-flight-trace
- **PR:** #15555, #15512, #15559, #15619, #15590, #15604, #15597, #15629, #15623, #15586
- **Paths:** see #15555
- **Started:** 2026-11-27
- **Last verified:** 2026-11-27 (`02d306f2`; collated from changes/15497-web-flight-view.md)
- **Summary:** Expose digest-covered bunker flight and rollout traces in workbench API records
- **Next step:** Review this unarmed web slice; API payload remains in PR 15555

### DL-#15494 · Add Fixture-Driven 3D Tip-to-Tail Stills for Midhands ZTCF Plus ZVCF Equals Total

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15494
- **Branch:** cursor/hand-load-stills-8f17
- **PR:** #15750, #15611, #15751, #15741, #15569, #15562
- **Paths:** see #15750
- **Started:** 2026-11-27
- **Last verified:** 2026-11-27 (`4b720f2b`; collated from changes/15494-strategy-torque-margins.md)
- **Summary:** Add fixture-driven 3D tip-to-tail stills for midhands ZTCF plus ZVCF equals Total
- **Next step:** Merge the PR; wire the manifest into the video exporter.

### DL-#15399 · dE/Dt Diverging Segment Shading, Interface Transfer Glyphs, Swing-Derived Limits

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15399
- **Branch:** cursor/segment-net-power-shading-15399-4895
- **PR:** #15431
- **Paths:** see #15431
- **Started:** 2026-11-27
- **Last verified:** 2026-11-27 (`0c874082`; collated from changes/15399-segment-net-power-shading.md)
- **Summary:** dE/dt diverging segment shading, interface transfer glyphs, swing-derived limits
- **Next step:** CI quality-gate on PR.

### DL-#15390 · Robertson–Winter Interface Power (F·V + M·Ω), Per-Segment Balance Residual, MuJoCo Adapter

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15390
- **Branch:** cursor/rw-interface-power-15390-a314
- **PR:** #15393
- **Paths:** see #15393
- **Started:** 2026-11-27
- **Last verified:** 2026-11-27 (`73ec5d73`; collated from changes/15390-robertson-winter-interface-power.md)
- **Summary:** Robertson–Winter interface power (F·v + M·ω), per-segment balance residual, MuJoCo adapter
- **Next step:** CI on PR for #15390.

### DL-#15389 · Segment Kinetic-Energy Globes, Per-Frame KE Time Series API, and Translational/Rotational Split

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15389
- **Branch:** cursor/segment-ke-globe-view-f14a
- **PR:** #15391
- **Paths:** see #15391
- **Started:** 2026-11-27
- **Last verified:** 2026-11-27 (`889deecd`; collated from changes/15389-segment-ke-globe-overlay.md)
- **Summary:** Segment kinetic-energy globes, per-frame KE time series API, and translational/rotational split
- **Next step:** CI on PR #15391.

### DL-#15383 · Measure Native Skinned Body in Showpiece Lighting Checks

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15383
- **Branch:** codex-oglaptop-2/15383-showpiece-lighting
- **PR:** #15392
- **Paths:** see #15392
- **Started:** 2026-11-27
- **Last verified:** 2026-11-27 (`636f6e1a`; collated from changes/15383-measure-native-skinned-body-in-showpiece.md)
- **Summary:** Measure native skinned body in showpiece lighting checks
- **Next step:** Review the metric/test change, then qualify showpiece lighting (ragged shadow and clipping) against the acceptance bounds and remove the strict xfail.

### DL-#15244 · Derive Matched Swing Qualification Ladder From AcceptanceGates + Ledger Receipts

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15244
- **Branch:** cursor/matched-swing-ladder-15244-2d97
- **PR:** #15570
- **Paths:** see #15570
- **Started:** 2026-11-27
- **Last verified:** 2026-11-27 (`4c9f89a3`; collated from changes/15244-matched-swing-qualification-ladder.md)
- **Summary:** Derive matched swing qualification ladder from AcceptanceGates + ledger receipts
- **Next step:** Merge after CI green; regenerate README with generate_matched_swing_status --write when ledger changes.

### DL-#15238 · Split Positive and Negative Work and Impulse at the Zero Crossing Instead of Clipping the Trapezoid

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15238
- **Branch:** claude-desk/t4-work-zero-crossing
- **PR:** #15239
- **Paths:** see #15239
- **Started:** 2026-11-27
- **Last verified:** 2026-11-27 (`b0e4880c`; collated from changes/15238-power-work-zero-crossing-split.md)
- **Summary:** Split positive and negative work and impulse at the zero crossing instead of clipping the trapezoid
- **Next step:** Review the PR; operator handles merge authorization.

### DL-#15233 · Unify Spatial_Algebra Jcalc on Featherstone Passive X_J for Revolute and Prismatic Joints

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15233
- **Branch:** cursor/jcalc-featherstone-15233-2d97
- **PR:** #15560
- **Paths:** see #15560
- **Started:** 2026-11-27
- **Last verified:** 2026-11-27 (`1493bc1a`; collated from changes/15233-jcalc-featherstone-passive-convention.md)
- **Summary:** Unify spatial_algebra jcalc on Featherstone passive X_J for revolute and prismatic joints
- **Next step:** Merge after CI green; dynamics callers inherit the convention via shared jcalc.

### DL-#15232 · Motion Pipeline Resample Keeps the 1/Target_Fps Step and Rejects Invalid Target_Fps

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15232
- **Branch:** claude-desk/t4-resample-grid
- **PR:** #15234
- **Paths:** see #15234
- **Started:** 2026-11-27
- **Last verified:** 2026-11-27 (`f9877dfd`; collated from changes/15232-resample-grid-keeps-target-fps-step.md)
- **Summary:** Motion Pipeline Resample Keeps the 1/target_fps Step and Rejects Invalid target_fps
- **Next step:** Review the PR; operator handles merge authorization.

### DL-#15231 · Fix Replay Impact_to_Send_Latency_ms (Replay Quantization Plus Detect-to-Send Overhead)

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15231
- **Branch:** cursor/impact-send-latency-15231-2d97
- **PR:** #15567
- **Paths:** see #15567
- **Started:** 2026-11-27
- **Last verified:** 2026-11-27 (`e93d70af`; collated from changes/15231-impact-to-send-latency-metric.md)
- **Summary:** Fix replay impact_to_send_latency_ms (replay quantization plus detect-to-send overhead)
- **Next step:** Merge after CI green; benchmark now measures presentation-to-send budget.

### DL-#15221 · Handle Overflow Through Safe Numeric Conversion Fallback and Strict Contracts

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15221
- **Branch:** codex/burn1116-15221-numeric-overflow
- **PR:** #15222
- **Paths:** src/shared/python/core/type_utils.py,tests/unit/core/test_type_conversion_overflow.py
- **Started:** 2026-11-27
- **Last verified:** 2026-11-27 (`e0535f8b`; collated from changes/15221-safe-conversion-overflow.md)
- **Summary:** Handle overflow through safe numeric conversion fallback and strict contracts
- **Next step:** CI and automated review

### DL-#15218 · Preserve Fresh Caller Defaults After JSON and YAML Load Failures

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15218
- **Branch:** codex/burn1116-15218-config-default
- **PR:** #15220
- **Paths:** src/shared/python/config/config_utils.py,tests/unit/config/test_config_load_failure_defaults.py
- **Started:** 2026-11-27
- **Last verified:** 2026-11-27 (`517d71b7`; collated from changes/15218-config-load-defaults.md)
- **Summary:** Preserve fresh caller defaults after JSON and YAML load failures
- **Next step:** CI and automated review

### DL-#15216 · Floor Grid Indices so Points Just Below the Raster Origin Are Off-Grid

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15216
- **Branch:** claude-desk/t4-puttsg
- **PR:** #15217
- **Paths:** see #15217
- **Started:** 2026-11-27
- **Last verified:** 2026-11-27 (`0c3ea407`; collated from changes/15216-floor-grid-indices-so-points-just-below.md)
- **Summary:** Floor grid indices so points just below the raster origin are off-grid
- **Next step:** Review the PR.

### DL-#15196 · Validate JSON and YAML Serialization Before Changing Destination Files

- **State:** in_review
- **Owner:** codex
- **Issue:** #15196
- **Branch:** fix/json-serialization-preserve
- **PR:** #15198
- **Paths:** see #15198
- **Started:** 2026-11-27
- **Last verified:** 2026-11-27 (`ff1575d1`; collated from changes/15196-validate-json-and-yaml-serialization-bef.md)
- **Summary:** Validate JSON and YAML serialization before changing destination files
- **Next step:** Review serialization-failure preservation and merge through the supervised pipeline

### DL-#15193 · Resolve Dotted Import Names and Version Checks on the Requested Module

- **State:** in_review
- **Owner:** codex
- **Issue:** #15193
- **Branch:** fix/dotted-module-imports
- **PR:** #15195
- **Paths:** see #15195
- **Started:** 2026-11-27
- **Last verified:** 2026-11-27 (`f424f4e3`; collated from changes/15193-resolve-dotted-import-names-and-version.md)
- **Summary:** Resolve dotted import names and version checks on the requested module
- **Next step:** Review dotted-module regression fix through the supervised pipeline

### DL-#15191 · Reject Invalid Seed Types Before Mutating Global RNG State

- **State:** in_review
- **Owner:** codex
- **Issue:** #15191
- **Branch:** fix/seed-validation-atomic
- **PR:** #15194
- **Paths:** see #15194
- **Started:** 2026-11-27
- **Last verified:** 2026-11-27 (`75c19da6`; collated from changes/15191-reject-invalid-seed-types-before-mutatin.md)
- **Summary:** Reject invalid seed types before mutating global RNG state
- **Next step:** Review seed precondition and regression evidence through the supervised pipeline

### DL-#15189 · Report Filesystem Errors Through Async and Background Save Callbacks

- **State:** in_review
- **Owner:** codex
- **Issue:** #15189
- **Branch:** fix/async-save-io-errors
- **PR:** #15190
- **Paths:** src/shared/python/data_io/\_async_io.py; tests/output/wave5_output/test_async_io.py
- **Started:** 2026-11-27
- **Last verified:** 2026-11-27 (`45e57a32`; collated from changes/15189-report-filesystem-errors-through-async-a.md)
- **Summary:** Report filesystem errors through async and background save callbacks
- **Next step:** Review regression fix through the supervised pipeline

### DL-#15187 · Refresh the Full-Source Mypy Diagnostic Baseline and Mark Its Regression Test

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15187
- **Branch:** cursor/fix-full-src-mypy-baseline-4b58
- **PR:** #15188
- **Paths:** see #15188
- **Started:** 2026-11-27
- **Last verified:** 2026-11-27 (`ca9d8887`; collated from changes/15187-refresh-the-full-source-mypy-diagnostic.md)
- **Summary:** Refresh the Full-Source Mypy Diagnostic Baseline and Mark Its Regression Test
- **Next step:** Review PR #15188; operator handles merge authorization.

### DL-#15148 · Skinned Human Hand Visual Backend: MakeHuman CC0 Rig and Weights, Hierarchical LBS, Shared Curl-to-Contact Posing, EGL Evidence Renders.

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15148
- **Branch:** cursor/skinned-human-hand-backend-751f
- **PR:** #15288
- **Paths:** see #15288
- **Started:** 2026-11-27
- **Last verified:** 2026-11-27 (`f637f68b`; collated from changes/15148-skinned-human-hand-visual-backend-makehu.md)
- **Summary:** Skinned human hand visual backend: MakeHuman CC0 rig and weights, hierarchical LBS, shared curl-to-contact posing, EGL evidence renders.
- **Next step:** Cup the palm and solve the trail hand against the lead hand; see PR #15149 score table.

### DL-#15144 · Calibrate MyoHand Anatomical Contact Solver, Bilateral Mirroring, Skeleton JSON Export, and 74% Z-Buffer Framing

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15144
- **Branch:** cursor/myohand-visual-backend-dcca
- **PR:** #15147
- **Paths:** see #15147
- **Started:** 2026-11-27
- **Last verified:** 2026-11-27 (`4c18f5cc`; collated from changes/15144-myohand-skeleton-visual-calibration.md)
- **Summary:** Calibrate MyoHand anatomical contact solver, bilateral mirroring, skeleton JSON export, and 74% Z-buffer framing
- **Next step:** Integrate shared posing.py (#15164) and render.py (#15154) when landed while keeping research_only=True until #13763 owner sign-off

### DL-#15138 · HRG-GB1b: Per-Hand Shaft Roll on Grip Attachment via Apply_Shaft_Roll and Cross-Engine Parity.

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15138
- **Branch:** cursor/hrg-gb1b-shaft-roll-2882
- **PR:** #15139
- **Paths:** see #15139
- **Started:** 2026-11-27
- **Last verified:** 2026-11-27 (`4f30c6dc`; collated from changes/15138-hrg-gb1b-per-hand-shaft-roll-on-grip-att.md)
- **Summary:** HRG-GB1b: per-hand shaft roll on grip attachment via apply_shaft_roll and cross-engine parity.
- **Next step:** Merge after GB-1 #15133; GB-2 wires roll into the procedural builder.

### DL-#15128 · HRG-GB5b: Offline Grip-Loss Evaluator With Configurable Hysteresis and Committed-Series Prediction Reports.

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15128
- **Branch:** cursor/hrg-gb5b-grip-loss-evaluator-4e08
- **PR:** #15136
- **Paths:** see #15136
- **Started:** 2026-11-27
- **Last verified:** 2026-11-27 (`6db6bf8b`; collated from changes/15128-hrg-gb5b-grip-loss-evaluator.md)
- **Summary:** HRG-GB5b: offline grip-loss evaluator with configurable hysteresis and committed-series prediction reports.
- **Next step:** Stack merges after GB-1; GB-6 MuJoCo clamp consumes the same threshold config pattern.

### DL-#15125 · HRG-GB3 Palm Wrap, Thumb Press, Trail Overlap/Interlock/Ten-Finger Linking, Golden Checksums

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15125
- **Branch:** cursor/hrg-gb3-grip-builder-fd55
- **PR:** #15137
- **Paths:** see #15137
- **Started:** 2026-11-27
- **Last verified:** 2026-11-27 (`5d7af863`; collated from changes/15125-hrg-gb3-palm-thumb-trail-goldens.md)
- **Summary:** HRG-GB3 palm wrap, thumb press, trail overlap/interlock/ten-finger linking, golden checksums
- **Next step:** Review stacked on GB-2 (#15134); merge queue after parent chain.

### DL-#15124 · HRG-GB2 Engine-Free Flat-Hand Curl Builder and Build Receipt Stacked on GB-1 GripSpec

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15124
- **Branch:** cursor/hrg-gb2-grip-builder-0932
- **PR:** #15137
- **Paths:** see #15137
- **Started:** 2026-11-27
- **Last verified:** 2026-11-27 (`5d7af863`; collated from changes/15124-hrg-gb2-engine-free-flat-hand-curl-build.md)
- **Summary:** HRG-GB2 engine-free flat-hand curl builder and build receipt stacked on GB-1 GripSpec
- **Next step:** Merge GB-1 (#15133) then GB-2 (#15134).

### DL-#15123 · HRG-GB1: Versioned Engine-Free GripSpec, GripPose Projection, Force/Contact Providers, ADR-0057 Proposed Addendum.

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15123
- **Branch:** cursor/hrg-gb1-grip-spec-96ca
- **PR:** #15133
- **Paths:** see #15133
- **Started:** 2026-11-27
- **Last verified:** 2026-11-27 (`e652d497`; collated from changes/15123-hrg-gb1-grip-spec.md)
- **Summary:** HRG-GB1: versioned engine-free GripSpec, GripPose projection, force/contact providers, ADR-0057 Proposed addendum.
- **Next step:** Review and merge; GB-2 may consume GripSpec for the procedural builder.

### DL-#15086 · Restore Per-Workflow Docker CI Concurrency Groups and Per-Run Image Tags in Docker-Smoke (Fix-Forward).

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15086
- **Branch:** cursor/docker-ci-concurrency-fix-f3f5
- **PR:** #15167
- **Paths:** see #15167
- **Started:** 2026-11-27
- **Last verified:** 2026-11-27 (`a0409003`; collated from changes/15086-docker-ci-concurrency-fix-forward.md)
- **Summary:** Restore per-workflow Docker CI concurrency groups and per-run image tags in docker-smoke (fix-forward).
- **Next step:** Merge after CI green, including Docker Size and Health Check.

### DL-#15022 · Close #15022 — Conformance Template Registry Test After #15073 Landed FastMCP

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15022
- **Branch:** cursor/close-agent-api-15022-4eef
- **PR:** #15163
- **Paths:** see #15163
- **Started:** 2026-11-27
- **Last verified:** 2026-11-27 (`26334a68`; collated from changes/15022-agent-api-issue-closure.md)
- **Summary:** Close #15022 — conformance template registry test after #15073 landed FastMCP
- **Next step:** Merge for issue-closure evidence; implementation already on main via #15073 (808174d49).

### DL-#15833 · Add Source-Attributed Legend Appearance Candidates

- **State:** in_review
- **Owner:** Codex
- **Issue:** #15833
- **Branch:** pr/15833-legends-profiles
- **PR:** #15840
- **Paths:** player appearance catalog, profile accessor and contract tests; morphology reference
- **Started:** 2026-11-26
- **Last verified:** 2026-11-27 (`d4c21a84`; collated from changes/15833-source-attributed-legend-profile-candidates.md)
- **Summary:** Add five source-attributed, stylized golfer profiles; preserve measurement conflicts and visual limits.
- **Next step:** Merge the PR; final delivery #15836 adds Snead's straw_hat after #15838 lands.

### DL-#15115 · Local API App Applies the Shared Allowed-Host Policy

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15115
- **Branch:** claude-og/local-server-host-check
- **PR:** #15116
- **Paths:** see #15116
- **Started:** 2026-11-15
- **Last verified:** 2026-11-15 (`795caaad`; collated from changes/15115-local-api-app-applies-the-shared-allowed.md)
- **Summary:** Local API app applies the shared allowed-host policy
- **Next step:** Merge the PR.

### DL-#15112 · Fail Closed on Per-Crate Maturin Build Errors in Dockerfile and Enforce in check_dockerfile_contracts.py.

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15112
- **Branch:** gemini-og/15112-dockerfile-maturin-fail-closed
- **PR:** #15114
- **Paths:** see #15114
- **Started:** 2026-11-15
- **Last verified:** 2026-11-15 (`7699de0c`; collated from changes/15112-dockerfile-maturin-fail-closed.md)
- **Summary:** Fail closed on per-crate maturin build errors in Dockerfile and enforce in check_dockerfile_contracts.py.
- **Next step:** Merge PR for #15112.

### DL-#15107 · Fix Broken Repo Paths in Curated Testing, Architecture, and Manual Docs and Enforce in check_spec_paths.py.

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #15107
- **Branch:** gemini-og/15107-docs-broken-repo-paths
- **PR:** #15113
- **Paths:** see #15113
- **Started:** 2026-11-15
- **Last verified:** 2026-11-15 (`6b454ac0`; collated from changes/15107-docs-broken-repo-paths.md)
- **Summary:** Fix broken repo paths in curated testing, architecture, and manual docs and enforce in check_spec_paths.py.
- **Next step:** Merge PR #15113.

### DL-#13888 · Add HILL_MTU Drive Mode to 3DOF FTLE Study With Matched Nominal Excitation and Four-Mode Receipt.

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #13888
- **Branch:** cursor/hill-mtu-drive-mode-3dof-ftle-f296
- **PR:** #15076
- **Paths:** see #15076
- **Started:** 2026-11-15
- **Last verified:** 2026-11-15 (`1b4ce670`; collated from changes/13888-hill-mtu-drive-mode-3dof-ftle-study.md)
- **Summary:** Add HILL_MTU drive mode to 3DOF FTLE study with matched nominal excitation and four-mode receipt.
- **Next step:** Merge after CI; full t_end=0.2 Hill receipt rows remain NOT_QUALIFIED until MTU equilibrium converges on full swing.

### DL-#13782 · ML-WS-5 MuJoCo Corpus Run Receipt, Manifest-Verified Loader, and CI Evidence

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #13782
- **Branch:** cursor/ml-ws5-corpus-receipt-loader-791f
- **PR:** #15075
- **Paths:** see #15075
- **Started:** 2026-11-15
- **Last verified:** 2026-11-15 (`0adc2797`; collated from changes/13782-ml-ws-5-mujoco-corpus-run-receipt-manife.md)
- **Summary:** ML-WS-5 MuJoCo corpus run receipt, manifest-verified loader, and CI evidence
- **Next step:** Barb review / CI

### DL-#13761 · Bump Dnspython to 2.9.2 and Tornado to 6.6.1; Remove Stale Tornado Pip-Audit Waivers.

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #13761
- **Branch:** cursor/pip-audit-dnspython-tornado-54d2
- **PR:** #15086
- **Paths:** see #15086
- **Started:** 2026-11-15
- **Last verified:** 2026-11-15 (`b6abbfbf`; collated from changes/13761-bump-dnspython-to-2-9-2-and-tornado-to-6.md)
- **Summary:** Bump dnspython to 2.9.2 and tornado to 6.6.1; remove stale tornado pip-audit waivers.
- **Next step:** Merge after CI green.

### DL-#13427 · Regression-Test Address Reserve Share; Wire Study Allow_Implausible and OS-9 Asset Gate

- **State:** in_review
- **Owner:** unassigned
- **Issue:** #13427
- **Branch:** cursor/spn-d9-address-reserve-share-ab3e
- **PR:** #15077
- **Paths:** see #15077
- **Started:** 2026-11-15
- **Last verified:** 2026-11-15 (`d56bdccf`; collated from changes/13427-regression-test-address-reserve-share-wi.md)
- **Summary:** Regression-test address reserve share; wire study allow_implausible and OS-9 asset gate
- **Next step:** Owner decides address trunk bound; merge qualified OS-9 native receipt when measured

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
- **PR:** #16182, #16222
- **Paths:** see #16182
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`8006d8ea`; collated from changes/16143-pendulum-simulator-validators-reject-nan.md)
- **Summary:** UD-only _contracts_validators twin rejects non-finite require_positive/require_unit_vector input and honors WARN (log and continue)
- **Next step:** Shipped in PR #16182.

### DL-#16138 · Clear Seven More 2026-12-31 Architecture-Budget Waivers: Torque Overlay Options, Export Context, Screenshot Validator Extracts

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16138
- **Branch:** merged via #16166
- **PR:** #16166, #16179, #16181, #16178, #16180, #16177, #16175, #16171, #16174, #16172, #16168, #16169
- **Paths:** see #16166
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`56bbb00f`; collated from changes/16138-clear-two-2026-12-31-architecture-waiver.md)
- **Summary:** Clear seven more 2026-12-31 architecture-budget waivers: torque overlay options, export context, screenshot validator extracts
- **Next step:** Shipped in PR #16166.

### DL-#16133 · Fix the E2e Grip-Projection Worker Test's Stale Mujoco Module Patch and Add a Deterministic Sys.Modules Swap Regression Check.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16133
- **Branch:** merged via #16134
- **PR:** #16134
- **Paths:** see #16134
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`8cafc7fb`; collated from changes/16133-grip-projection-e2e-order-dependence.md)
- **Summary:** Fix the e2e grip-projection worker test's stale mujoco module patch and add a deterministic sys.modules swap regression check.
- **Next step:** Shipped in PR #16134.

### DL-#16082 · Wire the Closed-Loop Dual-Grip Projection Into the Native_Viewer_Export MuJoCo Worker Behind --Closed-Loop-Grip (#16082).

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16082
- **Branch:** merged via #16114
- **PR:** #16114, #16111, #16090, #16127, #16095, #16099, #16094, #16085, #16084, #16092, #16110, #16091
- **Paths:** see #16114
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`97fc3c1d`; collated from changes/16082-tiger-woods-2000-export-exact-hash-pinne.md)
- **Summary:** Wire the closed-loop dual-grip projection into the native_viewer_export MuJoCo worker behind --closed-loop-grip (#16082).
- **Next step:** Shipped in PR #16114.

### DL-#16066 · Add Stage B3 PR 1 Fresh-Process Production Export Harness, Driver_V2_Bundle SHA-256 Pinning, and Anti-Mock QC Ratchet.

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16066
- **Branch:** merged via #16103
- **PR:** #16103, #16104, #16105
- **Paths:** see #16103
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`a1531735`; collated from changes/16066-pr5-visual-contact-sheet.md)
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
- **PR:** #16100, #16067
- **Paths:** see #16100
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`8750b2c5`; collated from changes/16055-native-exports-now-resolve-the-strike-pl.md)
- **Summary:** Pin the driver_v2_bundle lead-foot unloading and the post-impact lead-side CoP shift as #16055 defect-2 evidence, with a net-CoP load-weighted centroid invariant on the real bundle
- **Next step:** Shipped in PR #16100.

### DL-#16054 · Eliminate Real GRF/Force/Torque Arrow Flicker on Exported Driver_V2_Bundle Renders by Fixing Hysteresis Absent-State Tracking, Raw Floor Clamping, Short-Burst Deglitching, and Extra_Arrows Interpolation

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #16054
- **Branch:** merged via #16061
- **PR:** #16061
- **Paths:** see #16061
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`832bd310`; collated from changes/16054-real-arrow-flicker-fix.md)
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
- **PR:** #16002, #16199
- **Paths:** see #16002
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`edd1ac24`; collated from changes/15448-scene-builders-now-load-mujoco-lighting.md)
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
- **PR:** #16043
- **Paths:** see #16043
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`077b607f`; collated from changes/15185-tapered-grip-obstacle.md)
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
- **PR:** #16045
- **Paths:** see #16045
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`9dc010a4`; collated from changes/15180-soft-pad-bulge.md)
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
- **PR:** #16009
- **Paths:** see #16009
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`69af12f1`; collated from changes/15014-cwd-independent-source-guards.md)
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

### DL-#14747 · Orient the Drawn Grip Hands From the Wrist Follower Frames: The Drawn Dorsum Shell Now Lies on the Wrist Dorsal Axis (Was 35 Deg Lead / 75 Deg Trail Off)

- **State:** shipped
- **Owner:** unassigned
- **Issue:** #14747
- **Branch:** merged via #14750
- **PR:** #14750
- **Paths:** see #14750
- **Started:** 2026-12-04
- **Last verified:** 2026-12-04 (`33dd06bf`; collated from changes/14747-orient-the-drawn-grip-hands-from-the-wri.md)
- **Summary:** Orient the drawn grip hands from the wrist follower frames: the drawn dorsum shell now lies on the wrist dorsal axis (was 35 deg lead / 75 deg trail off)
- **Next step:** Shipped in PR #14750.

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
- **PR:** #15771, #15755, #15775, #15773, #15774, #16088
- **Paths:** see #15771
- **Started:** 2026-11-27
- **Last verified:** 2026-12-04 (`ea311d98`; collated from changes/15724-swing-report-package-manifest-records-pe.md)
- **Summary:** Swing report package command line: python3 -m src.tools.swing_report_package lists the catalog, dry-runs or runs a default, named or custom package with key phases from the bundle (SRP-5 slice 2)
- **Next step:** Shipped in PR #15771.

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
- **PR:** #15683, #16207, #16003
- **Paths:** see #15683
- **Started:** 2026-11-27
- **Last verified:** 2026-12-04 (`04b46404`; collated from changes/15682-left-handed-skinned-wrists-refit.md)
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
- **PR:** #15543, #15631, #15577, #15574, #15568, #15647, #15633, #15634, #15622, #15641, #15630, #15593, #15628, #15640, #15614, #15649, #15618, #15621, #15637, #15561, #15636, #15612, #15563, #15643, #15645, #15601, #15599, #15579, #15605, #15627, #15638, #15588, #15639, #15591, #15607, #15644, #15608, #15582, #16036
- **Paths:** see #15543
- **Started:** 2026-11-27
- **Last verified:** 2026-12-04 (`5f63efb6`; collated from changes/15522-tour-matching-transport-pause-race.md)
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
- **PR:** #15162, #15174, #16194
- **Paths:** see #15162
- **Started:** 2026-11-27
- **Last verified:** 2026-12-04 (`abb59075`; collated from changes/15029-bundle-crocoddyl-node-integration-and-tr.md)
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
