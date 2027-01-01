# UD-Q: Scientific Governance: Design Manual, SPEC, Ledgers and Validation Evidence Versus Code

Findings in this domain: 12 (1 High, 9 Medium, 2 Low).

## Auditor Summary

_Written before independent verification. Where a count or severity here differs from the findings table, the table governs._

This slice checked whether the documents that say what UpstreamDrift computes, and the ledgers and gates that say
what has been validated, agree with the code and with executed evidence at `HEAD 06eb3654b6e3` (shallow clone,
50 commits).

The numerical core that the documents describe is in good shape. Design-manual chapters 10, 11 and 12 match their
implementations term by term, the shared ZTCF/ZVCF evaluator implements SPEC §4 exactly, the two-engine
perturbation receipt reproduces to round-off, and the published-shot ball-flight fixture is sourced and uses strict
expected-failure rows instead of widened bands.

The governance layer around that core is where the defects are:

- **The ZVCF definition is still split three ways.** SPEC §4, the AffineDrift notation authority and the shared
  evaluator say ZVCF is the control component `M⁻¹τ`. The UpstreamDrift terminology contract, the proximal-to-distal
  paper chapters and a `scientific` test still say ZVCF is the gravity-only acceleration with control zeroed, and the
  test forbids the SPEC wording. The Drake, Pinocchio and MuJoCo GUIs compute a third thing (a gravity holding
  torque in N·m). Drake and Pinocchio serve it on an acceleration channel that the help pages document as `M⁻¹τ`
  in rad/s².
- **The design-manual gate checks shape, not content.** It passes when every registered chapter, implementation
  path and symbol is replaced with a nonexistent value, and it accepts `approved` for provisional calculations. Two
  of the six registered calculations already point at the wrong implementation.
- **Ledger and workflow claims run ahead of evidence.** The cross-engine step of the "Nightly Cross-Engine
  Validation" workflow compares no engines. One merged ledger entry is still described as open and listed as a blocker, another cites acceptance
  evidence the code contradicts, and three ledgers record a Tools pin that is no longer the pinned revision.

Twelve findings: 3 High, 7 Medium, 2 Low. Eight were reproduced by running code; four were confirmed by reading.

## Coverage Ledger

**Read in full**

- `BRIEF.md`; `CLAUDE.md`; `AGENTS.md`
- `SPEC.md` lines 1–140 (identity, goals, §4 ZTCF/ZVCF contract), 2223–2262 (tier policy, core features),
  2405–2475 (§7 testing specification), 2735–2747 (known limitations)
- `manuals/upstreamdrift/index.qmd`, `chapters/00-governance.qmd`, `chapters/10-ground-reaction.qmd`,
  `chapters/11-grip-wrench.qmd`, `chapters/12-impact-parameters.qmd`; `chapters/67-flexible-golf-shaft.qmd`
  lines 176–256; `chapters/58-native-contact-source-closure.qmd` lines 1–12 and 56–68
- `manuals/upstreamdrift/calculation-registry.json` (all 520 lines)
- `scripts/config/design_manual_governance.json`; `scripts/check_design_manual_governance.py` (all 446 lines)
- `src/config/industrial_readiness.json`, `impact_zone_readiness.json`, `bunkershot3d_qualification.json`;
  `src/config/industrial_readiness_loader.py` (all 469 lines)
- `tests/config/bunkershot3d_qualification/test_bunkershot3d_qualification_ledger.py`;
  `tests/scripts/test_design_manual_governance_contract.py` lines 28–132;
  `tests/docs/test_zvcf_and_manual_consistency_15016.py`; `tests/docs/test_ztcf_zvcf_documentation_contract.py`;
  `tests/research/test_control_affine_terminology_contract.py`
- `src/shared/python/simulation_backends/ztcf_zvcf.py` (all 764 lines)
- `src/shared/python/biomechanics/ground_reaction.py` lines 1–330; `biomechanics/grip_extraction.py` lines 1–380
- `src/shared/python/impact_parameters/extract.py`; `impact_parameters/conditions.py` lines 1–75
- `src/shared/python/validation_pkg/validation_data.py`, `kaggle_validation.py`
- `src/shared/python/physics/physics_validation.py` lines 93–372
- `src/shared/python/pendulum_simulator/unified_perturbation_study.py`, `step_convergence.py`,
  `cross_engine_perturbation.py` lines 380–629
- `docs/validation/` (all five files); `docs/research/proximal_distal_energy_transfer/CONTROL_AFFINE_TERMINOLOGY_CONTRACT.md`
- `docs/development/planning/README.md` and `catalog.json` (deferred-validation catalog)
- `docs/development/adversarial-review/2026-10-16/README.md` and finding files F-UD-012, 013, 014, 024, 034;
  `docs/development/adversarial_review_remediation_9410.md`
- `tests/unit/physics/reference_shots_15443.json`, `test_reference_shots_15443.py`, `reference_bands.py`,
  `test_trackman_benchmarks.py` lines 1–200
- `.github/workflows/nightly-cross-engine.yml` lines 1–30, 150–262, 364–377;
  `src/shared/python/engine_core/engine_lane_guard.py` lines 160–324; `scripts/ci/check_engine_test_floor.py`
- `README.md` claim sections (lines 40–125, 340–400, 480–494); `CITATION.cff`

**Swept (grep or script, not line by line)**

- Every use of `zvcf` / `ZVCF` in `src/api`, `src/sim_run`, `ui/src`, `src/shared/python/dashboard` and the
  MuJoCo, Drake and Pinocchio engine packages; user-manual chapters 5, 6, 8, 9, 10, 11; `docs/help/drake_golf.md`
  and `pinocchio_golf.md`; paper chapters `_ch01_introduction.qmd` and `_ch04_counterfactuals.qmd`
- `evidence/matched/**` receipts and re-evaluations (verdict and capture-hash fields of all 14 directories)
- `src/config/feature_parity.json`: 92 entries (52 parity, 23 exempt, 17 gap); all 162 referenced paths exist
- Registry `manual_chapter`, `implementation_paths` and AffineDrift theory targets: all exist on disk
- Chapter 67 acceptance tables: percentages recomputed by hand from the tabulated values
- Marker usage counts (`scientific` 145 files, `parity` 10, `benchmark` 24); `unit_gate_quarantine.json` against
  ledger-cited tests (none quarantined)

**Not examined**

- Design-manual chapters 13–66, 68 and 69 term by term (63 of the 70 QMD files; chapters 28, 58 and 62 were
  opened only for their registry statements)
- `SPEC.md` lines 140–2118 ("Recent Spec Updates") and the §12 change log
- `docs/adr/**`, `docs/operations/*readiness*` generated indexes, the rest of `docs/research/**`,
  `docs/assessments/adversarial_review_2026-04-22.md`
- `validation_pkg` modules `data_fitting`, `_data_fitting_*`, `comparative_*`, `statistical_analysis`,
  `validation`, `validation_helpers`, `validation_utils`
- `src/bunkershot3d/vandv`, `tests/config/impact_acceptance`, `tests/config/golfer_model_ratchet`
- MATLAB / Simscape ZVCF scripts beyond one header
- Whether ledger merge SHAs exist: the clone is shallow and `git cat-file` cannot resolve them
- GitHub issue and PR state (no network reads were made)
- The release-claim review cited at `SPEC.md:488-491` ("All 36 release claims now link to … evidence")
- `evidence/anthropometry`, `evidence/appearance`

**Executed checks**

All scripts are in `<audit-workdir>/UD-Q/`. `vendor/ud-tools` is
not initialised in this checkout, so imports used the sibling `<checkouts>/Tools/src` (revision `fe44f27a`, not the
pinned `24d5a5bb`). `pydantic`, `pydantic-settings`, `simpleeval` and `defusedxml` were installed into
`extra_site/` inside the work directory only.

| Check                                                                    | Result                                                                                                   |
| ------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------- | --- | ---------------------- |
| `python -m scripts.check_design_manual_governance`                       | exit 0: "70 QMD sources, 6 registered calculations, release=inventory-partial"                           |
| `repro_governance_gate.py` (in-memory registry mutations)                | gate passes all four mutated registries (UD-Q-03)                                                        |
| `run_unified_study.py`                                                   | receipt means reproduced; max joint-angle difference in-house vs MuJoCo 2.2e-15 rad over 1.5 s           |
| `repro_zvcf_paper_vs_code.py`                                            | paper equation and `zvcf_acceleration` give different vectors (UD-Q-01)                                  |
| `repro_zvcf_torque.py`                                                   | Pinocchio analyzer "ZVCF" equals `g(q)` (UD-Q-02)                                                        |
| `repro_mujoco_zvcf_torque.py`                                            | MuJoCo analyzer "ZVCF" is a torque, and differs from `g(q)` by up to 0.94 N·m while moving (UD-Q-02)     |
| three nightly test files under pytest, then `check_engine_test_floor.py` | 26 passed in 0.55 s without Drake or OpenSim; floor passes for `drake`, `opensim`, `pinocchio` (UD-Q-04) |
| `repro_ledger_contradiction.py`                                          | loader accepts merged issue in blocker list, and a zero SHA with `README.md` as the test (UD-Q-05)       |
| `repro_energy_fallback.py`                                               | bare engine returns `0.5·                                                                                | v   | ²` as joules (UD-Q-06) |
| `git ls-tree HEAD vendor/`                                               | gitlink `24d5a5bb…`, ledgers record `62e8cdbf…` (UD-Q-07)                                                |
| `repro_lh_high.py`                                                       | `high_mm` = −4.0 for a strike 4 mm above centre, left-handed (UD-Q-08)                                   |
| `repro_energy_validator.py`                                              | "Energy conserved" with the torque dropped (UD-Q-09)                                                     |
| `shared_scripts/deferred_validation.py --repo-root .`                    | "Deferred-validation catalog OK."                                                                        |

## Verified Correct

- **SPEC §4 is implemented by the shared evaluator.** `ztcf_zvcf.py:392-428` returns `solve(M, tau)` for
  `zvcf_acceleration(provider, q, tau)`, and `ztcf + zvcf` equals the full acceleration on a double pendulum
  (`repro_zvcf_paper_vs_code.py`: `True`). The deprecated one-argument call warns and returns the gravity-only value.
- **Dashboard and headless paths use the SPEC meaning.** `dashboard/_recorder_recording.py:80-84` and
  `_recorder_analysis.py:50` call `compute_control_acceleration_at_state(q, tau)`; `sim_run/counterfactual_run.py:19-21`
  and `ui/src/ux/fieldMetadata.ts:214-215` describe ZVCF as the control component.
- **User-manual chapters 5, 6, 8, 9, 10 and 11** distinguish canonical ZVCF from the deprecated `compute_zvcf(q)`
  gravity-only shim.
- **Chapter 10 (ground reaction)** matches `ground_reaction.py`: centre of pressure, free moment
  `T_z = M_z − (x F_y − y F_x)`, moment transfer `M_c = M_O − c×F`, 10 N threshold, `None` below threshold.
- **Chapter 11 (grip wrench)** matches `grip_extraction.py`: Newton–Euler holding wrench, minimum-norm two-hand
  split `F_{L,R} = ½(R ∓ (M×h)/(h·h))` (re-derived), bare-club closing wrench.
- **Chapter 12 (impact parameters)** matches `extract.py` for heading, elevation, wrap, spin loft, plane fit, low
  point and smash factor. The one exception is the vertical face-location sign (UD-Q-08).
- **Chapter 67 acceptance tables are internally consistent.** All "vs FEM" percentages and the N→2N changes
  (+0.45 %, +0.64 %, −0.24 %, −0.34 %) recompute from the tabulated values. The numbers themselves were not regenerated.
- **`docs/validation/cross_engine_perturbation_receipt.json` reproduces.** A fresh run gives the same means to
  14–16 digits. The document states its own limits (two engines, one shared spec, setup declared not read back).
- **`docs/validation/cross_engine_v1.md` is honest**: zero comparisons, status `blocked_by_closed_unmerged_dependencies`.
- **The published-shot fixture is sourced.** `reference_shots_15443.json` names publisher, URLs and access date;
  the two wedge rows that miss are `xfail(strict=True)` with the measured error.
- **The deferred-validation catalog is clean.** All 16 entries are `deferred`, every prerequisite has
  `evidence: null`, every board decision is `pending`. No lab or hardware item is marked done.
- **The retracted Drake receipt cannot be read as accepted by the motion-matching ledger.**
  `motion_matching/ledger.py:369-392` takes verdicts only from the acceptance registry (see UD-Q-12 for the residue).
- **The three readiness ledgers all say `release_status: blocked`**, and the BunkerShot3D ledger lists all 16
  children as open.
- **Ledger-cited tests are not quarantined** in `scripts/config/unit_gate_quarantine.json`.

## Prior-Review Status

| Prior ID               | Title                                                                       | Status now               | Evidence                                                                                                 |
| ---------------------- | --------------------------------------------------------------------------- | ------------------------ | -------------------------------------------------------------------------------------------------------- |
| F-UD-008               | ZVCF/ZTCF redundant-coordinate guard tests `q[-1] != 0`                     | Still present            | `src/shared/python/simulation_backends/ztcf_zvcf.py:335-337`                                             |
| F-UD-012               | Rust "numeric parity" tests assert `is not None`                            | Still present            | `tests/rust_bindings/test_rust_python_numeric_parity.py:131-134`                                         |
| F-UD-013               | `tests/cross_engine/test_cross_engine_equivalence.py` claims to be the gate | Fixed                    | file renamed; `tests/cross_engine/test_cross_engine_equivalence_helpers.py:1-3` says "**not** a CI gate" |
| F-UD-014               | Governance gate passes with zero registered calculations                    | Partly addressed; hollow | six calculations now registered, gate still content-blind (UD-Q-03)                                      |
| F-UD-024               | Readiness ledger internally inconsistent                                    | Still present            | `src/config/industrial_readiness.json:58`, `:95`, `:124` (UD-Q-05)                                       |
| F-UD-028               | Trajectory evaluator solves `M(q)` five times per sample                    | Still present            | `src/shared/python/simulation_backends/ztcf_zvcf.py:633-642`                                             |
| F-UD-034               | Pinocchio energy test asserts `KE >= 0` at zero velocity                    | Still present            | `tests/unit/engines/mujoco/test_pinocchio_interface.py:120-133`                                          |
| F-UD-043               | Readiness ledgers are hand-entered                                          | Still present            | `src/config/industrial_readiness_loader.py:199-237` (UD-Q-05, UD-Q-07)                                   |
| #9410 remediation note | "U3 still reads `open` and needs its own update"                            | Half done                | queue entry now `merged`; acceptance prose and blockers not updated (UD-Q-05)                            |
| F-UD-035, F-UD-038     | Quarantined security tests; parity simulators differ                        | Not re-checked           | outside this slice                                                                                       |

## Findings

| ID                                                                                             | Severity | Category           | Confidence           | Size | Title                                                                                                    |
| ---------------------------------------------------------------------------------------------- | -------- | ------------------ | -------------------- | ---- | -------------------------------------------------------------------------------------------------------- |
| [`UD-Q-01`](../issues/UD-Q-01-reconcile-the-zvcf-definition-across-the-terminology-contrac.md) | Medium   | docs-vs-code       | Confirmed-Reproduced | M    | Reconcile the ZVCF Definition Across the Terminology Contract, Paper Chapters and SPEC                   |
| [`UD-Q-02`](../issues/UD-Q-02-stop-serving-a-gravity-holding-torque-as-zvcf-in-the-drake-p.md) | High     | numerical-method   | Confirmed-Reproduced | M    | Stop Serving a Gravity Holding Torque as "ZVCF" in the Drake, Pinocchio and MuJoCo Paths                 |
| [`UD-Q-03`](../issues/UD-Q-03-make-the-design-manual-gate-verify-registry-content-and-corr.md) | Medium   | governance         | Confirmed-Reproduced | M    | Make the Design-Manual Gate Verify Registry Content, and Correct the Mis-Bound Entries                   |
| [`UD-Q-04`](../issues/UD-Q-04-make-the-nightly-cross-engine-validation-workflow-run-engine.md) | Medium   | validation-gap     | Confirmed-Reproduced | M    | Make the "Nightly Cross-Engine Validation" Workflow Run Engines, and Close the Engine-Floor Fall-Through |
| [`UD-Q-05`](../issues/UD-Q-05-fix-the-merged-but-blocking-u3-entry-and-enforce-evidence-in.md) | Medium   | ledger-integrity   | Confirmed-Reproduced | S    | Fix the Merged-but-Blocking U3 Entry and Enforce Evidence in the Readiness Loader                        |
| [`UD-Q-06`](../issues/UD-Q-06-remove-the-unit-mass-energy-proxy-that-the-u1-ledger-entry-s.md) | Medium   | numerical-method   | Confirmed-Reproduced | S    | Remove the Unit-Mass Energy Proxy That the U1 Ledger Entry Says Is Gone                                  |
| [`UD-Q-07`](../issues/UD-Q-07-bind-the-ledgers-recorded-tools-pin-to-the-actual-pinned-rev.md) | Medium   | ledger-integrity   | Confirmed-By-Reading | S    | Bind the Ledgers' Recorded Tools Pin to the Actual Pinned Revision                                       |
| [`UD-Q-08`](../issues/UD-Q-08-correct-the-vertical-impact-location-sign-for-left-handed-go.md) | Medium   | numerical-method   | Confirmed-Reproduced | S    | Correct the Vertical Impact-Location Sign for Left-Handed Golfers                                        |
| [`UD-Q-09`](../issues/UD-Q-09-normalise-the-energy-balance-check-by-work-not-by-a-datum-de.md) | Medium   | numerical-method   | Confirmed-Reproduced | S    | Normalise the Energy-Balance Check by Work, Not by a Datum-Dependent Total Energy                        |
| [`UD-Q-10`](../issues/UD-Q-10-remove-the-calculation-inventory-is-empty-statements-that-co.md) | Medium   | docs-vs-code       | Confirmed-By-Reading | S    | Remove the "Calculation Inventory Is Empty" Statements That Contradict the Registry                      |
| [`UD-Q-11`](../issues/UD-Q-11-source-or-retire-the-ground-truth-ball-flight-table-in-valid.md) | Low      | provenance         | Confirmed-By-Reading | S    | Source or Retire the "Ground Truth" Ball-Flight Table in `validation_pkg`                                |
| [`UD-Q-12`](../issues/UD-Q-12-void-the-retracted-drake-g1-receipt-in-place.md)                 | Low      | evidence-integrity | Confirmed-By-Reading | S    | Void the Retracted Drake G1 Receipt in Place                                                             |

## Open Questions

1. **Which paper artefacts were generated after #14494?** UD-Q-01 step 5 needs the HDF5 files behind the
   proximal-to-distal figures. They were not located or opened in this audit.
2. **Are the ledger merge SHAs real commits on `main`?** The shallow clone cannot answer. A full-history clone
   should run `git merge-base --is-ancestor` for `ee7792c5…`, `c9b15bb8…`, `a389fcc2…`, `8ef1bec8…` and `ba841ae5…`.
3. **Is twice-weekly the intended cadence for the extended tier?** The cron and the word "nightly" disagree; the
   owner should pick one (UD-Q-04 step 3).
4. **What is the intended `toe_axis` convention for a mirrored left-handed club model?** UD-Q-08 is wrong under
   either convention, but the fix site (extract versus adapter) depends on the answer.
5. **`SPEC.md:2742` says "Performance scaling beyond 100-muscle models not yet tested"**, while `SPEC.md:59` and
   the user manual (`docs/user_guide/upstream_drift_user_manual/ch02_architecture_overview.md:170`, "Maximum muscles
   (tested) 290") claim 290-muscle support.
   Which statement is current was not determined.
6. **The release-claim review at `SPEC.md:488-491`** ("All 36 release claims now link to supporting atomic claims,
   evidence, negative controls …") was not audited. Given UD-Q-01, the claims that involve ZVCF should be re-read.
7. **F-UD-008, F-UD-012, F-UD-028 and F-UD-034 are still present** but sit in code owned by other slices. They are
   recorded in the status table only, to avoid duplicate issues.
8. **Design-manual chapters 13–66, 68 and 69 were not compared with code.** Chapter 69's cross-engine tolerances
   (1 mm, 1 %, 2°) and chapter 67's per-engine table are quantitative claims that still need an executed check.

---

`<audit-workdir>` was a temporary directory. Only the scripts and output that an issue cites were kept; they are in [evidence/UD-Q](../evidence/UD-Q/).
