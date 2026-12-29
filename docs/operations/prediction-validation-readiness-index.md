# Prediction Validation Readiness Index

<!-- AUTO-GENERATED — do not edit by hand. -->
<!-- Regenerate with: python3 -m scripts.generate_industrial_readiness_index -->

Generated from [`src/config/prediction_validation_readiness.json`](../../src/config/prediction_validation_readiness.json) (ledger v1.0.0).

Execution index for epic [#17175](https://github.com/D-sorganization/UpstreamDrift/issues/17175), the Measured Prediction Loop
epic that scores what-if predictions against held-out measurements. This
record says which work packages landed, what proves it, which remain open
and which audit findings still block a prediction. It is a
software-correctness record only — scientific and human
qualification are recorded separately, through the design-manual
governance pathway.

- **Release status:** 🔴 blocked
- **Reconciled against:** `40a197df1df3630400a7d22e4448dd22221c554b` on 2026-12-28
- **Audit snapshot:** `06eb3654b6e3d92c4af002e5fe4f95a20a7621c1` (context, not current branch identity)
- **Queue:** 1 merged · 15 open

## Priority Implementation Queue

- **M1** · [#17176](https://github.com/D-sorganization/UpstreamDrift/issues/17176) · P0 · ✅ merged
- **M2** · [#17177](https://github.com/D-sorganization/UpstreamDrift/issues/17177) · P0 · 🔴 open · owner claude-interactive-session, depends on [#17176](https://github.com/D-sorganization/UpstreamDrift/issues/17176)
- **M3** · [#17178](https://github.com/D-sorganization/UpstreamDrift/issues/17178) · P0 · 🔴 open · owner claude-interactive-session, depends on [#17176](https://github.com/D-sorganization/UpstreamDrift/issues/17176)
- **M4** · [#17179](https://github.com/D-sorganization/UpstreamDrift/issues/17179) · P1 · 🔴 open · owner claude-interactive-session, depends on [#17176](https://github.com/D-sorganization/UpstreamDrift/issues/17176)
- **M5** · [#17180](https://github.com/D-sorganization/UpstreamDrift/issues/17180) · P1 · 🔴 open · owner claude-interactive-session, depends on [#17176](https://github.com/D-sorganization/UpstreamDrift/issues/17176)
- **M6** · [#17181](https://github.com/D-sorganization/UpstreamDrift/issues/17181) · P0 · 🔴 open · owner claude-interactive-session, depends on [#17179](https://github.com/D-sorganization/UpstreamDrift/issues/17179), [#17180](https://github.com/D-sorganization/UpstreamDrift/issues/17180)
- **M7** · [#17182](https://github.com/D-sorganization/UpstreamDrift/issues/17182) · P1 · 🔴 open · owner claude-interactive-session, depends on [#17181](https://github.com/D-sorganization/UpstreamDrift/issues/17181)
- **M8** · [#17183](https://github.com/D-sorganization/UpstreamDrift/issues/17183) · P1 · 🔴 open · owner claude-interactive-session, depends on [#17177](https://github.com/D-sorganization/UpstreamDrift/issues/17177)
- **M9** · [#17184](https://github.com/D-sorganization/UpstreamDrift/issues/17184) · P1 · 🔴 open · owner claude-interactive-session, depends on [#17183](https://github.com/D-sorganization/UpstreamDrift/issues/17183), [#17178](https://github.com/D-sorganization/UpstreamDrift/issues/17178)
- **M10** · [#17185](https://github.com/D-sorganization/UpstreamDrift/issues/17185) · P1 · 🔴 open · owner claude-interactive-session, depends on [#17177](https://github.com/D-sorganization/UpstreamDrift/issues/17177), [#17181](https://github.com/D-sorganization/UpstreamDrift/issues/17181), [#17184](https://github.com/D-sorganization/UpstreamDrift/issues/17184)
- **M11** · [#17186](https://github.com/D-sorganization/UpstreamDrift/issues/17186) · P1 · 🔴 open · owner claude-interactive-session, depends on [#17177](https://github.com/D-sorganization/UpstreamDrift/issues/17177)
- **M12** · [#17187](https://github.com/D-sorganization/UpstreamDrift/issues/17187) · P1 · 🔴 open · owner claude-interactive-session, depends on [#17177](https://github.com/D-sorganization/UpstreamDrift/issues/17177), [#17186](https://github.com/D-sorganization/UpstreamDrift/issues/17186)
- **M13** · [#17188](https://github.com/D-sorganization/UpstreamDrift/issues/17188) · P1 · 🔴 open · owner claude-interactive-session, depends on [#17185](https://github.com/D-sorganization/UpstreamDrift/issues/17185), [#17187](https://github.com/D-sorganization/UpstreamDrift/issues/17187)
- **M14** · [#17189](https://github.com/D-sorganization/UpstreamDrift/issues/17189) · P1 · 🔴 open · owner claude-interactive-session, depends on [#17185](https://github.com/D-sorganization/UpstreamDrift/issues/17185)
- **M15** · [#17190](https://github.com/D-sorganization/UpstreamDrift/issues/17190) · P1 · 🔴 open · owner claude-interactive-session, depends on [#17189](https://github.com/D-sorganization/UpstreamDrift/issues/17189)
- **M16** · [#17191](https://github.com/D-sorganization/UpstreamDrift/issues/17191) · P1 · 🔴 open · owner claude-interactive-session, depends on [#17188](https://github.com/D-sorganization/UpstreamDrift/issues/17188)

### M1 — ADR, Schemas, and Readiness Ledger for the Measured Prediction Loop

✅ merged · P0 · [#17176](https://github.com/D-sorganization/UpstreamDrift/issues/17176)

- **Merge SHA:** `40a197df1df3630400a7d22e4448dd22221c554b`
- **Implementation:** `src/shared/python/prediction_validation/errors.py` · `src/shared/python/prediction_validation/vocabulary.py` · `src/shared/python/prediction_validation/claim_record.py` · `src/shared/python/prediction_validation/intervention.py` · `src/shared/python/prediction_validation/receipt.py` · `src/shared/python/prediction_validation/measurement.py` · `src/shared/python/prediction_validation/plant.py` · `src/shared/python/prediction_validation/schema_validation.py` · `src/shared/python/prediction_validation/__init__.py` · `schemas/prediction-intervention-spec-v1.json` · `schemas/prediction-receipt-v1.json` · `schemas/prediction-outcome-measurement-v1.json` · `schemas/prediction-claim-record-v1.json` · `schemas/prediction-scorecard-v1.json` · `src/config/industrial_readiness_loader.py` · `scripts/generate_industrial_readiness_index.py` · `src/config/prediction_validation_readiness.json` · `docs/adr/0065-measured-prediction-loop-contract.md`
- **Tests:** `tests/unit/prediction_validation/test_vocabulary.py` · `tests/unit/prediction_validation/test_claim_record.py` · `tests/unit/prediction_validation/test_intervention.py` · `tests/unit/prediction_validation/test_receipt.py` · `tests/unit/prediction_validation/test_receipt_fit_quality.py` · `tests/unit/prediction_validation/test_measurement.py` · `tests/unit/prediction_validation/test_plant.py` · `tests/unit/prediction_validation/test_headless_imports.py` · `tests/config/prediction_validation_readiness/test_prediction_validation_ledger.py` · `tests/unit/prediction_validation/test_schemas.py` · `tests/unit/prediction_validation/test_scorecard.py`

**Acceptance evidence.** ADR-0065 fixes the contract, and the five schemas (intervention spec, prediction receipt, outcome measurement, scorecard and scoped claim record) each have a validating and a rejecting document under test in `test_schemas.py` and `test_scorecard.py`. A user sees the blocked contract from `ud-sim predict run --plant grip_driven_shaft`: it exits 1 and writes a receipt with status `blocked`, the reason `UD-L-19 is open` and no predicted change. `ud-sim predict sweep --plant manufactured` writes one receipt per intervention, each claim carrying tier `experimental`, its quantity and a null evidence reference. The claim record carries tier, quantity, population, tolerance and evidence reference, follows Provenance v1 from #16492, and refuses a joint-torque quantity as a scored outcome (`test_claim_record.py`). This ledger loads through `IndustrialReadinessLedger.load` and reads `blocked`. Issue #17176 stays open under `do-not-automate` until the Board disposes of Repository_Management#3346; the issue state is not the evidence.

### M2 — Pre-Registration of Outcomes, Metrics, Baselines, Splits, and Threshold Rules

🔴 open · P0 · [#17177](https://github.com/D-sorganization/UpstreamDrift/issues/17177)

- **Owner:** claude-interactive-session
- **Depends on:** [#17176](https://github.com/D-sorganization/UpstreamDrift/issues/17176)
- **Source:** `src/shared/python/prediction_validation/preregistration.py` · `src/shared/python/prediction_validation/protocol.py` · `src/shared/python/prediction_validation/sign_off.py` · `src/shared/python/prediction_validation/split.py` · `src/shared/python/prediction_validation/repeatability.py` · `src/config/prediction_validation_preregistration.json` · `schemas/prediction-preregistration-v1.json` · `src/sim_run/predict_preregistration_command.py` · `src/shared/python/prediction_validation/signer_names.py` · `src/shared/python/prediction_validation/plausible_values.py` · `src/shared/python/prediction_validation/noise_ceilings.py`
- **Existing tests:** `tests/unit/prediction_validation/test_preregistration.py` · `tests/unit/prediction_validation/test_sign_off.py` · `tests/unit/prediction_validation/test_split.py` · `tests/unit/prediction_validation/test_repeatability.py` · `tests/unit/prediction_validation/test_signer_names.py` · `tests/unit/prediction_validation/test_plausible_ranges.py`

**Narrow PR plan.** Merged to main in #17201 (40a197df1df3630400a7d22e4448dd22221c554b). Delivered: the draft pre-registration with its digest, pin and sign-off rules, the threshold rules, the split plan and the status and sign commands. Remaining needs a human: the owner reviews the proposed values, enters the paired-study split digest and signs. No agent may sign it, and a signer that is an agent identity is refused.

### M3 — Prerequisite Gate on Open Audit Findings

🔴 open · P0 · [#17178](https://github.com/D-sorganization/UpstreamDrift/issues/17178)

- **Owner:** claude-interactive-session
- **Depends on:** [#17176](https://github.com/D-sorganization/UpstreamDrift/issues/17176)
- **Source:** `src/shared/python/prediction_validation/prerequisites.py` · `src/config/prediction_validation_readiness.json`
- **Existing tests:** `tests/unit/prediction_validation/test_prerequisites.py` · `tests/config/prediction_validation_readiness/test_prediction_validation_ledger.py` · `tests/unit/prediction_validation/test_prediction_rules.py`

**Narrow PR plan.** Merged to main in #17201 (40a197df1df3630400a7d22e4448dd22221c554b). Delivered: the prerequisite block and the gate that returns a blocked receipt with no numbers. Re-read at that commit: the three resolved findings point at commits that are ancestors of main (the gate itself checks only the form of a merge SHA), and the five open findings are still open in the source. Report owed by the third criterion of #17178, made here because nothing in the repository carried it: the sibling ledgers list #9417 (industrial readiness U4) and #9549 (impact zone I3) as open, while both issues were closed on 2026-10-14 and carry `verified-closed`. For #9549 the entry's own marker still holds at the vendored pin 44c89cc67d41a9e1ed64788589e98a5244f7507f: no module under `vendor/ud-tools/src/rate_of_closure` refers to `impact_interval`. For #9417 the closing pull request #12489 changed `deploy/README.md`, one packaging extra and its test; the release artifacts were not re-checked. Neither sibling ledger was changed; reconciling them belongs to epics #9539 and #9546. Remaining: record the merge commit of this report. Closing the open findings UD-C-01, UD-Q-02, UD-C-23, UD-L-19 and UD-A-10 is separate work in their own pull requests, tracked in the prerequisites block.

### M4 — Zero-Intervention Identity

🔴 open · P1 · [#17179](https://github.com/D-sorganization/UpstreamDrift/issues/17179)

- **Owner:** claude-interactive-session
- **Depends on:** [#17176](https://github.com/D-sorganization/UpstreamDrift/issues/17176)
- **Source:** `src/shared/python/prediction_validation/prediction.py` · `src/shared/python/prediction_validation/intervention.py`
- **Existing tests:** `tests/unit/prediction_validation/test_prediction.py`

**Narrow PR plan.** Merged to main in #17201 (40a197df1df3630400a7d22e4448dd22221c554b). Delivered: the exact no-op identity on the fixed-hand path, taken from the same code path as a real intervention. Remaining: the full-body admitted-baseline replay identity, which waits on the external issues #15493 and #15808.

### M5 — Outcome Chain From Rollout to Flight With Stage Provenance

🔴 open · P1 · [#17180](https://github.com/D-sorganization/UpstreamDrift/issues/17180)

- **Owner:** claude-interactive-session
- **Depends on:** [#17176](https://github.com/D-sorganization/UpstreamDrift/issues/17176)
- **Source:** `src/shared/python/prediction_validation/outcome_chain.py` · `src/shared/python/prediction_validation/outcome_chain_stages.py`
- **Existing tests:** `tests/unit/prediction_validation/test_outcome_chain.py` · `tests/unit/prediction_validation/test_shaft_start_state.py`

**Narrow PR plan.** Merged to main in #17201 (40a197df1df3630400a7d22e4448dd22221c554b). Delivered: the grip-driven shaft to flight chain with stage provenance, plant identity and a declared numerical allowance for the lead-in time. Main now starts the shaft at the rate of its static bend; the club-speed change of a softer shaft still varies by 0.037 m/s with the lead-in on the reference arc, so the allowance stays; #17197 is closed with that remainder disclosed, not removed. Remaining: full-body rollouts wait on work package 3 of the external issue #15824; the shaft stiffness stays declared as not bench-measured until #17186 has data; every receipt from this plant is blocked while UD-L-19 is open.

### M6 — Synthetic Recovery on a Manufactured Plant

🔴 open · P0 · [#17181](https://github.com/D-sorganization/UpstreamDrift/issues/17181)

- **Owner:** claude-interactive-session
- **Depends on:** [#17179](https://github.com/D-sorganization/UpstreamDrift/issues/17179), [#17180](https://github.com/D-sorganization/UpstreamDrift/issues/17180)
- **Source:** `src/shared/python/prediction_validation/manufactured_plant.py` · `src/shared/python/prediction_validation/synthetic_study.py` · `src/shared/python/prediction_validation/calibration.py` · `src/shared/python/prediction_validation/prediction.py` · `src/shared/python/prediction_validation/synthetic_validation.py`
- **Existing tests:** `tests/unit/prediction_validation/test_manufactured_plant.py` · `tests/unit/prediction_validation/test_synthetic_study.py` · `tests/unit/prediction_validation/test_calibration.py` · `tests/unit/prediction_validation/test_prediction_coverage.py` · `tests/unit/prediction_validation/test_synthetic_validation.py` · `tests/unit/prediction_validation/test_calibration_design.py` · `tests/unit/prediction_validation/test_documented_calibration_evidence.py` · `tests/unit/prediction_validation/test_software_rung_gate.py` · `tests/unit/prediction_validation/open_data/test_rung2_software_gate.py` · `tests/unit/sim_run/test_predict_study_gate.py`

**Narrow PR plan.** Merged to main in #17201 (40a197df1df3630400a7d22e4448dd22221c554b). Delivered: the manufactured plant, calibration with misfit and design refusals, recovery, interval coverage and the adaptation negative control, run as the software-rung self-check. A check after the merge found the stop condition unenforced: the open-data driver read calibration data without running the self-check, sealing and scoring of a paired study ran it after measured records had been examined, and no committed test checked recovery over several study seeds. The change that carries this text runs the self-check first in `run_rung2`, `seal_predictions`, `check_seal` and the study commands that read calibration or pilot shots, and adds a recovery test over 30 study seeds, five by default and the rest marked slow. Not gated, by decision: commands that record, hash, describe or plan from measured files without computing from outcomes (`bench-record`, `conditions`, `data-manifest`, `plan-draft`), and library functions that carry no rules, which the self-check itself uses. Remaining: record the merge commit of that change.

### M7 — Cross-Engine Comparison of Predicted Changes

🔴 open · P1 · [#17182](https://github.com/D-sorganization/UpstreamDrift/issues/17182)

- **Owner:** claude-interactive-session
- **Depends on:** [#17181](https://github.com/D-sorganization/UpstreamDrift/issues/17181)
- **Source:** `src/shared/python/prediction_validation/cross_engine.py`
- **Existing tests:** `tests/unit/prediction_validation/test_cross_engine.py`

**Narrow PR plan.** Merged to main in #17201 (40a197df1df3630400a7d22e4448dd22221c554b). Delivered: the comparison of predicted changes, which can never promote a tier. Remaining: the MuJoCo against Pinocchio full-body run, which waits on the external issue #15794.

### M8 — MultiSenseGolf Stream Access, Hash Manifest, and Identifiability Audit

🔴 open · P1 · [#17183](https://github.com/D-sorganization/UpstreamDrift/issues/17183)

- **Owner:** claude-interactive-session
- **Depends on:** [#17177](https://github.com/D-sorganization/UpstreamDrift/issues/17177)
- **Source:** `src/shared/python/prediction_validation/open_data/__init__.py` · `src/shared/python/prediction_validation/open_data/dataset_root.py` · `src/shared/python/prediction_validation/open_data/manifest.py` · `src/shared/python/prediction_validation/open_data/stream_reader.py` · `src/shared/python/prediction_validation/open_data/outcomes.py` · `src/shared/python/prediction_validation/open_data/identifiability.py` · `src/shared/python/prediction_validation/open_data/kinematic_features.py`
- **Existing tests:** `tests/unit/prediction_validation/open_data/test_dataset_root.py` · `tests/unit/prediction_validation/open_data/test_manifest.py` · `tests/unit/prediction_validation/open_data/test_stream_reader.py` · `tests/unit/prediction_validation/open_data/test_outcomes.py` · `tests/unit/prediction_validation/open_data/test_identifiability.py` · `tests/unit/prediction_validation/open_data/test_kinematic_features.py`

**Narrow PR plan.** Merged to main in #17201 (40a197df1df3630400a7d22e4448dd22221c554b). Delivered: the root resolver, manifest, stream reader, feature extraction and identifiability audit against synthetic fixtures labelled as an assumed layout. Remaining needs data: the MultiSenseGolf per-swing streams must be fetched on a fleet host and their layout confirmed against the real files.

### M9 — Per-Participant Fits on Calibration Swings

🔴 open · P1 · [#17184](https://github.com/D-sorganization/UpstreamDrift/issues/17184)

- **Owner:** claude-interactive-session
- **Depends on:** [#17183](https://github.com/D-sorganization/UpstreamDrift/issues/17183), [#17178](https://github.com/D-sorganization/UpstreamDrift/issues/17178)
- **Source:** `src/shared/python/prediction_validation/baselines.py` · `src/shared/python/prediction_validation/repeatability.py` · `src/shared/python/prediction_validation/open_data/rung2_records.py`
- **Existing tests:** `tests/unit/prediction_validation/test_baselines.py` · `tests/unit/prediction_validation/test_repeatability.py`

**Narrow PR plan.** Merged to main in #17201 (40a197df1df3630400a7d22e4448dd22221c554b). Delivered: the calibration-only per-participant baseline fits and the repeatability estimate. Remaining needs data: no participant fit exists until the MultiSenseGolf streams from #17183 are available.

### M10 — Scorecard v1 on Open Data

🔴 open · P1 · [#17185](https://github.com/D-sorganization/UpstreamDrift/issues/17185)

- **Owner:** claude-interactive-session
- **Depends on:** [#17177](https://github.com/D-sorganization/UpstreamDrift/issues/17177), [#17181](https://github.com/D-sorganization/UpstreamDrift/issues/17181), [#17184](https://github.com/D-sorganization/UpstreamDrift/issues/17184)
- **Source:** `src/shared/python/prediction_validation/scoring.py` · `src/shared/python/prediction_validation/scorecard.py` · `src/shared/python/prediction_validation/scorecard_inputs.py` · `src/shared/python/prediction_validation/gate_statistics.py` · `src/shared/python/prediction_validation/report.py` · `src/shared/python/prediction_validation/open_data/rung2.py` · `src/shared/python/prediction_validation/open_data/rung2_report.py` · `schemas/prediction-scorecard-v1.json` · `src/shared/python/prediction_validation/scorecard_gates.py` · `src/shared/python/prediction_validation/scoring_records.py` · `src/shared/python/prediction_validation/open_data/reading_log.py`
- **Existing tests:** `tests/unit/prediction_validation/test_scoring.py` · `tests/unit/prediction_validation/test_scorecard.py` · `tests/unit/prediction_validation/test_gate_statistics.py` · `tests/unit/prediction_validation/test_report.py` · `tests/unit/prediction_validation/open_data/test_rung2.py` · `tests/unit/prediction_validation/open_data/test_rung2_ranges.py` · `tests/unit/prediction_validation/test_documented_gate_evidence.py` · `tests/unit/prediction_validation/test_documented_magnitude_and_noise_evidence.py` · `tests/unit/prediction_validation/test_magnitude_comparison.py` · `tests/unit/prediction_validation/open_data/test_reading_log.py`

**Narrow PR plan.** Merged to main in #17201 (40a197df1df3630400a7d22e4448dd22221c554b). Delivered: the scorecard engine and the open-data driver, which seals its predictions before it reads a held-out outcome; tested on synthetic data only. Remaining needs a human and data: the signed pre-registration (#17177) and the MultiSenseGolf streams (#17183). No open-data result exists.

### M11 — Shaft Bench Record for the Study Shafts

🔴 open · P1 · [#17186](https://github.com/D-sorganization/UpstreamDrift/issues/17186)

- **Owner:** claude-interactive-session
- **Depends on:** [#17177](https://github.com/D-sorganization/UpstreamDrift/issues/17177)
- **Source:** `src/shared/python/prediction_validation/bench_record.py` · `schemas/shaft-bench-record-v1.json` · `docs/prediction_validation/shaft_bench_record.md` · `docs/development/planning/DV-17186.md` · `docs/development/planning/source-17186.json` · `src/shared/python/prediction_validation/bench_sheet.py`
- **Existing tests:** `tests/unit/prediction_validation/test_bench_record.py` · `tests/unit/repo_hygiene/test_dv_mpl_catalog_entries_17175.py` · `tests/unit/prediction_validation/test_bench_sheet.py`

**Narrow PR plan.** Merged to main in #17201 (40a197df1df3630400a7d22e4448dd22221c554b). Delivered: deferred-validation record DV-17186 and the bench-record contract, loader and consistency check. Remaining is physical work that no agent can execute: bench measurement of EI(s), GJ, clamped frequency, mass and balance point, and a shaft model that accepts the measured profile. No bench data exists.

### M12 — Paired Shaft Study Protocol and Data Collection

🔴 open · P1 · [#17187](https://github.com/D-sorganization/UpstreamDrift/issues/17187)

- **Owner:** claude-interactive-session
- **Depends on:** [#17177](https://github.com/D-sorganization/UpstreamDrift/issues/17177), [#17186](https://github.com/D-sorganization/UpstreamDrift/issues/17186)
- **Source:** `src/shared/python/prediction_validation/study_design.py` · `src/shared/python/prediction_validation/study_plan.py` · `src/shared/python/prediction_validation/study_records.py` · `schemas/prediction-study-plan-v1.json` · `docs/prediction_validation/paired_shaft_study_protocol.md` · `docs/development/planning/DV-17187.md` · `docs/development/planning/source-17187.json` · `docs/prediction_validation/paired_study_runbook.md` · `docs/prediction_validation/noise_ceiling_costs.md` · `src/shared/python/prediction_validation/fill_in.py` · `src/shared/python/prediction_validation/study_shot_files.py` · `src/shared/python/prediction_validation/study_collection.py` · `src/shared/python/prediction_validation/study_drafting.py` · `src/shared/python/prediction_validation/study_seal_inputs.py`
- **Existing tests:** `tests/unit/prediction_validation/test_study_design.py` · `tests/unit/prediction_validation/test_study_plan.py` · `tests/unit/prediction_validation/test_study_records.py` · `tests/unit/repo_hygiene/test_dv_mpl_catalog_entries_17175.py` · `tests/unit/prediction_validation/test_study_drafting.py` · `tests/unit/prediction_validation/test_study_fill_in.py` · `tests/unit/prediction_validation/test_study_seal_inputs.py`

**Narrow PR plan.** Merged to main in #17201 (40a197df1df3630400a7d22e4448dd22221c554b). Delivered: deferred-validation record DV-17187, the study design calculations and the signed study plan and data manifest records. Remaining is physical work that no agent can execute: owner approval, a golfer, a capture rig and a launch monitor. No study data has been collected.

### M13 — Scorecard v2 and Tier Decision From the Paired Study

🔴 open · P1 · [#17188](https://github.com/D-sorganization/UpstreamDrift/issues/17188)

- **Owner:** claude-interactive-session
- **Depends on:** [#17185](https://github.com/D-sorganization/UpstreamDrift/issues/17185), [#17187](https://github.com/D-sorganization/UpstreamDrift/issues/17187)
- **Source:** `src/shared/python/prediction_validation/paired_study.py` · `src/shared/python/prediction_validation/paired_units.py` · `src/shared/python/prediction_validation/sealing.py` · `src/shared/python/prediction_validation/sealed_rules.py` · `src/shared/python/prediction_validation/comparability.py` · `src/shared/python/prediction_validation/repeat_blocks.py` · `src/shared/python/prediction_validation/study_report.py` · `src/shared/python/prediction_validation/study_evidence.py` · `src/shared/python/prediction_validation/study_predictions.py` · `src/shared/python/prediction_validation/study_baseline.py` · `src/shared/python/prediction_validation/study_noise.py` · `src/shared/python/prediction_validation/bench_conditions.py` · `src/shared/python/prediction_validation/canonical.py` · `src/shared/python/prediction_validation/log_lock.py` · `src/shared/python/prediction_validation/noise_basis.py`
- **Existing tests:** `tests/unit/prediction_validation/test_paired_study.py` · `tests/unit/prediction_validation/test_sealing.py` · `tests/unit/prediction_validation/test_sealed_rules.py` · `tests/unit/prediction_validation/test_pilot_ceiling_costs.py` · `tests/unit/prediction_validation/test_coarse_feature_rates.py` · `tests/unit/sim_run/test_predict_study_rule_changes.py` · `tests/unit/prediction_validation/test_comparability.py` · `tests/unit/prediction_validation/test_repeat_blocks.py` · `tests/unit/prediction_validation/test_study_integrity.py` · `tests/unit/prediction_validation/test_study_wiring.py` · `tests/unit/prediction_validation/test_study_inputs.py` · `tests/unit/prediction_validation/test_null_change_noise.py` · `tests/unit/prediction_validation/test_canonical.py` · `tests/unit/prediction_validation/test_log_lock.py` · `tests/unit/prediction_validation/test_study_ranges.py` · `tests/unit/prediction_validation/test_noise_ceiling.py` · `tests/unit/prediction_validation/test_one_wrong_shot.py` · `tests/unit/prediction_validation/test_misplaced_kinematics.py` · `tests/unit/prediction_validation/test_documented_noise_ceiling_evidence.py` · `tests/unit/prediction_validation/test_noise_ceiling_basis.py` · `tests/unit/prediction_validation/test_kinematic_columns.py`

**Narrow PR plan.** Merged to main in #17201 (40a197df1df3630400a7d22e4448dd22221c554b). Delivered: the two-phase driver that seals predictions before unblinding and scores the paired study, exercised only by tests that forge measured provenance. Remaining needs data: the paired-study measurements from #17187. No tier can move to validated.

### M14 — Headless Prediction Surface: `ud-sim predict`, REST, and MCP

🔴 open · P1 · [#17189](https://github.com/D-sorganization/UpstreamDrift/issues/17189)

- **Owner:** claude-interactive-session
- **Depends on:** [#17185](https://github.com/D-sorganization/UpstreamDrift/issues/17185)
- **Source:** `src/sim_run/predict_command.py` · `src/sim_run/predict_inputs.py` · `src/api/routes/prediction.py` · `src/sim_run/agent_capabilities.py` · `src/sim_run/agent_capability_tools.py` · `src/sim_run/cli.py` · `src/sim_run/predict_study_command.py` · `src/sim_run/predict_study_inputs.py` · `src/sim_run/predict_study_authoring.py`
- **Existing tests:** `tests/unit/sim_run/test_predict_command.py` · `tests/unit/api/test_routes_prediction.py` · `tests/unit/sim_run/test_predict_study_command.py` · `tests/unit/sim_run/test_predict_study_authoring.py` · `tests/unit/sim_run/test_predict_study_noise.py` · `tests/unit/sim_run/test_predict_study_ceilings.py` · `tests/unit/sim_run/test_prediction_surfaces_headless.py`

**Narrow PR plan.** Merged to main in #17201 (40a197df1df3630400a7d22e4448dd22221c554b). Delivered: the CLI, REST and MCP adapters over the shared package. The external issue #15019 closed on 2026-12-27 and asks nothing more of this work: `predict_intervention` is in the generated capability inventory and in the conformance template. A check after the merge found that a blocked prediction over MCP read `succeeded`, with the block visible only inside `delivery` and not at all when the receipt was delivered as an artifact, and that no test covered GUI imports of the REST and MCP modules. The change that carries this text adds `prediction.status` and `prediction.blockers` to the envelope outside `delivery`, with tests for the inline and the artifact case, and import tests for those modules. Remaining: record the merge commit of that change.

### M15 — DOE Sweep Runner Emits Per-Point Receipts

🔴 open · P1 · [#17190](https://github.com/D-sorganization/UpstreamDrift/issues/17190)

- **Owner:** claude-interactive-session
- **Depends on:** [#17189](https://github.com/D-sorganization/UpstreamDrift/issues/17189)
- **Source:** `src/shared/python/prediction_validation/prediction.py` · `src/sim_run/predict_command.py`
- **Existing tests:** `tests/unit/prediction_validation/test_prediction.py` · `tests/unit/sim_run/test_predict_command.py`

**Narrow PR plan.** Merged to main in #17201 (40a197df1df3630400a7d22e4448dd22221c554b). Delivered: per-point receipts that share one calibration digest and one draw set. Remaining: integration with the DOE sweep runner from #16492, which does not exist yet.

### M16 — Design-Manual Chapter and Calculation Registry for Prediction Validation

🔴 open · P1 · [#17191](https://github.com/D-sorganization/UpstreamDrift/issues/17191)

- **Owner:** claude-interactive-session
- **Depends on:** [#17188](https://github.com/D-sorganization/UpstreamDrift/issues/17188)
- **Source:** `manuals/upstreamdrift/chapters/71-prediction-validation.qmd` · `manuals/upstreamdrift/chapters/72-prediction-validation-studies-and-evidence.qmd` · `manuals/upstreamdrift/calculation-registry.json` · `docs/prediction_validation/README.md`
- **Existing tests:** —

**Narrow PR plan.** Merged to main in #17201 (40a197df1df3630400a7d22e4448dd22221c554b). Delivered: the method chapter, the calculation registry entries and the user guides, marked unapproved. Remaining needs a human: scientific review, and final numbers from #17188.

## Acceptance Criteria

### ✅ Met — The Prediction Contract, Schemas and Readiness Ledger Are Merged on Main.

- **Blockers:** —

Merged to main in #17201 (40a197df1df3630400a7d22e4448dd22221c554b): ADR-0065, the five record schemas, the Python contracts that implement them, this ledger, its generated index and their tests.

### 🔴 Unmet — The Pre-Registration Is Signed by the Owner and Pinned to Its Body Digest Before Held-Out Data Is Read.

- **Blockers:** [#17177](https://github.com/D-sorganization/UpstreamDrift/issues/17177)

No signature exists. Signing is an owner action that no agent may perform.

### 🟡 Partial — Every Audit Finding on the Prediction Path Is Resolved With a Merge SHA and a Passing Regression Test.

- **Blockers:** [#17178](https://github.com/D-sorganization/UpstreamDrift/issues/17178)

UD-A-02, UD-G-01 and UD-H-02 are resolved. UD-C-01, UD-Q-02, UD-C-23, UD-L-19 and UD-A-10 are open; the prerequisites block says what each is missing.

### 🟡 Partial — The Software Rung Recovers a Known Intervention Effect With Nominal Coverage and Fails the Adaptation Negative Control.

- **Blockers:** [#17179](https://github.com/D-sorganization/UpstreamDrift/issues/17179), [#17180](https://github.com/D-sorganization/UpstreamDrift/issues/17180), [#17181](https://github.com/D-sorganization/UpstreamDrift/issues/17181), [#17182](https://github.com/D-sorganization/UpstreamDrift/issues/17182)

On main since #17201: `ud-sim predict self-check` recovers the manufactured effect with interval coverage inside its band and exits 0, and the adaptation negative control fails under test. Open: the merge record of the stop-condition fix (#17181), the full-body replay identity (#17179), full-body rollouts (#17180) and the MuJoCo against Pinocchio run (#17182), the last three each waiting on an external issue.

### 🔴 Unmet — A Scorecard on Open Data Is Published Against Both Baselines, Pass or Fail.

- **Blockers:** [#17177](https://github.com/D-sorganization/UpstreamDrift/issues/17177), [#17183](https://github.com/D-sorganization/UpstreamDrift/issues/17183), [#17184](https://github.com/D-sorganization/UpstreamDrift/issues/17184), [#17185](https://github.com/D-sorganization/UpstreamDrift/issues/17185)

No scorecard exists. The data has not been fetched and the pre-registration is unsigned.

### 🔴 Unmet — A Bench Record With Instrument and Uncertainty Data Is Filed for Every Study Shaft.

- **Blockers:** [#17186](https://github.com/D-sorganization/UpstreamDrift/issues/17186)

No bench measurement exists (deferred validation DV-17186).

### 🔴 Unmet — A Paired-Study Scorecard and Tier Decision Are Published, Pass or Fail.

- **Blockers:** [#17187](https://github.com/D-sorganization/UpstreamDrift/issues/17187), [#17188](https://github.com/D-sorganization/UpstreamDrift/issues/17188)

No paired study has been run (deferred validation DV-17187).

### 🟡 Partial — A Headless CLI, REST and MCP Surface Returns Receipts With Tier and Evidence, Including per Sweep Point.

- **Blockers:** [#17189](https://github.com/D-sorganization/UpstreamDrift/issues/17189), [#17190](https://github.com/D-sorganization/UpstreamDrift/issues/17190)

On main since #17201: `ud-sim predict run` and `ud-sim predict sweep`, the REST route `POST /api/prediction/receipts` and the MCP tool `predict_intervention` return receipts with tier and evidence reference, one receipt per sweep point. Open: the merge record of the blocked-envelope fix for MCP (#17189), and integration with the DOE sweep runner of #16492, which does not exist yet (#17190).

### 🔴 Unmet — The Design-Manual Chapter and Calculation Registry Entries Are Reviewed and Approved.

- **Blockers:** [#17191](https://github.com/D-sorganization/UpstreamDrift/issues/17191)

No approved chapter exists; scientific review is outstanding.

## Prerequisite Audit Findings

### UD-A-02 — Correct the Tenfold Clubhead Moment-of-Inertia Defaults in the Swing-to-Flight Pipeline

✅ resolved · PR #17076 (issue #17073)

- **Merge SHA:** `e48d3776420c83b46412af0220e0672b2f2471b8`
- **Tests:** `tests/unit/physics/test_clubhead_moi_defaults_17073.py`

Defaults and presets derive from the 4.5e-4 kg m^2 driver constant and the pipeline rejects values above 1e-3 kg m^2; the regression test pins the closed-form off-centre speed loss.

### UD-C-01 — Make `InverseDynamicsSolver.compute_required_torques` Use the Requested Acceleration

🔴 open · PR #17072 (issue #17071), partial

- **Merge SHA:** —
- **Tests:** `tests/unit/engines/mujoco/test_inverse_dynamics.py`

The acceleration and external-force fix is merged (515e7eefa4cd18f569c5f9b998872addf4b62ef8) and its tests pass. Missing: the acceptance criterion that no numeric-method test in test_inverse_dynamics.py assert only shape or finiteness; several still do. decompose_forces also still returns zero inertial, Coriolis and gravity components.

### UD-Q-02 — Return the SPEC ZVCF Instead of a Gravity Holding Torque

🔴 open · no fix recorded

- **Merge SHA:** —
- **Tests:** —

PR #17072 states it does not cover this finding. zvcf_torque is still produced by the Drake, Pinocchio and MuJoCo analyzers and named in the engine help pages, so the grep acceptance criterion fails.

### UD-G-01 — Fail the Kinetic-Match Verdict When the Allocation Did Not Solve

✅ resolved · PR #17085 (issue #17068)

- **Merge SHA:** `d9ff58e6a79b705cfcee79cc6678554a6d9e505b`
- **Tests:** `tests/unit/motion_matching/test_kinetic_match_15685.py`

A failed frame raises AllocationFailedError, whose receipt is implausible with allocation_success and failed_frames; max_equilibrium_residual is configured and validated.

### UD-H-02 — Read the Receipt's Acceptance Block Instead of Defaulting the Tool Verdict to PASSED

✅ resolved · PR #17069 (issue #17068)

- **Merge SHA:** `c4196184aba134cd530987386a3808a0622f1ce9`
- **Tests:** `tests/tools/motion_matching/test_pipeline.py` · `tests/unit/motion_matching/test_pink_pipeline_receipts.py`

Across the committed evidence receipts the tool reports no PASSED verdict where the receipt is REJECTED or has no acceptance block; the anthro_driver receipt reads REJECTED.

### UD-C-23 — Flexible-Shaft Interface Accepts Configuration but Never Simulates Deflection

🔴 open · no fix recorded

- **Merge SHA:** —
- **Tests:** —

set_shaft_properties still initialises a modal state that nothing integrates, so get_shaft_state reports zero deflection; the API does not report the capability as unsupported and no regression test exists.

### UD-L-19 — Wire the Open-Loop Disclosure Gate Into the Flex-Sweep Pipeline or Stop Claiming It

🔴 open · PR #17159 (Refs #15684), partial

- **Merge SHA:** —
- **Tests:** `tests/unit/club_fitting/test_flex_sweep_gate_integration_15684.py`

The gate now runs in the flex-sweep CLI on real output (65e91facbee91c624f61cca7d8ab9d56027df397). Missing: disclosure identifiers defined once and shared. The gate keeps its own flag names mapped to repeated key literals, and the EI disclosure is keyed differently by the CLI (ei_profile_disclosure) and the panel (ei_profile). The F2 gate has no production caller.

### UD-A-10 — Make the Two Default Ball-Flight Simulators Agree (Viscosity, Landing, Spin Decay)

🔴 open · no fix recorded

- **Merge SHA:** —
- **Tests:** —

No fix is merged and none of the finding's proposed tests exist. ball_simulator.py and the Rust kernel still use a dynamic viscosity of 1.81e-5 Pa s while ball_enhanced_simulator.py uses 1.789e-5, stops on the first below-ground sample and applies spin decay after the step. The outcome chain declares this finding only when the Rust flight model is selected; the SciPy Waterloo-Penner flight path does not cross it.

## Keeping This Record Honest

`src/config/industrial_readiness_loader.py` refuses a ledger that claims
more than the tree supports. A merged entry must carry a 40-character
merge SHA, at least one test path, and user-visible acceptance evidence;
an open entry must carry no merge SHA, an owner, a plan, and a dependency
when no owner is named. Every referenced path must exist. Every open
issue must appear in an acceptance blocker list, and the release status
cannot read `ready` while any entry is open or any criterion is unmet.

An issue closure, a mock-only success, a changed golden file or a raised
tolerance is not evidence of correctness and must not be recorded here.
