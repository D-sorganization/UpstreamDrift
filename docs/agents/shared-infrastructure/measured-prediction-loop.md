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
