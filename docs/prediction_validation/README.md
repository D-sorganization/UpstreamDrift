# Measured Prediction Loop: User Guide

Epic #17175. The calculations, with equations, are in the design-manual chapter
[Measured Prediction Loop](../../manuals/upstreamdrift/chapters/71-prediction-validation.qmd),
whose source continues in
[a second file](../../manuals/upstreamdrift/chapters/72-prediction-validation-studies-and-evidence.qmd).
The contract is [ADR-0065](../adr/0065-measured-prediction-loop-contract.md) and
progress is tracked in the
[readiness index](../operations/prediction-validation-readiness-index.md).

## What It Is

A way to write down a prediction about an equipment change before the outcome is
measured, and to score it afterwards against held-out measurements, two simple
baselines and twice the model's own prediction. It has three records: an intervention spec (what changes), a
prediction receipt (what is predicted) and a scorecard (how it compared).

## What It Is Not

- It is not validated. Every number produced so far comes from a manufactured
  plant or from synthetic inputs. No measured swing, bench test or study has been
  scored.
- It does not model how a golfer adapts to new equipment. The only admitted
  assumption is that the hands move the same way.
- It does not score internal quantities such as joint torques.
- A passing software check is not evidence about golfers.

## Quick Start

The commands live under `ud-sim predict`. Run `ud-sim predict <command> --help`
for every option.

| Command                                 | Purpose                                                                  |
| --------------------------------------- | ------------------------------------------------------------------------ |
| `ud-sim predict self-check`             | Score a manufactured study, to show the software recovers a known answer |
| `ud-sim predict run`                    | Write one prediction receipt for one intervention                        |
| `ud-sim predict sweep`                  | Write receipts for a list of interventions from one parameter estimate   |
| `ud-sim predict preregistration status` | Show whether the rules are signed                                        |
| `ud-sim predict preregistration sign`   | Write a signed copy (repository owner only)                              |
| `ud-sim predict study`                  | Run the paired shaft study from files; see the runbook                   |

The `study` commands run on the command line only. In the order of a study, under
`ud-sim predict study`:

| Command         | Purpose                                                                                                                     |
| --------------- | --------------------------------------------------------------------------------------------------------------------------- |
| `bench-sheet`   | Write an empty bench record sheet of one shaft                                                                              |
| `bench-record`  | Write a bench record from a filled sheet                                                                                    |
| `plan-draft`    | Write an unsigned study plan from a short description                                                                       |
| `noise-floor`   | Print the noise of the repeat blocks of a pilot calibration file; write nothing                                             |
| `pin-split`     | Write an unsigned pre-registration copy with the plan's split and the noise ceilings, from a pilot or typed with their unit |
| `plan-sign`     | Write a signed copy of a study plan (repository owner only)                                                                 |
| `plan-status`   | Show whether a study plan is well formed, signed and pinned                                                                 |
| `shot-files`    | Write the empty collection log and shot files                                                                               |
| `conditions`    | Write the conditions of every shaft from its bench record                                                                   |
| `fit-settings`  | Write the start values and bounds of the calibration fit                                                                    |
| `data-manifest` | Write the data manifest from the collection log and the raw exports                                                         |
| `seal`          | Predict every held-out shaft and seal the predictions                                                                       |
| `score`         | Verify the seal, then read the held-out data and score it                                                                   |
| `verify`        | Compute a stored scorecard again from the study files; write nothing                                                        |

The pre-registration itself is signed with `ud-sim predict preregistration sign`.
The [paired study runbook](paired_study_runbook.md) gives the order, the inputs, the
files and the refusal messages.

Save this as `intervention.json`:

```json
{
  "schema": "ud-intervention-spec/v1",
  "intervention_id": "example-softer-shaft",
  "kind": "shaft_stiffness",
  "description": "Software demonstration: shaft stiffness scale 1.0 to 0.8",
  "baseline_condition": {
    "club_length_m": 1.14,
    "head_mass_kg": 0.2,
    "shaft_stiffness_scale": 1.0,
    "static_loft_rad": 0.18
  },
  "intervention_condition": {
    "club_length_m": 1.14,
    "head_mass_kg": 0.2,
    "shaft_stiffness_scale": 0.8,
    "static_loft_rad": 0.18
  },
  "adaptation_assumption": "fixed_hand_motion"
}
```

and this, with invented values for the manufactured plant, as `estimate.json`:

```json
{
  "names": ["hand_speed_mps", "release_gain", "delivered_loft_offset_rad"],
  "mean": [9.5, 4.0, 0.0],
  "covariance": [
    [0.01, 0, 0],
    [0, 0.01, 0],
    [0, 0, 0.0001]
  ],
  "source": "declared_prior",
  "calibration_digest": null,
  "n_calibration_units": 0
}
```

Then:

```bash
ud-sim predict self-check
ud-sim predict run --plant manufactured \
  --intervention intervention.json --estimate estimate.json --out receipt.json
```

- `--plant manufactured` is test equipment with invented coefficients and needs
  `--estimate`. Its conditions are `club_length_m`, `head_mass_kg`,
  `shaft_stiffness_scale` and `static_loft_rad`.
- `--plant grip_driven_shaft` replays a synthetic reference grip track through a
  flexible shaft. Its conditions are `shaft_stiffness_scale` and `shaft_mass_kg`.
  Its receipts are currently `blocked` (audit finding `UD-L-19` is open), so it
  returns reasons and no numbers. `--club` and `--flight-model` apply to it only.
- `sweep` takes `--interventions`, a JSON list of specs.
- `self-check` takes `--format markdown` (default) or `json`.
- `--noise-model` adds predictive intervals; see below.
- `--out` refuses to overwrite an existing file unless `--force` is given. Of the
  commands above, only `preregistration sign --in-place` can write the committed
  pre-registration.

Exit codes for `run` and `sweep`: 0 predicted, 1 blocked (the receipt is still
written in full), 2 invalid input. For `self-check`: 0 passed, 1 not passed,
2 error.

Every input document is limited to 1,000,000 bytes and 32 levels of nesting.
One command takes at most 100,000 samples. A repeated key in a JSON document and a
number larger than 1e50 in size are refused.

### Predictive Intervals

A predictive interval needs the shot-to-shot noise of the planned measurement.
Save it as `noise.json` (the values here are invented) and pass
`--noise-model noise.json` to `run` or `sweep`:

```json
{
  "shots_baseline": 8,
  "shots_intervention": 8,
  "repeatability_sd": { "club_speed": 0.5, "carry_distance": 3.0 }
}
```

`repeatability_sd` is the standard deviation of one shot in SI units, keyed by
outcome quantity. All three fields are required. A quantity that the plant does
not predict is refused; a predicted quantity that is left out gets no predictive
interval.

### REST and MCP

The same request can be made over REST (`POST /api/prediction/receipts`, sent as
`application/json`) and with the MCP tool `predict_intervention`. A request
names `plant` and `intervention`; `estimate`, `noise_model`, `samples`, `seed`,
`population`, `club` and `flight_model` are optional, and `noise_model` has the
three fields above.

- One request takes at most 5000 samples.
- A fitted estimate (`least_squares_fit`) carries the `plant_identity` of the
  plant it was fitted on. For any other plant or configuration the receipt is
  `blocked`, on the command line too.
- Only the `manufactured` plant is simulated inside a request. A
  `grip_driven_shaft` prediction takes minutes: a request returns its `blocked`
  receipt while a prerequisite is open, and otherwise is refused with a message
  to use `ud-sim predict run`.
- A `blocked` receipt is a succeeded run over MCP. The envelope carries
  `prediction.status` and `prediction.blockers` outside `delivery`. It carries
  them also when the receipt is delivered as an artifact. Read them to tell a
  blocked prediction from a result. The copy holds at most 16 reasons of 512
  characters; `prediction.blockers_truncated` says when it was shortened, and
  the receipt always has them whole.
- Invalid input is HTTP 422, or a failed run over MCP. A broken file on the
  server is HTTP 500, or a failed run, without any detail; see the server log.

The paired study commands have no REST route and no MCP tool. There is no command
that calibrates a golfer on its own or runs the open-data rung; those are Python
functions in `src/shared/python/prediction_validation/`.

## Reading a Receipt

| Field                           | Meaning                                                             |
| ------------------------------- | ------------------------------------------------------------------- |
| `status`                        | `predicted` or `blocked`                                            |
| `blockers`                      | Why there are no numbers                                            |
| `changes[].change`              | Intervention minus baseline at the mean parameters, in `unit`       |
| `changes[].expected_interval`   | Range from parameter uncertainty only                               |
| `changes[].predictive_interval` | Range for a measured difference of shot means, including shot noise |
| `claims[].tier`                 | `experimental` unless a passing paired study promoted it            |
| `parameter_source`              | `declared_prior` (assumed) or `least_squares_fit` (calibrated)      |
| `n_calibration_units`           | Distinct shots behind a fit                                         |
| `reduced_chi_square`            | Agreement of a fit with its noise; near one is good                 |
| `scale_degrees_of_freedom`      | Present when the noise scale was estimated from the shots           |
| `stages`                        | Model and input digest of each stage                                |

A receipt has no predictive interval unless a noise model is given. Do not
compare an expected interval with a measured shot
difference. A change of exactly zero with zero-width intervals can mean that the
plant has no path from that condition to that quantity (in the manufactured
plant, shaft stiffness does not change club speed).

## Reading a Scorecard

`self-check` prints a scorecard; `report.py` renders one as Markdown or JSON.
Read it in this order.

A scorecard or report file proves nothing by itself: one edited by hand and
consistent in itself still loads and renders as `validated`. To check a paired-study
claim, run `ud-sim predict study verify` with the study files. It compares the
scorecard file, not the Markdown report, and exits with 0 if the files give the same
scorecard, 1 if not and 2 if it refuses.

1. **Evidence rung and the synthetic notice.** A synthetic scorecard supports no
   claim, whatever its verdict.
2. **Verdict.** `passed`, `failed`, `insufficient_data` or `blocked`. A single
   quantity can be blocked; see [Paired-Study Rules](#paired-study-rules).
3. **Gates per quantity.** Enough units and clusters, and enough of the planned
   targets scored; error no larger than the registered multiple of the noise
   floor; better than both baselines and better than the doubled prediction, each
   with the lower Student-t limit above zero; interval coverage inside its band;
   intervals not much wider than shot noise requires. The chapter defines each
   gate.
4. **Metrics.** Error, bias, sign agreement (reported, not a gate) and skill.
5. **Tier decision.** The reasons a claim stays `experimental`.

`self-check` also writes a note to standard error that lists registered
quantities and regression features the synthetic study does not exercise.

## Evidence Rungs

| Rung         | What It Can Support                                                            |
| ------------ | ------------------------------------------------------------------------------ |
| Synthetic    | The software works as designed                                                 |
| Open Data    | A benchmark of the two baselines only; the model scorecard is always `blocked` |
| Bench        | Shaft properties, not golfer outcomes                                          |
| Paired Study | The only rung that can promote a claim to `validated`, for the golfer studied  |

Promotion also needs a signed pre-registration, resolved prerequisites and
evidence that was not read before. The registered promotion rule says which gates
must pass: under `all_quantities`, every gate of every scored quantity; under
`each_quantity`, every gate of the quantity that is promoted.

## Paired-Study Rules

- **Units of the kinematic features.** The pre-registration states the unit of each
  feature, and study records state it too. Records in another unit are refused by
  feature name. A fill-in shot file names the unit in its column names. The software
  cannot tell whether the numbers really are in that unit.
- **Plausible ranges.** Every value of a shot must lie in the range registered for
  its quantity or feature. One that does not is refused with file, shot, value and
  range. The same ranges hold on the open-data rung, where the run gives no number.
- **Range limit.** A visit whose mean kinematics lie further than
  `max_feature_distance` standard deviations of the golfer's calibration shots
  (wild calibration shots do not count in it) from their mean has no regression
  baseline, and the quantity is blocked. This finds a
  large slip, such as miles per hour read as metres per second, while the feature
  varies little from shot to shot; zeros and most such values are now refused by the
  plausible range first. A scale error of 5 percent is not found
  (`tests/unit/prediction_validation/test_study_ranges.py`). A feature recorded in
  coarse steps can block an honest study at the seal, before any held-out value is read:
  with steps of 10 ms and a standard deviation of 5 to 8 ms in none of 400 simulated
  studies of one golfer, and in up to 12 % if twelve golfers share the calibration shots.
  A feature that varies by a quarter of its step or less is blocked every time, unless a
  shaft moves it
  (`tests/unit/prediction_validation/test_coarse_feature_rates.py`,
  [all rates](noise_ceiling_costs.md#how-often-coarse-steps-block-an-honest-study)).
- **Copied kinematics.** A quantity is blocked at the seal if a registered feature has
  no usable spread in a golfer's calibration shots, and at scoring if it has one single
  value over both visits of each scored pair of a golfer.
- **Repeat-block yield.** For each quantity at least `min_repeat_block_yield` of the
  planned repeat blocks must give a null change. Below that the quantity is blocked,
  and if that holds for every quantity, `seal` stops. The report lists every lost
  repeat block with its code and recorded rule.
- **Noise ceiling.** The noise of a quantity may not exceed `max_noise_sd`; above it
  the quantity is blocked. `pin-split` computes the ceilings from a pilot and a factor,
  or takes your numbers, and the document records which. A ceiling as wide as the
  plausible range is refused; one that is a few times too large is only shown. The
  report shows the null change of every repeat block and the shots each visit lost.
- **Rules changed after a seal.** `seal` shows the noise of the calibration data. Before
  that it records the ceilings and features it used in the unblinding log, so the entry
  stays if the command then fails. If a later seal of the
  same study in the same directory uses others, the scorecard (`rule_changes`) and the
  report name each change. The study stays confirmatory, because no held-out value was
  read. For a raised ceiling take it that the ceiling bounded nothing. Only ceilings,
  scored quantities and registered features are named one by one. For any other changed
  value, such as a plausible range or `max_feature_distance`, the report gives the digest
  of the earlier pre-registration, and the reader compares the two documents.
- **Choice inside the yield.** Keeping only the noisiest 12 of 15 planned repeat
  blocks makes the noise 1.11 times too large, and a model that is off by 1.5
  standard deviations of a measured change then passes the accuracy and coverage
  gates in 56.3 percent of simulated studies instead of 36.3 percent
  (`test_what_leaving_out_calm_repeat_blocks_can_do` in
  `tests/unit/prediction_validation/test_documented_magnitude_and_noise_evidence.py`).
  Leaving out the two spare shots of every visit by their values makes the noise 2.04
  times too large and loses no block. A ceiling of 1.25 or 1.5 times the true noise
  blocks every such study, one of 2 times 57.0 percent with 12 repeat blocks
  (`test_documented_noise_ceiling_evidence.py`).
- **Blocked quantities.** A blocked quantity has no number at all. The others are
  scored, the overall verdict is `failed`, and under `all_quantities` nothing is
  promoted. If every quantity is blocked, the scorecard is `blocked`.
- **Rebuilt records.** Sealing, scoring, promotion and rendering read every record
  again from its own JSON text, so an object altered in the running process changes
  nothing. Replaced code still can.
- **Ledger digest.** The seal and the scorecard name a digest of the readiness
  ledger's rules for the sealed plant: whether it is refused, the findings on its
  path, their status, and the fix reference, merge commit and regression tests of each
  resolved one. A seal is not scored if any of these changed. Other findings are not
  part of the digest.
- **Lock on the logs.** One command at a time changes an unblinding log or an
  open-data reading log. A `*.lock` file left by a stopped command is deleted by a
  person; the runbook says when. A command whose lock was deleted stops
  without changing the log.

## What Only the Owner Can Do

The pre-registration
(`src/config/prediction_validation_preregistration.json`) is an unsigned draft.
Its values are proposals. The noise ceilings are left open, and the document cannot
be signed before you enter them. No agent may sign it.

**Check before signing:**

1. The scored quantities: club speed, ball speed, launch angle, back spin, carry
   distance, face angle and launch direction. Under the draft's promotion rule all
   seven must pass. A quantity that your instrument derives instead of observing
   (often carry) is never scored, so promotion is then impossible unless you remove
   it before signing.
2. The interval level, baselines, ridge penalty and regression features.
3. The threshold rule and the gates, with the derived comparison
   `doubled_prediction`.
4. The minimum units and clusters for each rung, and the paired study minimums
   (12 degrees of freedom of the noise from repeat blocks, 10 scored shots per shaft
   visit), and the noise ceiling of every quantity (`null` in the draft; see
   [Noise Ceilings](paired_study_runbook.md#noise-ceilings)). A repeat block is a
   calibration block with two visits to the reference shaft.
5. The split rules. The paired study holds out whole shafts, and its `split_digest` is
   empty. `ud-sim predict study pin-split` writes an unsigned copy with the digest of
   the study plan's split and the noise ceilings, from a pilot (recommended) or typed
   with their unit (`--max-noise-sd back_spin=143rpm`). Compare the lines it prints with
   your measurement, then sign that copy.
6. The five exclusion rules.
7. The plausible range of every quantity and feature. The draft is meant for an adult
   golfer with a driver or an iron, not for a long-drive competitor or a high-spin
   wedge shot. Widen what does not hold everything your golfer can do.

### Decisions to Take at Signing

Every value below is a proposal in an unsigned draft, except the noise ceilings, which
have none.

| Decision                             | Draft Value                                             | What to Weigh                                                                                                                                                                                                                                                                                                                                                         |
| ------------------------------------ | ------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Promotion rule and test family       | `all_quantities` with `bonferroni_across_quantities`    | Three combinations are accepted; see below                                                                                                                                                                                                                                                                                                                            |
| Degrees of freedom of the noise      | At least 12                                             | 24 raises the highest pass rate, and needs twice the repeat blocks                                                                                                                                                                                                                                                                                                    |
| Quantities to register               | The seven above                                         | A quantity whose true change is near zero cannot pass                                                                                                                                                                                                                                                                                                                 |
| Accepted range of a predicted change | About 0.67 to 2 times the true change                   | A model that overpredicts somewhat can pass more often than a perfect one                                                                                                                                                                                                                                                                                             |
| No shaft is judged alone             | The gates pool the held-out shafts                      | A wrong sign on the shaft with the smaller change can pass                                                                                                                                                                                                                                                                                                            |
| Coverage gate                        | Coverage band at 95 %, width at most 3 times shot noise | Intervals that are too narrow often pass                                                                                                                                                                                                                                                                                                                              |
| Units of the kinematic features      | m/s, m/s, rad, s (in the order of the features)         | Every study file must be in these units                                                                                                                                                                                                                                                                                                                               |
| Yield of the repeat blocks           | At least 0.8 of those planned                           | With 15 planned, three may be lost; with 24, four                                                                                                                                                                                                                                                                                                                     |
| Range limit of the features          | 8 standard deviations of the calibration shots          | Justified on generated data only                                                                                                                                                                                                                                                                                                                                      |
| Probe distance of the design check   | At least 2 standard deviations                          | Looser fit settings are refused                                                                                                                                                                                                                                                                                                                                       |
| Tolerance of the design check        | At most 0.25                                            | Derived on the manufactured plant only                                                                                                                                                                                                                                                                                                                                |
| Noise ceiling per quantity           | None; must be entered                                   | 1.5 times the noise of a pilot blocks one of seven honest quantities in 47.2 % of studies with 12 repeat blocks in both, 2.5 times in 1.2 % ([costs](noise_ceiling_costs.md#what-a-pilot-factor-costs)). For a ceiling that is a known multiple of the true noise 1.5 times blocks one in 5.3 % ([another table](noise_ceiling_costs.md#what-a-known-multiple-costs)) |
| Plausible ranges                     | See the draft                                           | Too narrow can end a study, because a held-out value cannot be excluded after sealing                                                                                                                                                                                                                                                                                 |

The features are, in order, `peak_lead_hand_speed`, `lead_hand_speed_at_impact`,
`peak_pelvis_thorax_separation` and `downswing_duration`. You also decide that a
blocked quantity stops every claim under `all_quantities`.

**Promotion rule and test family.** `all_quantities` with
`bonferroni_across_quantities` (the draft) divides the confidence over the seven
quantities and needs all of them. `all_quantities` with `per_quantity` does not
divide, and is more powerful. `each_quantity` with `bonferroni_across_quantities`
promotes single quantities, so a claim can stand although other quantities failed.
`each_quantity` with `per_quantity` is refused: at least one of seven quantities
that are each no better than no change would then pass in 16.1 % of simulated
studies, against 2.4 % with the division.

**A correct model does not always pass.** κ is the true change in standard
deviations of one measured change. These are simulated studies of a perfect model
on one quantity, against a regression baseline that knows nothing, so real studies
can only pass less often.

| Test Family and Repeat Blocks | κ = 2  | κ = 2.5 | κ = 3  | κ = 4  |
| ----------------------------- | ------ | ------- | ------ | ------ |
| Divided, 12                   | 51.4 % | 84.4 %  | 95.6 % | 97.8 % |
| Divided, 24                   | 51.7 % | 85.2 %  | 96.9 % | 99.1 % |
| Not Divided, 12               | 89.0 % | 96.9 %  | 97.7 % | 97.8 % |
| Not Divided, 24               | 90.0 % | 98.2 %  | 99.1 % | 99.1 % |

If seven independent quantities must all pass, 80 % of studies pass only from κ of
3.2 (divided) or 2.55 (not divided) with 12 repeat blocks, and 3.05 or 2.35 with 24.
No change reaches 95 % with 12 or 24.

All of these figures are for seven registered quantities, which share one coverage
band. However large the change, one quantity of a perfect model passes in at most
97.8 percent of studies if seven are registered, 96.3 percent if four are and 93.8
percent if one is (12 repeat blocks).

**Range and shafts.** At κ = 1.5, with the draft's test and 12 repeat blocks, a
model that predicts 1.25 times the true change passed 19.1 % of studies and a
perfect one 12.9 %. With true changes of 4 and 1 on the two held-out shafts, a
model that predicts 4 and -1 passed 50.9 %.

**Coverage gate.** Predictive intervals at 0.5, 0.7 and 0.8 of the right width
passed it in 41.5, 81.6 and 90.9 % of studies.

The chapter gives the full tables. Recompute these numbers with:

```bash
python3 -m pytest \
  tests/unit/prediction_validation/test_documented_magnitude_and_noise_evidence.py \
  -m slow
```

For a paired study you also sign a study plan, which fixes the shafts, blocks,
shot counts, instruments and bench records and must carry the body digest of the
signed pre-registration. The protocol lists what to decide before you do.

**Commands:**

```bash
ud-sim predict preregistration status
ud-sim predict preregistration sign --signed-by "<your full name>" \
  --signed-on YYYY-MM-DD --out signed-prereg.json
```

For a paired study, add `--path prereg.json`, the copy that `pin-split` wrote.
`sign` writes a copy, and needs `--force` to replace an existing file. To sign
the committed document itself, set `--out` to it and add `--in-place`; the
source must then be the committed document too. `--path` reads another
document, for a copy only.

**After signing:** the document pins its own digest. Any edit other than to the
sign-off block makes loading fail until it is signed again. Scoring of
non-synthetic data becomes possible; signing alone promotes nothing.

Sign with your full name in plain Latin letters (accents and letters such as ø, ł or
ß are fine): at least two words, without a title such as Dr, with full stops only
after initials, Jr, Sr or St. Write a name from another script in its Latin
transliteration. A name is refused if a word names software, a role or an AI vendor,
product or model, contains "bot" as a word or hyphenated part, or is a placeholder,
and some names of jobs, places and things are refused as a whole. Some such words are
also people's names (Claude, Devin, Gemma, Mistral and others); write an initial
instead, or change the list in `signer_names.py` by reviewed pull request. A signing
date in the future is refused. The check stops a program that signs under its own or
a careless name; it cannot tell a person from a program that types a person's name.
The control that matters is that the owner reviews the signed file in a pull request.

## Getting the Open Dataset

MultiSenseGolf, Harvard Dataverse, DOI
[10.7910/DVN/LCCLLW](https://doi.org/10.7910/DVN/LCCLLW), licence CC0.

1. Download it to a directory **outside** the repository.
2. Set `MULTISENSE_GOLF_ROOT` to that directory. There is no default.
3. Build and verify the manifest (`ud-multisense-manifest.json`) with
   `build_manifest`, `write_manifest` and `verify_manifest` from
   `open_data/manifest.py`.
4. On the first real stream file, run `audit_stream_layout` and `compare_layout`
   from `open_data/stream_reader.py`. The internal layout and joint order have not
   been confirmed against a real file.

Commit nothing from the dataset.

## Running the Open-Data Rung

There is no command. In Python, build a `Rung2Inputs`
(`open_data/rung2_records.py`), call `run_rung2` (`open_data/rung2.py`) and
render the result with `render_rung2_markdown` (`open_data/rung2_report.py`).

- Build the split from `swing_units_by_subject`, which lists every swing. Declare
  the swings from `unregistered_swings`, and those that fail capture admission, as
  exclusions, each under one rule.
- Supply the dataset manifest and a `stream_content_digest` for every swing.
- Supply held-out features and held-out outcomes as functions. They are called
  only for a run that is allowed to read held-out data.
- The run first checks the rules and the split, then runs the software self-check for
  its pre-registration. If that fails, no feature or outcome is read.
- Name an existing `run_directory`. Each reading of held-out outcomes is logged
  there in `open-data-reading-log.json` before the outcome function is called. A
  result whose log holds an earlier reading of another dataset manifest, exclusion
  list or seal is exploratory. Keep one run directory: deleting the log or using
  another directory hides the earlier readings.

The model scorecard is always `blocked`: the dataset has no club tracking and no
equipment change. What remains is a comparison of the two baselines, which
supports no claim. Nothing has been run on real data. The chapter lists what a
run refuses.

## The Shaft Bench Record and the Paired Study

- [Shaft bench record guide](shaft_bench_record.md) and the deferred record
  [DV-17186](../development/planning/DV-17186.md).
- [Paired shaft study protocol](paired_shaft_study_protocol.md), the
  [runbook](paired_study_runbook.md) and the deferred record
  [DV-17187](../development/planning/DV-17187.md).

## Limits Today

**No plant can be sealed for a physical study.** The manufactured plant is test
equipment and the readiness ledger refuses it on the paired-study rung for good.
The grip-driven shaft chain is blocked while finding `UD-L-19` is open.

The software cannot detect:

- records, kinematics as well as outcomes, that were invented consistently with
  each other;
- code that was replaced in the process that computes the result;
- a small error of scale in the kinematic features, such as 5 percent;
- a wrong value inside its plausible range that leaves the noise below the ceiling;
- a noise ceiling that is a few times too large, such as an mph number registered as m/s;
- kinematics copied per shaft, any held-out visit pasted into another, a copy with a
  differing shot, or block means copied into the calibration file; the sign to look for
  is a report that says the regression explains less than 10 % of the changes;
- wild feature values in one in ten calibration shots or more, which can widen the range
  limit;
- a cell copied within each shaft of the calibration file into more than nine of ten
  rows, a different one per shaft;
- that someone looked at the noise of the calibration data before the first seal and
  then chose a ceiling;
- kinematics or outcomes given to the wrong shot, visit, shaft or block;
- yards entered as metres, or a zero for an angle;
- the true reason why a shot was excluded;
- a scorecard file written by hand, which only `verify` answers;
- a deleted unblinding log with a new seal, a study sealed again in a new
  directory, or held-out files opened outside the software;
- a plant that misstates its own stages;
- wrong head mass or loft in the conditions;
- for a plant other than the shaft chain, a wrong absolute stiffness, because only
  the ratio to the reference shaft is checked;
- the spacing of the two reference visits of a repeat block, which the protocol asks
  for;
- a seal built by hand, which skips the bench-record check.

With pooled noise, the calibration design check can accept a design near its
tolerance for some studies only, and nothing outside the middle half of the declared
bounds is checked. The chapter gives the measured coverage under
"Coverage Evidence for the Calibration Rules".

## Outstanding Work

| Item                                                                    | Who                                 | Reference        |
| ----------------------------------------------------------------------- | ----------------------------------- | ---------------- |
| Sign the pre-registration                                               | Repository owner                    | #17177           |
| Fetch the MultiSenseGolf streams on a fleet host and confirm the layout | Fleet host operator                 | #17183           |
| Shaft bench measurements                                                | Named operator                      | #17186, DV-17186 |
| Paired shaft study                                                      | Owner approval and a named operator | #17187, DV-17187 |
| Resolve findings `UD-C-01`, `UD-Q-02`, `UD-C-23`, `UD-L-19`, `UD-A-10`  | Engineering                         | #17178           |
| Full-body MuJoCo against Pinocchio comparison                           | Engineering                         | #15794           |

The club-speed change the physics plant predicts for a 20 % stiffness change is about
as large as its numerical sensitivity: with the simulation lead-in time it varies from
-0.053 to -0.016 m/s on the reference arc (`test_shaft_start_state.py`). The simulation
now starts the shaft at the rate of its static bend, which keeps the sign but not the
size. #17197 is closed with that remainder disclosed as an allowance of 0.040 m/s, not
removed. The intervals sample that lead-in, the central change does not. Do not quote
it as a result.

The physics plant refuses three cases that would finish with wrong numbers. In the first, no
static bend was found in which the shaft is in balance at the start. This did not happen in
any of 2448 starts, down to stiffness scale 0.3 and a lead-in of 0.06 s. Up to plant version
4 a soft shaft on a short lead-in could be refused although its start exists; version 5 finds
it with a second solver. If it does happen, use a longer `lead_in_s` or a stiffer shaft. In the
second, the integration step is too long for the shaft: a run with 4 links at 0.556 ms ends with
145 m of carry instead of 185 m. Use a shorter `integration_dt_s` or fewer `chain_links`;
the default step suits up to 4 links. A receipt needs a margin below the limit of a single
run, because the prior's draws of damping and stiffness raise the stability number to 1.9
times its nominal value in 1000 draws: with 4 links and a Stiff driver shaft the nominal
step must stay below about 0.26 ms, where a single run allows 0.49 ms. In the third, the
nominal step is above 1 ms, which is too coarse with any number of links. This ceiling is
on the nominal step only. A sampled lead-in stretches the step by at most half a record
spacing over the lead-in: 0.04 percent at the default settings, but 1.25 ms from a nominal
1 ms with one record every 350 steps.

At the default settings (0.1 ms, 4 links) halving the step moves no outcome by more than
2e-7 of its change from stiffness scale 1.0 to 0.8 (driver, Stiff and Ladies, both scales,
lead-in 0.35 s). Between the default step and the limits the plant does not check accuracy:
with 4 links an outcome shifts by up to 0.145 of that change at about 0.47 ms. Chapter 72
gives the limits.
