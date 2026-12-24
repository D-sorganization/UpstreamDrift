# Measured Prediction Loop: User Guide

Epic #17175. The calculations, with equations, are in the design-manual chapter
[Measured Prediction Loop](../../manuals/upstreamdrift/chapters/71-prediction-validation.qmd).
The contract is [ADR-0065](../adr/0065-measured-prediction-loop-contract.md) and
progress is tracked in the
[readiness index](../operations/prediction-validation-readiness-index.md).

## What It Is

A way to write down a prediction about an equipment change before the outcome is
measured, and to score it afterwards against held-out measurements and two simple
baselines. It has three records: an intervention spec (what changes), a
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

The `study` commands (`plan-status`, `plan-sign`, `seal`, `score`) run on the
command line only; the [paired study runbook](paired_study_runbook.md) gives
their order and inputs.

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
One command takes at most 100,000 samples.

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

1. **Evidence rung and the synthetic notice.** A synthetic scorecard supports no
   claim, whatever its verdict.
2. **Verdict.** `passed`, `failed`, `insufficient_data` or `blocked`.
3. **Gates per quantity.** Enough units and clusters, and enough of the planned
   targets scored; error no larger than the registered multiple of the noise
   floor; better than both baselines with the lower Student-t limit above zero;
   interval coverage inside its band; intervals not much wider than shot noise
   requires. The chapter defines each gate.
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

Promotion also needs a signed pre-registration, resolved prerequisites and every
gate passed.

## What Only the Owner Can Do

The pre-registration
(`src/config/prediction_validation_preregistration.json`) is an unsigned draft.
Its values are proposals. No agent may sign it.

**Check before signing:**

1. The scored quantities: club speed, ball speed, launch angle, back spin, carry
   distance, face angle and launch direction. All seven must pass. A quantity that
   your instrument derives instead of observing (often carry) is never scored, so
   promotion is impossible unless you remove it before signing.
2. The interval level, baselines, ridge penalty and regression features.
3. The threshold rule and the gates.
4. The minimum units and clusters for each rung, and the paired study minimums
   (12 same-shaft repeat blocks, 10 scored shots per shaft visit).
5. The split rules. The paired study holds out whole shafts, and its
   `split_digest` is empty: compute it with `paired_split(golfers,
shafts).split_digest` and enter it before signing.
6. The five exclusion rules.

For a paired study you also sign a study plan, which fixes the shafts, blocks,
shot counts, instruments and bench records and must carry the body digest of the
signed pre-registration. The protocol lists what to decide before you do.

**Commands:**

```bash
ud-sim predict preregistration status
ud-sim predict preregistration sign --signed-by "<your name>" \
  --signed-on YYYY-MM-DD --out signed-preregistration.json
```

`sign` writes a copy, and needs `--force` to replace an existing file. To sign
the committed document itself, set `--out` to it and add `--in-place`; the
source must then be the committed document too. `--path` reads another
document, for a copy only.

**After signing:** the document pins its own digest. Any edit other than to the
sign-off block makes loading fail until it is signed again. A signer named as an
agent or a bot is refused. Scoring of non-synthetic data becomes possible;
signing alone promotes nothing.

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

## Outstanding Work

| Item                                                                    | Who                                 | Reference        |
| ----------------------------------------------------------------------- | ----------------------------------- | ---------------- |
| Sign the pre-registration                                               | Repository owner                    | #17177           |
| Fetch the MultiSenseGolf streams on a fleet host and confirm the layout | Fleet host operator                 | #17183           |
| Shaft bench measurements                                                | Named operator                      | #17186, DV-17186 |
| Paired shaft study                                                      | Owner approval and a named operator | #17187, DV-17187 |
| Resolve findings `UD-C-01`, `UD-Q-02`, `UD-C-23`, `UD-L-19`, `UD-A-10`  | Engineering                         | #17178           |
| Full-body MuJoCo against Pinocchio comparison                           | Engineering                         | #15794           |

The club-speed change the physics plant predicts for a 20 % stiffness change is
within its numerical sensitivity: its sign changes with the simulation lead-in
time. The intervals sample that lead-in, the central change does not. Do not quote
it as a result.
