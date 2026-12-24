# Paired Study Runbook

This is the operator's sequence for the `ud-sim predict study` commands.
**No study has been run.** The tests of these commands use forged measured
provenance on a manufactured plant, and nothing here is physical validation.

What the study is and how data are collected is in the
[collection protocol](paired_shaft_study_protocol.md). The method and what only
the owner may do are in the [user guide](README.md).

The commands run on the command line only. They are owner-run, file-based and
long-running, and signing must never be reachable remotely, so there is no REST
route and no MCP tool.

## Exit Codes

| Code | Meaning                                                                     |
| ---- | --------------------------------------------------------------------------- |
| 0    | Done. For `score`, the claim tier is `validated`.                           |
| 1    | `plan-status`: not verified. `seal`: blocked. `score`: not validated.       |
| 2    | Refused input. One line on standard error says why. Also an argument error. |

## Input Files

Each file is JSON and at most 1,000,000 bytes. No command creates these files,
and there is no importer from a launch monitor or capture export.

| File                             | Content                                                            |
| -------------------------------- | ------------------------------------------------------------------ |
| Plan                             | `ud-prediction-study-plan/v1` document                             |
| Pre-registration                 | Default is the committed document                                  |
| Bench record, one per shaft      | See the [bench record guide](shaft_bench_record.md)                |
| Data manifest                    | `ud-study-data-manifest/v1`: plan digest, exports and exclusions   |
| Calibration and held-out records | `{"measurements": [...], "kinematics": {shot id: features}}`       |
| Conditions                       | `{shaft id: {condition parameter: number}}` for the plant          |
| Fit settings                     | `{"initial_guess": {name: number}, "bounds": {name: [low, high]}}` |

Each entry of `measurements` is a `ud-outcome-measurement/v1` document with its
block, epoch and instrument. A records file holds about 2,000 measurements, so
give `--calibration` and `--held-out` several files, for example one per block. A
shot's kinematics must be in one file only.

`plan-sign` does not build a plan. Write the draft yourself. Its scored block
order and `block_order_digest` come from `block_order` and `block_order_digest`
in `study_design.py`.

## Sequence

### 1. Enter the Split Digest

Write the draft plan, then run:

```bash
ud-sim predict study plan-status --plan plan.json
```

It reads the plan and the pre-registration and writes nothing. It prints
`split_digest`, `plan_digest`, `preregistration_digest`, the block and target
counts, and `verified` with the reason if it is false. Enter `split_digest` at
`rungs.paired_study.split_digest` of the pre-registration. It depends only on the
golfer ids, shaft ids and shaft roles.

Entering it changes the digest of the pre-registration. Run `plan-status` again
and copy the printed `preregistration_digest` into the plan.

### 2. Sign the Pre-Registration (Owner Only)

See [what only the owner can do](README.md#what-only-the-owner-can-do).

### 3. Sign the Plan (Owner Only)

```bash
ud-sim predict study plan-sign --plan plan.json \
  --signed-by "<your name>" --signed-on YYYY-MM-DD --out signed-plan.json
```

It reads the plan and the pre-registration and writes a signed copy. It refuses a
plan that does not verify against the pre-registration, an agent or bot signer,
and an existing `--out` without `--force`. A plan edited after signing has to be
signed again.

### 4. Collect the Data

Follow the protocol's session procedure for **all** blocks, the scored ones
included. For each raw export write its name and SHA-256 into the data manifest,
and write every exclusion there, deciding it from instrument status and capture
gates only. Two more facts can take a scored pair out of the study, and only if
the manifest states them: a visit that was not measured in its planned epoch
(`relocated_visits`: `block_id`, `shaft_id`, `epoch_id`, `instrument_id`) and a
shot that more than one record claims (`ambiguous_shots`: shot ids). A held-out
record that shows either without being declared is refused at scoring. Make bench
records and the calibration records.

Hash the exports of the scored blocks without opening them. **Do not read any
held-out value before step 5 is done.** The data manifest has to be complete at
this point: the seal pins its digest, and `score` refuses a changed one.

### 5. Seal

```bash
ud-sim predict study seal --plan signed-plan.json \
  --data-manifest data-manifest.json --calibration cal-*.json \
  --bench bench-*.json --conditions conditions.json \
  --fit-settings fit.json --plant manufactured --out study-seal
```

`--preregistration`, `--samples`, `--club`, `--flight-model` and `--force` are
optional. The command takes no held-out file. It writes into `--out`:

| File                       | Content                                           |
| -------------------------- | ------------------------------------------------- |
| `prediction-seal.json`     | Seal manifest with `manifest_digest`              |
| `prediction-receipts.json` | One receipt per golfer and held-out shaft         |
| `study-plant.json`         | Plant, club and flight model, which `score` reads |
| `study-setup.json`         | Conditions, fit settings and samples, for `score` |

Send `manifest_digest` to someone else before any held-out value is read. The
seal proves an order only to someone who had the digest beforehand.

If the command reports `blocked`, nothing was written and no number exists. The
`grip_driven_shaft` plant is blocked while audit finding `UD-L-19` is open. A
`manufactured` plant is test equipment and says nothing about a golfer.

### 6. Read the Held-Out Data

Only now turn the raw exports of the scored blocks into held-out records files.

### 7. Score

```bash
ud-sim predict study score --plan signed-plan.json \
  --data-manifest data-manifest.json --calibration cal-*.json \
  --seal study-seal --held-out held-*.json --out study-result \
  --exports raw-exports
```

The command checks the signatures, the seal and the receipts, makes the
predictions again and compares them bit for bit, and with `--exports` hashes the
raw files again. Run it with the same software on the same kind of machine as
`seal`. Only then does it log that the held-out files are being opened, and open
them. It writes `paired-study-scorecard.json` and `paired-study-report.md` into
`--out`, and records the reading in `prediction-unblinding-log.json` **in the seal
directory**. No flag overwrites or deletes that log.

Publish the report whether the study passes or fails.

## Scoring Again

| What happened                                       | Result                                  |
| --------------------------------------------------- | --------------------------------------- |
| Same seal and same held-out data                    | The first log entry and the same result |
| Changed held-out data                               | `exploratory`, cannot promote           |
| New seal (`seal --force`) after a reading           | `exploratory`, cannot promote           |
| Planned values missing, then a completed set scored | `exploratory`, cannot promote           |
| Unreadable held-out file, then a new seal           | `exploratory`, cannot promote           |
| Unreadable held-out file, repaired, same seal       | Scored; the report counts the failure   |

The log says that the files are being opened before they are, so a file that
cannot be parsed counts as opened.

## What the Refusals Mean

| Message                                        | Meaning                                                           |
| ---------------------------------------------- | ----------------------------------------------------------------- |
| `is not signed and pinned`                     | A draft. The owner signs it.                                      |
| `the body changed after signing`               | Edited after signing. Sign again.                                 |
| `is an agent` or `is a bot`                    | Only the repository owner signs.                                  |
| `does not pin the declared split plan`         | Do step 1.                                                        |
| `cites another pre-registration`               | Copy the current `preregistration_digest` into the plan.          |
| `is smaller than registered`                   | Too few units, clusters, repeat blocks or shots.                  |
| `is larger than 1000000 bytes`                 | Split the records over several files.                             |
| `records that are not calibration data`        | A held-out record was offered to the fit.                         |
| `missing without a registered exclusion`       | A planned value is neither present nor excluded.                  |
| `not bench evidence` or `bench records`        | A synthetic, missing or changed bench record.                     |
| `has the condition of`                         | A held-out shaft looks like a calibrated one to the model.        |
| `synthetic data is not evidence`               | Generated records cannot be scored on this rung.                  |
| `blocked: the calibration failed`              | No golfer could be fitted. Nothing was written.                   |
| `the manifest was sealed for another`          | An input of the seal changed after sealing; the message names it. |
| `not what the plant predicts`                  | Receipts edited and sealed again, or another machine or software. |
| `not in the prerequisite ledger`               | The plant id has no entry in the readiness ledger.                |
| `not measured in epoch`                        | A visit was relocated and the data manifest does not say so.      |
| `does not name as ambiguous`                   | Two records of one shot, not stated in the data manifest.         |
| `open data is not evidence`                    | An open data set contains no equipment change.                    |
| `the receipts are not exactly the sealed ones` | The receipts file was changed.                                    |
| `names an earlier unblinding`                  | The log was removed or replaced.                                  |
| `raw exports changed` or `cannot read export`  | An export differs from the data manifest or is missing.           |
| `exists; pass --force`                         | An output is already there.                                       |

## What the Owner Must Not Do

- Do not read held-out data, including a launch monitor screen summary of it,
  before sealing.
- Do not score again and report the better result. Report the first reading.
- Do not delete or move the unblinding log, and do not seal the same study into a
  second directory. The log is per directory, so a new directory hides the
  earlier reading from the software.
- Do not change bounds, conditions or the plant and seal again after a reading.
- Do not sign a plan or a pre-registration after seeing held-out data.
