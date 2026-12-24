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

| Code | Meaning                                                                                                                                       |
| ---- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| 0    | Done. For `score`, the claim tier is `validated`. For `verify`, the scorecard is the same.                                                    |
| 1    | `plan-draft`: written, not yet verifiable. `plan-status`: not verified. `seal`: blocked. `score`: not validated. `verify`: another scorecard. |
| 2    | Refused input; nothing written. One line on standard error says why. Also an argument error.                                                  |

## What You Type and What the Commands Write

You give command-line arguments, measured numbers and facts from the collection
session. No JSON document is written by hand.

| Document                        | Written by                    | From                                  |
| ------------------------------- | ----------------------------- | ------------------------------------- |
| Bench record, one per shaft     | `bench-sheet`, `bench-record` | A filled CSV and the raw data file    |
| Study plan draft                | `plan-draft`                  | Arguments and the bench records       |
| Pre-registration with the split | `pin-split`                   | The draft plan                        |
| Signatures                      | The owner only                | `preregistration sign`, `plan-sign`   |
| Collection log and shot files   | `shot-files`                  | The signed plan                       |
| Data manifest                   | `data-manifest`               | The filled log and the raw exports    |
| Conditions                      | `conditions`                  | Bench records and the head properties |
| Fit settings                    | `fit-settings`                | Arguments                             |

All are `ud-sim predict study` commands except `preregistration sign`. Each JSON
file is at most 1,000,000 bytes and each CSV file at most 5,000,000 bytes.

The **fill-in file is the interchange format**. There is no importer for a
TrackMan, Foresight, FlightScope or capture export: values are copied into the
CSV. An importer for a specific instrument is future work that needs real exports
of that instrument.

## Rules for a Fill-In File

- Keep it a comma-separated UTF-8 CSV ("CSV UTF-8" in a spreadsheet), with a
  decimal point.
- Do not change the column names or the columns a command filled in. Columns may
  be moved; none may be added, removed or renamed.
- The unit is in the column name. For the kinematic features it is the unit the
  pre-registration states. Convert before typing: degrees times
  `0.0174532925199` gives rad, rpm times `0.104719755120` gives rad/s, mph times
  `0.44704` gives m/s.
- A spreadsheet writes a CSV with the digits it shows. Show enough of them.
- Any refusal names the file, the row and the column. Nothing is guessed.

## Sequence

Work in one folder outside the repository. The golfer and shaft ids below are
examples.
The commands are written for a Bash shell. PowerShell does not expand `bench-S*.json`;
name each file there, and continue a line with a backtick instead of `\`.

### 1. Make the Bench Records

For each shaft, once:

```bash
ud-sim predict study bench-sheet --shaft-id S1 --stations 5 --out bench-S1.csv
# fill in the value column; see the bench record guide
ud-sim predict study bench-record --sheet bench-S1.csv \
  --raw-data raw-bench-S1.csv --out bench-S1.json
```

`--torsion-stations` is for torsion measured at stations; without it the sheet
asks for one value over a gauge length. The command hashes the raw data file. See
the [bench record guide](shaft_bench_record.md) for what to measure.

### 2. Draft the Plan

```bash
ud-sim predict study plan-draft --study-id shaft-2027 --golfer G1 \
  --head-id head-1 --reference-shaft S1 --calibration-shaft S2 \
  --held-out-shaft S3 S4 --scored-blocks 14 --calibration-blocks 2 \
  --repeat-blocks 15 --scored-shots 10 --spare-shots 2 --warm-up-shots 1 \
  --instrument-id monitor --epoch-id day-1 --derived carry_distance \
  --seed 20270105 --bench bench-S*.json --out first-draft.json
```

Block counts are per golfer. `--derived` lists the quantities the instrument
computes rather than observes, or `none`. A derived quantity is never scored, so
promotion is then impossible unless it is removed from the pre-registration
before signing. The same arguments give the same plan.

The command prints the visits and shots per golfer, the run order, the repeat
blocks and the degrees of freedom they give against the registered minimum.
**Check these against the lab schedule.** It refuses a design below a registered
minimum or with too few calibration shots. It exits with 1 here, because the
pre-registration does not yet pin the split.

What the command takes from the protocol beyond what the software checks:

- Calibration blocks come first. Repeat blocks are spread evenly among the scored
  blocks. The protocol asks to spread them over the session and also lists them
  with the calibration blocks collected first; `--repeat-placement first` gives
  the second reading. **The owner chooses before signing.**
- The visit orders reference-reference-other, other-reference-reference and
  reference-other-reference are used equally often, so the study's repeat blocks
  must be a multiple of 3. Without `--calibration-shaft` a repeat block is two
  visits to the reference shaft only, and these orders cannot be used.

The summary ends with advice, which refuses nothing. For example, a repeat block
that is the only one of its golfer in its epoch still gives its degree of freedom,
but the published between-block diagnostic cannot use it.

`--epoch-id` takes one id for the whole study, or the same number of ids for each
golfer, which become consecutive runs of that golfer's blocks. A plan of several
golfers needs a pre-registration with subjects as clusters.

### 3. Pin the Split (Before Signing)

```bash
ud-sim predict study pin-split --plan first-draft.json --out prereg.json
```

It writes an unsigned copy of the pre-registration with the split digest of the
plan. The split depends only on the golfer ids, shaft ids and shaft roles. The
command never writes the committed document and refuses a signed one. To keep the
committed document as the one of record, replace it with this copy in a commit of
your own before signing, and leave out `--preregistration` below.

### 4. Sign the Pre-Registration (Owner Only)

See [what only the owner can do](README.md#what-only-the-owner-can-do). For the
copy:

```bash
ud-sim predict preregistration sign --path prereg.json \
  --signed-by "<your full name>" --signed-on YYYY-MM-DD --out signed-prereg.json
```

### 5. Draft Again and Sign the Plan (Owner Only)

Run the `plan-draft` command of step 2 again, adding
`--preregistration signed-prereg.json` and `--out plan.json`. The draft now cites
the signed document and the command exits with 0. Then:

```bash
ud-sim predict study plan-sign --plan plan.json \
  --preregistration signed-prereg.json \
  --signed-by "<your full name>" --signed-on YYYY-MM-DD --out signed-plan.json
```

`plan-status` shows the state and the digests of a plan at any time and writes
nothing. A plan that changes after signing has to be signed again.

### 6. Write the Fill-In Files

```bash
ud-sim predict study shot-files --plan signed-plan.json \
  --preregistration signed-prereg.json --dataset-id shaft-2027 \
  --rights-status "participant consent 2027-01" --out sheets
```

It writes three files without data, and never overwrites one:

| File                    | Filled                 | Content                                   |
| ----------------------- | ---------------------- | ----------------------------------------- |
| `collection-log.csv`    | During collection      | Epoch, instrument and exclusions per shot |
| `calibration-shots.csv` | After collection       | Measured values of the calibration blocks |
| `held-out-shots.csv`    | **Only after sealing** | Measured values of the scored blocks      |

Each has one row per planned shot, in the order the shots are hit.

### 7. Write the Conditions and Fit Settings

Both are choices about the model, so make them before any data exists.

```bash
ud-sim predict study conditions --plan signed-plan.json --bench bench-S*.json \
  --plant grip_driven_shaft --club driver --out conditions.json
ud-sim predict study fit-settings --plant grip_driven_shaft \
  --parameter stiffness_calibration_factor=1.0,0.5,1.5 \
  --parameter damping_scale=1.0,0.5,2.0 \
  --parameter impact_time_offset_s=0.0,-0.01,0.01 --out fit.json
```

The numbers above only show the form; they are not recommended values.
`fit-settings` names the parameters a plant fits if you give others. `conditions`
takes length, mass and stiffness from the bench records by the rules in
[conditions and bench records](#conditions-and-bench-records). A plant with head
parameters also needs `--head-mass-kg` and `--static-loft-rad`.

### 8. Collect the Data

Follow the protocol's session procedure for **all** blocks, in the run order of
step 2. A shot id is `<block>/<shaft>/<index>`; the index counts all shots with
that shaft in that block from 000, warm-up included, and runs on in a second
visit. Warm-up shots are dropped at every visit; their rows may stay blank.

Fill `collection-log.csv` as you go. Decide every entry from instrument status
and capture gates only, never from a measured value:

| Column               | Enter                                                                                                     |
| -------------------- | --------------------------------------------------------------------------------------------------------- |
| `excluded_rule`      | `unregistered_shot` (also a shot not hit) or `capture_not_admitted`, else blank                           |
| `missing_quantities` | Quantities the instrument did not report, separated by `;`, for example `back_spin;carry_distance`        |
| `ambiguous`          | `yes` if more than one record claims the shot (scored blocks only)                                        |
| `epoch_id`           | Already filled. Change it, in **every** row of the visit, if a scored visit was measured in another epoch |
| `instrument_id`      | The same, if another instrument was used                                                                  |

A calibration visit cannot be relocated: the software refuses it. Keep every raw
export, unchanged, in one folder such as `raw-exports`.

### 9. Write the Data Manifest

```bash
ud-sim predict study data-manifest --plan signed-plan.json \
  --preregistration signed-prereg.json \
  --collection-log sheets/collection-log.csv --exports raw-exports \
  --out data-manifest.json
```

It hashes every file in the folder without parsing it and writes the exclusions
and deviations of the log. **The log must be complete now**: the seal pins the
manifest, and `score` refuses a value that is missing without an exclusion.

### 10. Fill the Calibration File and Seal

In `calibration-shots.csv` give each row its `raw_export` file name, the measured
values and the registered kinematic features. **Do not read any held-out value.**

A value that does not exist is entered as `excluded`, and only where the
collection log said so. The marker and the data manifest must agree:

| Log entry              | Cells marked `excluded`                              |
| ---------------------- | ---------------------------------------------------- |
| `missing_quantities`   | Those quantities                                     |
| `unregistered_shot`    | Every quantity; features too if there was no capture |
| `capture_not_admitted` | Every quantity and every feature                     |

```bash
ud-sim predict study seal --plan signed-plan.json \
  --preregistration signed-prereg.json --data-manifest data-manifest.json \
  --calibration sheets/calibration-shots.csv --bench bench-S*.json \
  --conditions conditions.json --fit-settings fit.json \
  --plant grip_driven_shaft --out study-seal
```

`--calibration` and `--held-out` also take several files, and JSON records
documents if you have them from your own code. Such a document has the keys
`measurements`, `kinematics` (features by shot id) and `kinematic_units` (the unit of
every feature, for example `"peak_lead_hand_speed": "m/s"`). A unit other than the one
in `kinematic_regression.feature_units` of the pre-registration is refused by name.
`--club`, `--flight-model`, `--samples` and `--force` are optional. The command
takes no held-out file, and refuses one offered as calibration data, in either
format, before any value in it is used. It writes into `--out`:

| File                       | Content                                           |
| -------------------------- | ------------------------------------------------- |
| `prediction-seal.json`     | Seal manifest with `manifest_digest`              |
| `prediction-receipts.json` | One receipt per golfer and held-out shaft         |
| `study-plant.json`         | Plant, club and flight model, which `score` reads |
| `study-setup.json`         | Conditions, fit settings and samples, for `score` |

The manifest also holds the fitted kinematic regression of every quantity and the
versions of Python, NumPy and SciPy. The regression baseline of each scored unit is
computed from that regression; nobody can state it.

Send `manifest_digest` to someone else before any held-out value is read. The
seal proves an order only to someone who had the digest beforehand.

If the command reports `blocked`, nothing was written and no number exists.
**Today every plant is blocked.** The `grip_driven_shaft` plant is blocked while audit
finding `UD-L-19` is open, and with the Rust flight model also by `UD-A-10`. The
`manufactured` plant is test equipment and says nothing about a golfer, so the
readiness ledger refuses it for good. Findings are looked up by plant id and by the
model of every stage the plant names.

### 11. Fill the Held-Out File and Score

Only now open the raw exports of the scored blocks and fill
`held-out-shots.csv`, in the same way as step 10.

```bash
ud-sim predict study score --plan signed-plan.json \
  --preregistration signed-prereg.json --data-manifest data-manifest.json \
  --calibration sheets/calibration-shots.csv --seal study-seal \
  --held-out sheets/held-out-shots.csv --out study-result --exports raw-exports
```

The command checks the signatures, the seal and the receipts, makes the
predictions again and compares them, and with `--exports` hashes the raw files
again. A repeated prediction may differ from the sealed one by one ten-thousandth of
the width of its interval, which allows for another machine or library version. The
sealed numbers are the ones that are scored. The report names both versions if they
differ. Only then does it log that the held-out files are being opened, and open
them. It writes `paired-study-scorecard.json` and `paired-study-report.md` into
`--out`, and records the reading in `prediction-unblinding-log.json` **in the seal
directory**. No flag overwrites or deletes that log.

A refused cell in the held-out file counts as a failed opening. Correct the cell
and score again under the same seal; the report counts the failure.

Publish the report whether the study passes or fails.

The command checks **both visits of every scored pair** in the held-out file: the visit
with the held-out shaft and the reference visit of the same block. Take the mean of
each kinematic feature that the regression uses, over the scored shots of a visit. If it
lies further from the golfer's calibration mean than `max_feature_distance` standard
deviations of the golfer's calibration shots, for either visit, the pair has no
regression baseline. The quantity is then
**blocked**: the report names the block, the shaft and the feature and gives no number.
Check the unit and the export of the visit it names first; a corrected file is a new
reading, and `exploratory`.

### 12. Verify a Scorecard

Neither output file proves anything by itself, because anyone can write one. `verify`
computes the scorecard again from the study files and compares it with
`paired-study-scorecard.json`. It never reads `paired-study-report.md`: the report is a
rendering, so a report is only as good as the verified scorecard whose numbers it shows.

```bash
ud-sim predict study verify --plan signed-plan.json \
  --preregistration signed-prereg.json --data-manifest data-manifest.json \
  --calibration sheets/calibration-shots.csv --seal study-seal \
  --held-out sheets/held-out-shots.csv --exports raw-exports \
  --scorecard study-result/paired-study-scorecard.json
```

It writes nothing and is not a new reading: it refuses a seal or held-out data without
a completed reading in the log. It prints the recomputed verdict and tier, and names
every field in which the stored scorecard differs. Another version of Python, NumPy or
SciPy can change the last digit of a number.

## Repeat Blocks

A repeat block is a calibration block whose `shaft_sequence` names the reference
shaft twice. The change between the two visits is truly zero, so it shows the noise
of a measured change. Each repeat block with enough valid shots in both visits,
measured by the same instrument in one epoch, gives one degree of freedom, and the
pre-registration states how many are needed (12 in the draft). `seal` refuses a
study with fewer, so plan spare repeat blocks: one lost visit in a study that has
exactly the minimum stops it.

The pre-registration also states which share of the **planned** repeat blocks must give
a null change (0.8 in the draft). With fewer the quantity is blocked, and if that holds
for every quantity, `seal` stops. The report lists every repeat block that gave none,
with the recorded reason. Exclude a shot for the status of the instrument only: the
software cannot check why it was excluded.

## Conditions and Bench Records

`seal` compares every condition with the bench record of its shaft:

| Parameter               | Must agree with                                                                      | Within  |
| ----------------------- | ------------------------------------------------------------------------------------ | ------- |
| `club_length_m`         | Measured length                                                                      | 1 %     |
| `shaft_mass_kg`         | Measured mass (`grip_driven_shaft`: mass per length of the modelled span)            | 10 %    |
| `shaft_stiffness_scale` | Stiffness from the clamped frequency, relative to the reference shaft or to the club | 10.25 % |

The stiffness limit is the 5 percent frequency tolerance of the bench record,
squared, because stiffness goes with the frequency squared.

Head mass and loft are not on a shaft bench record and are not compared, although
the plan has one head. Any other parameter is refused.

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
| `is not a full name`                           | Write at least two words of letters; drop digits and symbols.     |
| `holds the title`                              | Drop the title.                                                   |
| `not plain Latin`                              | Write the name in plain Latin letters.                            |
| `names software or a role`                     | Only the repository owner signs, under their own name.            |
| `name of an AI product`                        | Only the owner signs; use an initial for a listed given name.     |
| `is a placeholder`                             | Write your own full name.                                         |
| `does not pin the declared split plan`         | Do step 1.                                                        |
| `cites another pre-registration`               | Copy the current `preregistration_digest` into the plan.          |
| `is smaller than registered`                   | Too few units, clusters, repeat blocks or shots.                  |
| `null changes` or `no repeat block has two`    | Too many repeat blocks lost shots. Collect more before sealing.   |
| `may be hit twice`                             | Only the reference shaft, only in a calibration block.            |
| `is retired on the paired rung`                | The document names the earlier noise rule.                        |
| `disagree with their bench record`             | A condition does not describe the shaft that was measured.        |
| `can never support a physical claim`           | The manufactured plant cannot be used for a study.                |
| `is larger than 1000000 bytes`                 | Split the records over several files.                             |
| `records that are not calibration data`        | A held-out record was offered to the fit.                         |
| `missing without a registered exclusion`       | A planned value is neither present nor excluded.                  |
| `not bench evidence` or `bench records`        | A synthetic, missing or changed bench record.                     |
| `has the condition of`                         | A held-out shaft looks like a calibrated one to the model.        |
| `synthetic data is not evidence`               | Generated records cannot be scored on this rung.                  |
| `the data manifest does not say so`            | A cell is `excluded` but the collection log did not exclude it.   |
| `is a held_out shot in a file read as`         | A held-out file was given as calibration data. Nothing was read.  |
| `is read as calibration data and holds shots`  | The same for a JSON document. No value was used.                  |
| `blocked: the calibration failed`              | No golfer could be fitted. Nothing was written.                   |
| `the manifest was sealed for another`          | An input of the seal changed after sealing; the message names it. |
| `not what the plant predicts`                  | Receipts edited and sealed again, or software that disagrees.     |
| `not what the calibration data give`           | The regression in the seal was edited and sealed again.           |
| `not in the prerequisite ledger`               | The plant id has no entry in the readiness ledger.                |
| `not measured in epoch`                        | A visit was relocated and the data manifest does not say so.      |
| `does not name as ambiguous`                   | Two records of one shot, not stated in the data manifest.         |
| `open data is not evidence`                    | An open data set contains no equipment change.                    |
| `the receipts are not exactly the sealed ones` | The receipts file was changed.                                    |
| `names an earlier unblinding`                  | The log was removed or replaced.                                  |
| `kinematic features in another unit`           | The feature's unit is not the registered one. Convert the values. |
| `standard deviations from the golfer's`        | A held-out visit lies outside the calibrated swings; see step 11. |
| `share 0.8 of the planned repeat blocks`       | Too many repeat blocks gave no null change for this quantity.     |
| `design check of the golfer fits is looser`    | Fit settings beyond the registered limits.                        |
| `another scoring is changing the log`          | Another command is using the log, or one was stopped; see below.  |
| `no completed reading`                         | `verify` found nothing in the log that it could compute again.    |
| `repeated key`                                 | A JSON document gives one key twice.                              |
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
- Do not enter outcomes or kinematics that were not measured. Records that were
  invented consistently, with their exports, look like measured ones to the software.
- Do not name a model in a plant's stages that the plant does not run. The ledger can
  only judge the models that are named.
- Do not score with altered software. Code in the same process can replace any check, so
  a tier is only as good as the process that computed it. Others check it with `verify`
  on their own installation.

If a command was stopped while it wrote the log, a file `*.lock` stays beside the log
and the next command names it. Make sure that no other command is running, delete that
one file and nothing else, and run the command again.
