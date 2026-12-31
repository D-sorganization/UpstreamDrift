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

| Document                        | Written by                    | From                                               |
| ------------------------------- | ----------------------------- | -------------------------------------------------- |
| Bench record, one per shaft     | `bench-sheet`, `bench-record` | A filled CSV and the raw data file                 |
| Study plan draft                | `plan-draft`                  | Arguments and the bench records                    |
| Pre-registration with the split | `pin-split`                   | The draft plan and a pilot, or ceilings with units |
| Signatures                      | The owner only                | `preregistration sign`, `plan-sign`                |
| Collection log and shot files   | `shot-files`                  | The signed plan                                    |
| Data manifest                   | `data-manifest`               | The filled log and the raw exports                 |
| Conditions                      | `conditions`                  | Bench records and the head properties              |
| Fit settings                    | `fit-settings`                | Arguments                                          |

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
- A number is written in plain digits: `45`, `45.0`, `+45`, `.5`, `5.` or `4.5e1`.
  Refused are a comma, a space, `1_000`, `nan`, `inf`, hexadecimal numbers and digits
  that are not the ASCII digits 0 to 9. The same holds for numbers given as options.
- A spreadsheet writes a CSV with the digits it shows. Show enough of them. A feature
  in coarse steps can be blocked at the seal although it is honest. A downswing time in
  steps of 10 ms with a shot-to-shot standard deviation of 5 to 8 ms was blocked in no
  simulated study with 432 calibration shots per golfer, but in up to 12 % with 36; in
  steps of 1 ms in none. A standard deviation of a quarter of the step is blocked every
  time, unless a shaft moves the feature
  ([rates](noise_ceiling_costs.md#how-often-coarse-steps-block-an-honest-study)).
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

### 3. Pin the Split and Decide the Noise Ceilings (Before Signing)

With a pilot, which is the recommended way:

```bash
ud-sim predict study pin-split --plan first-draft.json \
  --pilot-plan pilot-plan.json --pilot-data-manifest pilot-manifest.json \
  --pilot-calibration pilot-calibration.csv --ceiling-factor FACTOR \
  --out prereg.json
```

Or by hand, with one ceiling for **every** scored quantity:

```bash
ud-sim predict study pin-split --plan first-draft.json \
  --max-noise-sd club_speed=SDmph --max-noise-sd ball_speed=SDm/s \
  --max-noise-sd back_spin=SDrpm --out prereg.json
```

[Noise Ceilings](#noise-ceilings) says how to choose the factor or each `SD`. **Look at
the noise of the study's own calibration data only after signing.** A typed
ceiling carries its unit without a space, for example `back_spin=143rpm` or
`back_spin=15rad/s`. Accepted are m/s and mph for speeds, rad and deg for angles, rad/s
and rpm for spins, m and yd for distances. The command converts the number to the
registered unit, which comes first in each pair. It refuses a number without a unit and
a unit of another quantity. One command takes one of the two ways. The committed
draft holds none, and signing is refused until all are entered. That holds for the
open-data rung too, because one document serves all rungs. `plan-status` and
`preregistration status` list the open ones. To add ceilings later, run the command
on its own output with `--preregistration`.

The command prints every ceiling, and so do `plan-status`, `preregistration status` and
`preregistration sign`:

```text
noise ceiling back_spin: 80 rad/s (763.9 rpm), 8.4 % of the width of its plausible range, 50 to 1000 rad/s
```

**Compare each line with your measurement before signing.** This line shows a mistake:
a pilot with a noise of 64 rpm and a factor of 1.25 gives 80 rpm, which is 8.4 rad/s,
but `80rad/s` was typed.

Also read the ranges in `plausible_ranges` and `kinematic_regression.feature_ranges`.
A value outside its range is refused wherever it is entered, and after sealing it
cannot be excluded any more, so a range must hold everything this golfer can do. The
draft is meant for an adult golfer with a driver or an iron. It does not cover a
long-drive competitor or a high-spin wedge shot (back spin above 1000 rad/s, which is
9549 rpm). Make a range wider or narrower before signing or not at all.

The command writes an unsigned copy of the pre-registration with the split digest of
the plan. The split depends only on the golfer ids, shaft ids and shaft roles. The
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

Give a real reason for every exclusion. The report shows, for each visit of each
repeat block, how many shots were left out.

### 9. Check the Rows, Then Write the Data Manifest

**Before the manifest is written, a second person compares every row of the collection
log with the notes of the session:** block, shaft, visit, shot number and exclusions,
and the names of the raw exports. Nobody opens an export of a scored block for this.
The same person compares every filled row, shot id by shot id, with the log and the
export: the calibration rows before sealing (step 10), the held-out rows after sealing
and before scoring (step 11).

The software cannot do this. Values given to the wrong shot, visit, shaft or block
that lie in their normal range look like any others. If the kinematics are misplaced,
the regression has nothing to explain and is no longer a rival. In six simulated
studies the golfer's hand speed explained the whole change, so that no model can beat
the regression. A perfect model passed in none of them with the correct file, and in
all six with the held-out kinematics moved by one visit. The only sign is the sentence
on the regression in the report.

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

Every value must lie in its registered plausible range. One that does not is refused
with the file, row, value and range: correct the entry, or, if the shot has a recorded
reason, exclude it in the collection log and write the data manifest again. Warm-up
rows are not judged.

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

It also adds an entry to `prediction-unblinding-log.json` there, with the ceilings and
features it used. If a quantity is blocked at the seal, the entry is written before the
noise is shown, so it stays when the command then stops with an error or is interrupted.
A completed seal adds an entry of its own, which `score` needs. If the entry cannot be
written, the command fails and does not show the noise.

The manifest also holds the fitted kinematic regression of every quantity and the
versions of Python, NumPy and SciPy. The regression baseline of each scored unit is
computed from that regression; nobody can state it.

The command also prints the null change of every repeat block with the shots
each visit lost, also when it is blocked by a noise ceiling. **Read that table before
you go on.** One null change far above the others is most often a typing slip.

Beside each ceiling it prints the noise of this study's repeat blocks, for example
`back_spin: noise 6.7 rad/s (64 rpm), ceiling 80 rad/s (763.9 rpm), 11.9 times the noise`.
`CHECK THIS CEILING` marks one of more than 3 times the noise. This is a warning and
stops nothing. If the ceiling is a mistake, do not read any held-out value: repeat steps
3 to 5 with the right ceiling, write the data manifest again (step 9) and seal again
with `--force`, into the same directory. The study stays confirmatory, because no
held-out value was read. The scorecard and the report then say what was changed after
the noise had been seen. **If a ceiling was raised, take it that it bounded nothing**:
whoever raised it knew the noise that it had to admit
(`test_sealed_rules.py::test_a_ceiling_raised_after_a_seal_is_said`).

Only ceilings, scored quantities and registered features are named one by one. For any
other changed value, such as a plausible range, a feature range, the basis of the
ceilings or `max_feature_distance`, the report only says that the pre-registration was
replaced, and gives the digest of the earlier one. Compare the two documents, which their
digests identify. The list (`rule_changes`) covers the pre-registration only. Exclusions
that were added before sealing again are not in it: they are in the data manifest, whose
digest the seal carries.

A quantity is blocked here, by name, if a registered feature does not vary in the
calibration data, or has no usable spread for one golfer because one value fills most
of the golfer's calibration shots. Look for a copied cell, or for an export with too
few digits. Such a report has cost nothing, because no held-out value has been read.
Correct the file and seal again. If the feature is honest but coarse, record it more
finely, or remove it from `kinematic_regression` of the pre-registration (its name, unit
and range), then repeat steps 4, 5 and 9 and seal again with `--force`. The report names
the feature that was removed.

Send `manifest_digest` to someone else before any held-out value is read. The
seal proves an order only to someone who had the digest beforehand.

If the command reports `blocked`, no seal was written and no prediction exists. At most
the log entry was added.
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

A refused cell in the held-out file counts as a failed opening. What to do depends on
the raw export:

- **The entry differs from the export.** Correct the cell and score again under the
  same seal. The result stays confirmatory, and the report counts the failure.
- **The entry agrees with the export and is outside its plausible range.** The value
  was really measured. The data manifest is sealed, so it can be neither entered nor
  excluded, and the study gives no confirmatory result. Do not change the value.

Publish the report whether the study passes or fails.

The command checks **both visits of every scored pair** in the held-out file: the visit
with the held-out shaft and the reference visit of the same block. Take the mean of
each kinematic feature that the regression uses, over the scored shots of a visit. If it
lies further from the golfer's calibration mean than `max_feature_distance` standard
deviations of the golfer's calibration shots, for either visit, the pair has no
regression baseline. The standard deviation and mean leave out wild calibration shots,
those more than 5 robust standard deviations from the median of their shaft, so one
of them cannot widen the limit. That also holds for a feature in coarse steps, as long
as the wild shots are fewer than one in ten. The quantity is then
**blocked**: the report names the block, the shaft and the feature and gives no number.
Check the unit and the export of the visit it names first; a corrected file is a new
reading, and `exploratory`.

The report judges the regression in words, by a fixed rule. One minus its squared
error over that of no change, on the scored pairs, is the share it explains. Below 10 %
it counts as nothing, and beating it means no more than beating no change. This is
information and not a gate. It can be true of the golfer, or show misplaced rows. A
registered feature that has one single value over both visits of each scored pair of a
golfer blocks the quantity instead, by name. That finds one value copied down the
column, also if a shot that is not scored differs, and a block mean copied into every
row of its block. It does not find a mean copied per shaft, a copy that spares one
pair, or a visit pasted into the other visit of its block. Equal means of shots that
vary are no sign of a copy: in coarse steps they happen by chance
(`test_coarse_feature_rates.py`).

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

## Noise Ceilings

The accuracy limit and the admitted interval width are multiples of the noise that the
study's own repeat blocks show. A slip that makes this noise larger therefore makes
every limit looser: before the ceilings and ranges, one shot entered as 0 made the
noise of club speed 6.2 times too large, and a model that predicts 1.6 times the true
change was validated. `paired_study.max_noise_sd` bounds the noise. It is the largest
admitted **standard deviation of a null change**, in SI units, per quantity. Above it
the quantity is blocked, and the message names the estimate and the ceiling.

### How to Get the Number

Decide before signing, from data that are not part of the study:

- **Pilot repeat blocks (recommended).** Collect repeat blocks with the same golfers,
  instruments and number of scored shots, under another study id. Give the pilot a plan,
  a data manifest and a calibration file like a study; drafts suffice. `pin-split` with
  the four pilot options (step 3) computes the noise of every quantity, multiplies it by
  your factor and writes the ceilings, so that nobody types a number or converts a unit.
  The factor must lie between 1 and 3; [Choosing the Factor](#choosing-the-factor) says
  what it costs. The document records the factor, the noise and the digest of the pilot
  records, and it is refused if a ceiling is not their product. A pilot that has the study id of the study, or
  another reference shaft or bench record of it, or other golfers, instruments or shot
  counts, is refused. So is one that lost so many repeat blocks that fewer than the
  registered minimum or share of them gave a null change. `seal` refuses the pilot
  records as calibration data; it knows them only if they are unchanged.

  This prints the noise with the table of null changes and the same digest, and writes
  nothing. Look at that table first, because a slip in the pilot raises every ceiling
  that is computed from it:

  ```bash
  ud-sim predict study noise-floor --plan pilot-plan.json \
    --data-manifest pilot-manifest.json --calibration pilot-calibration.csv
  ```

  A plan needs the registered minimum of repeat blocks. For a smaller pilot, take the
  difference between the means of the two reference visits of each block; the noise is
  the root of the mean squared difference. Enter the ceilings by hand.

- **Stated repeatability, by hand.** With a shot-to-shot standard deviation `s` and `n`
  scored shots per visit the noise is `s * sqrt(2 / n)`, 0.447 `s` for 10 shots. `s`
  holds the golfer's own spread too, which is often the larger part. A ceiling from the
  instrument alone is too low and blocks an honest study.

Multiply the noise by a margin, as below. Do not reuse pilot blocks in the study. The
document says which ceilings were entered by hand. Entering one by hand after a pilot
turns all of them into ceilings entered by hand.

### Choosing the Factor

A pilot knows the noise only roughly: with 12 repeat blocks its estimate lies between
0.61 and 1.39 times the true noise in 95 % of pilots, with 24 between 0.72 and 1.28. The
study's own estimate scatters in the same way. So a small factor blocks honest studies.
Share of honest studies in which at least one of seven quantities is blocked:

| Repeat Blocks in Pilot and Study | Factor 1.5 | Factor That Blocks Few | Ceiling over the True Noise Then | What It Stops                        |
| -------------------------------- | ---------- | ---------------------- | -------------------------------- | ------------------------------------ |
| 12 and 12                        | 47.2 %     | 2.5: 1.2 %             | 1.5 to 3.5                       | Gross errors only                    |
| 24 and 24                        | 17.0 %     | 1.75: 2.8 %            | 1.3 to 2.2                       | Gross errors, and some smaller slips |

With 12 repeat blocks no factor both admits honest studies and stops a noise that is
twice too large. **More repeat blocks in the pilot and the study help; a smaller factor
does not.**

[What noise ceilings and the feature check cost](noise_ceiling_costs.md) has the full
tables. Use the right one:

- **A factor on a pilot, or a number typed from the noise of a pilot**: the table
  [What a Pilot Factor Costs](noise_ceiling_costs.md#what-a-pilot-factor-costs).
- **A ceiling that is a known multiple of the true noise**, such as one from many
  earlier shots: the table
  [What a Known Multiple Costs](noise_ceiling_costs.md#what-a-known-multiple-costs). There
  1.5 times blocks one of seven in 5.3 % of studies with 12 repeat blocks. That number
  does not hold for a factor on a pilot.

The numbers are from `test_pilot_ceiling_costs.py` and
`test_documented_noise_ceiling_evidence.py`.

### What the Checks of a Ceiling Find

| Mistake                                          | What Happens                                                      |
| ------------------------------------------------ | ----------------------------------------------------------------- |
| At least as wide as the plausible range          | Refused by `pin-split` and at signing; it could never be exceeded |
| A number typed without a unit                    | Refused; the message names both accepted units                    |
| A unit of another quantity, such as rpm for m/s  | Refused by name                                                   |
| rpm, deg, mph or yd typed with that unit         | No mistake: converted, and shown in both units                    |
| A number typed with the wrong one of the two     | Refused only if as wide as the range; else shown in both units    |
| Written into the JSON by hand in the wrong unit  | The same: shown, not converted                                    |
| More than 3 times the noise of the study         | Warning by `seal`, which goes on                                  |
| 2.2 times too large (an mph number as m/s)       | **Not found.** Only the printed lines show it                     |
| A ceiling computed from a pilot, in any quantity | No unit to mistake; a slip in the pilot data still counts         |

A ceiling for back spin of 1.5 times the noise, typed as `96.1rpm`, blocks like the same
ceiling in rad/s
(`test_predict_study_ceilings.py::test_a_ceiling_typed_in_rpm_with_its_unit_blocks_like_the_right_number`).
If the rpm number is registered as rad/s, it is 10 % of the width of the range. It is
shown at every step and refused at none, and a study with one wrong back spin value
inside its range then validates a model that is off by 2 standard deviations. The
ceiling computed from a pilot blocks the same study
(`test_noise_ceiling_basis.py::test_forged_measured_provenance_with_a_ceiling_in_rpm_is_still_validated`).

False reasons for exclusions can inflate the noise as well. Leaving out the two spare
shots of every visit by their values loses no block and makes the noise 2.04 times too
large. A ceiling of 1.25 or 1.5 times the true noise blocks every such study, one of 2
times blocks 57.0 % with 12 repeat blocks and 62.2 % with 24.

### What Remains Undetected

- A wrong value inside its range that leaves the noise below the ceiling.
- A ceiling that is a few times too large; see above.
- One wrong kinematic value inside its range in the calibration file. It can flatten the
  regression, which is then easier to beat. The sentence on the regression in the report
  is the only sign.
- Held-out kinematics that were copied but do not hold one single value over both visits
  of each scored pair: a mean copied per shaft; any visit pasted into another, into the
  other visit of its block or into every visit of the file, also with its rows shifted; a
  block mean with one differing shot in each block; one value everywhere except in one
  scored shot. In simulated studies with a pasted visit or a nearly complete copy of a
  feature that truly followed the club speed, the report said that the regression
  explains less than 10 % of the club speed changes. That sentence is the sign to look
  for.
- Wild feature values in one in ten calibration shots or more. They can widen the range
  limit of the held-out visits: with 60 of 432 shots wild, the spread of a feature that
  follows the shaft went from 4.7 ms to 224 ms
  (`test_coarse_feature_rates.py::test_wild_shots_from_one_in_ten_on_widen_the_spread`).
- In the calibration file: block means copied into the rows; and one cell copied within
  each shaft, a different one per shaft, into more than nine of ten rows. The last looks
  like an honest feature that follows the shaft and hardly varies from shot to shot.
- That someone looked at the noise of the calibration data before the first seal and
  then chose the ceiling. `noise-floor` writes nothing, and the software cannot know.
  The same holds for a first attempt that was sealed in another directory.
- A zero for a launch angle, face angle or launch direction, because zero is a real
  angle. An angle in degrees near zero is not found either.
- Yards entered as metres. Miles per hour entered as metres per second below about
  27 m/s of club speed, 40 m/s of ball speed or 6.3 m/s of hand speed.
- Values given to the wrong shot, visit, shaft or block, and false reasons for
  exclusions that leave the noise below the ceiling.

## Repeat Blocks

A repeat block is a calibration block whose `shaft_sequence` names the reference
shaft twice. The change between the two visits is truly zero, so it shows the noise
of a measured change. Each repeat block with enough valid shots in both visits,
measured by the same instrument in one epoch, gives one degree of freedom, and the
pre-registration states how many are needed (12 in the draft). `seal` refuses a
study with fewer, so plan spare repeat blocks: one lost visit in a study that has
exactly the minimum stops it. `plan-draft` prints how many may be lost, which the
minimum and the share below both limit: 0 of 12, 3 of 15, 4 of 24 and 7 of 36.

The pre-registration also states which share of the **planned** repeat blocks must give
a null change (0.8 in the draft). With fewer the quantity is blocked, and if that holds
for every quantity, `seal` stops. The report lists every repeat block that gave none,
with the recorded reason, and the null change and excluded shots of all of them. The
null changes of a blocked quantity are not shown there; `seal` printed them. Exclude a
shot for the status of the instrument only: the software cannot check why it was
excluded.

## Conditions and Bench Records

`seal` compares every condition with the bench record of its shaft:

| Parameter               | Must agree with                                                                      | Within  |
| ----------------------- | ------------------------------------------------------------------------------------ | ------- |
| `club_length_m`         | Measured length                                                                      | 1 %     |
| `shaft_mass_kg`         | Measured mass (`grip_driven_shaft`: mass per length of the modelled span)            | 10 %    |
| `shaft_stiffness_scale` | Stiffness from the clamped frequency, relative to the reference shaft or to the club | 10.25 % |

The stiffness limit is the 5 percent frequency tolerance of the bench record,
squared, because stiffness goes with the frequency squared.

A bench record with a value that no golf shaft has is refused, because another unit is
the likely reason: length 0.5 to 1.5 m, mass 0.02 to 0.25 kg, clamped frequency 0.5 to
20 Hz, tip mass 0.005 to 1 kg, bending and torsional stiffness 0.05 to 200 N m².

Head mass and loft are not on a shaft bench record and are not compared, although
the plan has one head. Any other parameter is refused.

## Scoring Again

| What happened                                       | Result                                  |
| --------------------------------------------------- | --------------------------------------- |
| Same seal and same held-out data                    | The first log entry and the same result |
| Changed held-out data                               | `exploratory`, cannot promote           |
| New seal (`seal --force`) after a reading           | `exploratory`, cannot promote           |
| New seal with other rules before any reading        | Confirmatory; the report names them     |
| Planned values missing, then a completed set scored | `exploratory`, cannot promote           |
| Unreadable held-out file, then a new seal           | `exploratory`, cannot promote           |
| Unreadable held-out file, repaired, same seal       | Scored; the report counts the failure   |

The log says that the files are being opened before they are, so a file that
cannot be parsed counts as opened.

## What the Refusals Mean

| Message                                        | Meaning                                                             |
| ---------------------------------------------- | ------------------------------------------------------------------- |
| `is not signed and pinned`                     | A draft. The owner signs it.                                        |
| `the body changed after signing`               | Edited after signing. Sign again.                                   |
| `is not a full name`                           | Write at least two words of letters; drop digits and symbols.       |
| `holds the title`                              | Drop the title.                                                     |
| `not plain Latin`                              | Write the name in plain Latin letters.                              |
| `names software or a role`                     | Only the repository owner signs, under their own name.              |
| `name of an AI product`                        | Only the owner signs; use an initial for a listed given name.       |
| `is a placeholder or no person`                | Write your own full name.                                           |
| `does not pin the declared split plan`         | Do step 3.                                                          |
| `decide every noise ceiling before signing`    | A ceiling is `null`. Do step 3.                                     |
| `can never be exceeded`                        | A ceiling as wide as the plausible range. Check its unit.           |
| `not part of the study`                        | The pilot has the study id of the study. Use its own.               |
| `too few repeat blocks for a noise ceiling`    | The pilot lost repeat blocks. Collect more of them.                 |
| `a study needs data of its own`                | The pilot records were given as the study's calibration data.       |
| `is not QUANTITY=NUMBER with a unit`           | A typed ceiling needs its number and unit, such as `143rpm`.        |
| `not a mixture`                                | Give the four pilot options, or `--max-noise-sd`.                   |
| `outside the registered plausible range`       | See step 10 for a calibration value, step 11 for a held-out value.  |
| `is above the registered ceiling`              | The noise is too large; look for a slip in the table `seal` prints. |
| `does not vary from shot to shot`              | A calibration column holds one value. Check the export.             |
| `has one value in most calibration shots`      | A copied cell, or a column with too few digits.                     |
| `one single value over both visits`            | A copied value or block mean in the held-out file.                  |
| `which no golf shaft does`                     | A bench value in another unit. Convert it.                          |
| `unknown column`                               | A renamed column, or another file. The name is not repeated.        |
| `was removed or replaced`                      | Someone deleted the lock of a running command; see below.           |
| `cites another pre-registration`               | Copy the current `preregistration_digest` into the plan.            |
| `is smaller than registered`                   | Too few units, clusters, repeat blocks or shots.                    |
| `null changes` or `no repeat block has two`    | Too many repeat blocks lost shots. Collect more before sealing.     |
| `may be hit twice`                             | Only the reference shaft, only in a calibration block.              |
| `is retired on the paired rung`                | The document names the earlier noise rule.                          |
| `disagree with their bench record`             | A condition does not describe the shaft that was measured.          |
| `the software rung is`                         | The self-check failed. No shot was read; tell the maintainers.      |
| `can never support a physical claim`           | The manufactured plant cannot be used for a study.                  |
| `is larger than 1000000 bytes`                 | Split the records over several files.                               |
| `records that are not calibration data`        | A held-out record was offered to the fit.                           |
| `missing without a registered exclusion`       | A planned value is neither present nor excluded.                    |
| `not bench evidence` or `bench records`        | A synthetic, missing or changed bench record.                       |
| `has the condition of`                         | A held-out shaft looks like a calibrated one to the model.          |
| `synthetic data is not evidence`               | Generated records cannot be scored on this rung.                    |
| `the data manifest does not say so`            | A cell is `excluded` but the collection log did not exclude it.     |
| `is a held_out shot in a file read as`         | A held-out file was given as calibration data. Nothing was read.    |
| `is read as calibration data and holds shots`  | The same for a JSON document. No value was used.                    |
| `blocked: the calibration failed`              | No golfer could be fitted. Only the log entry was written.          |
| `the manifest was sealed for another`          | An input of the seal changed after sealing; the message names it.   |
| `not what the plant predicts`                  | Receipts edited and sealed again, or software that disagrees.       |
| `not what the calibration data give`           | The regression in the seal was edited and sealed again.             |
| `not in the prerequisite ledger`               | The plant id has no entry in the readiness ledger.                  |
| `not measured in epoch`                        | A visit was relocated and the data manifest does not say so.        |
| `does not name as ambiguous`                   | Two records of one shot, not stated in the data manifest.           |
| `open data is not evidence`                    | An open data set contains no equipment change.                      |
| `the receipts are not exactly the sealed ones` | The receipts file was changed.                                      |
| `not contain the entries that the manifest`    | The log was removed or replaced.                                    |
| `has no entry of this seal`                    | The same, or the seal lies in another directory than its log.       |
| `there is no prediction-unblinding-log.json`   | The same.                                                           |
| `other rules for this seal`, `other changes`   | The log was edited.                                                 |
| `kinematic features in another unit`           | The feature's unit is not the registered one. Convert the values.   |
| `standard deviations from the golfer's`        | A held-out visit lies outside the calibrated swings; see step 11.   |
| `share 0.8 of the planned repeat blocks`       | Too many repeat blocks gave no null change for this quantity.       |
| `design check of the golfer fits is looser`    | Fit settings beyond the registered limits.                          |
| `another scoring is changing the log`          | Another command is using the log, or one was stopped; see below.    |
| `no completed reading`                         | `verify` found nothing in the log that it could compute again.      |
| `repeated key`                                 | A JSON document gives one key twice.                                |
| `raw exports changed` or `cannot read export`  | An export differs from the data manifest or is missing.             |
| `exists; pass --force`                         | An output is already there.                                         |

## What the Owner Must Not Do

- Do not read held-out data, including a launch monitor screen summary of it,
  before sealing.
- Do not score again and report the better result. Report the first reading.
- Do not delete or move the unblinding log, and do not seal the same study into a
  second directory. The log is per directory, so a new directory hides the
  earlier reading from the software.
- Do not change bounds, conditions or the plant and seal again after a reading.
- Do not raise a ceiling because the noise turned out to be above it. Find the slip, or
  report the quantity as blocked.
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
one file and nothing else, and run the command again. If the other command still ran, it
stops without changing the log when it finds that its lock is gone. A moment between
that check and the writing remains, so do make sure.
