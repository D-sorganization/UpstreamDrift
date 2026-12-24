# Paired Shaft Study: Collection Protocol (DV-17187)

**Status: a protocol awaiting owner approval. It does not authorise collection by
itself.** No data has been collected. The deferred record is
[DV-17187](../development/planning/DV-17187.md) (issue #17187).

## Purpose and Question

For one golfer hitting one head, how much do measured outcomes change when the
shaft is changed, and does the prediction made beforehand match that change within
the pre-registered rules?

The prediction assumes the hands move the same way with every shaft. Whether that
holds is part of what the measurement tests.

## Before Anything Is Collected

All of these are required:

1. Owner approval, participant consent and a named operator.
2. A measured shaft bench record for every shaft (DV-17186; see the
   [bench record guide](shaft_bench_record.md)).
3. A pre-registration signed by the repository owner, with the split digest of the
   study plan and a noise ceiling for every quantity entered before signing
   (`ud-sim predict study pin-split`). See
   [the user guide](README.md#what-only-the-owner-can-do).
4. A study plan signed by the owner that carries the body digest of that signed
   pre-registration. It fixes the shafts and their bench record digests, the
   instruments, the instrument epochs, the blocks, the shot and warm-up counts and
   the seed of the block order.
5. The conditions of every shaft (`conditions`, from the bench records) and the fit
   settings (`fit-settings`), written before any data exists because both are choices
   about the model.
6. Resolution of the audit findings on the prediction path. While `UD-L-19` is
   open, the physics plant returns no numbers.

**Today no plant can be sealed for a study.** The physics plant is blocked by
`UD-L-19`, and the manufactured plant is test equipment that the readiness ledger
refuses for good.

The commands that check, sign, seal and score are in the
[runbook](paired_study_runbook.md).

## Decide Before Signing

- **The units of the kinematic features** are registered in the pre-registration
  (draft: peak lead-hand speed and lead-hand speed at impact in m/s,
  pelvis-thorax separation in rad, downswing duration in s). Every value is typed in
  its registered unit.
- **Exclusions from instrument status only.** See [Exclusions](#exclusions).
- **The noise ceiling of every quantity**, computed by the software from pilot repeat
  blocks (recommended), or entered by hand from the instrument's stated repeatability
  together with the golfer's own spread; see the
  [runbook](paired_study_runbook.md#noise-ceilings). Pilot blocks are not reused. The
  ceilings are decided before anyone looks at the noise of the study's own calibration
  data. A ceiling that is raised after a seal has shown that noise bounds nothing, and
  the report says that it was raised.
- **The number of pilot repeat blocks.** Plan 24 rather than 12 in the pilot and in the
  study if the sessions allow it. With 12 only a factor of about 2.5 spares honest
  studies, and such a ceiling stops gross errors only
  ([costs](noise_ceiling_costs.md#what-a-pilot-factor-costs)).
- **The plausible ranges**: wide enough for everything this golfer can do. The draft is
  meant for an adult golfer with a driver or an iron, not for a long-drive competitor
  or a high-spin wedge shot. A true held-out value outside its range ends the study as
  a confirmatory one.
- **All seven registered quantities must pass** under the draft's promotion rule.
  An instrument channel declared `derived` (often carry distance) is never scored.
  Promotion is then impossible unless the quantity is removed from the
  pre-registration before it is signed. A quantity whose true change is near zero
  cannot pass either. The
  [decisions to take at signing](README.md#decisions-to-take-at-signing) list the
  other choices, and how often a correct model passes.
- **Plan spare blocks.** At the minimum of 24 units, losing one pair leaves a
  quantity `insufficient_data`.
- **Plan calibration at two well-separated conditions** (the reference shaft and a
  second calibration shaft). On the manufactured plant, one golfer on one
  calibration shaft often cannot be identified well enough to pass the design
  check of the calibration. This has not been checked on the physics plant. It
  departs from
  acceptance criterion 3 of DV-17187 (the fit uses one shaft only), so the owner
  has to decide it.

## Equipment and Instruments

These are requirements, not product recommendations.

- One clubhead and at least three shafts, fitted so the head can be moved between
  them without changing its setup: exactly one reference shaft and at least two
  held-out shafts. Further shafts may be used for calibration only.
- A club and grip pose capture system that records the grip position and club
  orientation through impact, with a stated sample rate and accuracy.
- A launch monitor that reports the registered quantities, with a stated accuracy
  for each. For each quantity, record in the plan whether it is observed directly
  or derived.
- A record of every event that can move an instrument's zero (set-up, alignment,
  relocation, power cycle). Each starts a new epoch, and a block lies in one epoch.
- One ball model for the whole study, and a fixed target line.
- Head geometry (loft, lie, centre of mass, face) and each shaft's mass and
  length, measured and recorded.
- A controlled store for participant data, outside the repository.

## Design

**Blocks.** A scored block visits the reference shaft and every held-out shaft, and
all its shots are held out. A calibration block visits no held-out shaft. Scored
blocks use the same shots per shaft. The shaft order of the scored blocks is fixed
by a seed before collection. `ud-sim predict study plan-draft` writes the plan and the
run order from the planning below (`--seed`, `--scored-blocks`, `--scored-shots`);
see the [runbook](paired_study_runbook.md). A plan whose scored blocks differ from the
seeded order is refused. Do not change the order after collection starts.

**Registered minimums (draft).**

| Requirement                                 | Minimum |
| ------------------------------------------- | ------- |
| Scored units (block by held-out shaft)      | 24      |
| Clusters (scored blocks, one golfer)        | 12      |
| Degrees of freedom of the noise             | 12      |
| Scored shots per shaft visit, after warm-up | 10      |

The draft registers blocks as clusters, which fits one golfer. A study of several
golfers needs a pre-registration with subjects as clusters.

**Repeat blocks.** A repeat block is a calibration block whose shaft sequence names
the reference shaft twice. The change between the two visits is truly zero, so it
shows the noise of a measured change. Each repeat block with enough valid shots in
both visits, measured by the same instrument in one epoch, gives one degree of
freedom.

- Plan spare repeat blocks. In a study with exactly the minimum, one lost visit
  stops the seal. `plan-draft` prints how many may be lost:
  0 of 12, 3 of 15, 4 of 24
  (`test_study_drafting.py::test_the_spare_repeat_blocks_respect_the_registered_yield`).
- Space the two reference visits like the visits of a scored block.
- Use the orders reference-reference-other, other-reference-reference and
  reference-other-reference equally often.
- Spread the repeat blocks over the session.

`plan-draft` uses the three orders equally often, so with a calibration shaft the
study's repeat blocks are a multiple of 3, and it spreads them among the scored blocks
unless `--repeat-placement first` is given. The plan check does not look at the
spacing or the order of the two visits, and the software cannot check what was done on
the day.

**Yield of the repeat blocks (draft).** For each quantity at least 0.8 of the planned
repeat blocks must give a null change (for example 12 of 15). Below that the quantity is blocked
and gets no number, and if that holds for every quantity, nothing is sealed. The 12
degrees of freedom are needed as well. The limit exists because the calibration values
are known when exclusions are written. It does not remove the effect of a choice made
inside it; the noise ceiling limits that effect (see the
[user guide](README.md#paired-study-rules)).

## Planning the Shot Count

1. Take the per-shot standard deviation `sd` of each quantity from an earlier
   pilot session. Never use held-out shots.
2. A change between two shafts with `n` scored shots on each has standard error
   `sd * sqrt(2 / n)` (`change_noise_floor`). `shots_for_noise_floor(sd, target)`
   gives the smallest `n` that reaches a target.
3. `detectable_change(sd, shots, blocks, confidence=..., power=...)` estimates
   what the whole study can detect. It assumes independent shots, equal variance
   and no carry-over between shafts, so it is optimistic.
4. In scoring, the noise comes from the null changes of the repeat blocks, not
   from the pilot.
5. Compare the true change that you expect with the standard error of a measured
   change (κ, their ratio). With seven registered quantities, for a perfect model on
   one quantity, with the draft's
   test and 12 repeat blocks, 80 % of simulated studies pass from κ = 2.45 and 95 %
   from κ = 2.95. If all seven quantities must pass, and they are independent, 80 %
   needs κ = 3.2, and no change reaches 95 %. The
   [user guide](README.md#decisions-to-take-at-signing) gives the other
   combinations.

The accuracy gate allows a multiple of the noise floor, so more shots make it
stricter.

Calibration shots must leave at least 30 pooled degrees of freedom for each
quantity (31 shots at a single condition): the study estimates its fit weights
from the data. With estimated noise, a calibration design close to the tolerance of
the design check is accepted for some studies only, so leave a margin.

## Session Procedure

1. Record the environment and check the capture and launch monitor calibration.
2. Warm up with a shaft-neutral routine of fixed length.
3. Collect the calibration blocks, including the repeat blocks with their two
   visits to the reference shaft. Their shots are never used as held-out shots.
4. Run the blocks in the planned order, with fixed rest between shaft changes. With
   the default placement the repeat blocks are among the scored blocks.
5. Do not tell the golfer a predicted result. Blind the shaft identity where the
   equipment allows it, and record whether it did.
6. Record every swing, including mis-hits and capture failures.

Step 3 puts the repeat blocks with the calibration blocks, while the Design section
asks to spread them over the session, which puts them among the scored blocks. The
software accepts both (`--repeat-placement first` or `spread`). The owner chooses
before signing.

## What Is Recorded per Shot

- Shot id `<block>/<shaft>/<index:03d>`, counting from 000 and including warm-up
  shots, with the time. In a repeat block the count runs on into the second visit
  to the reference shaft, and warm-up shots are dropped at every visit.
- Each registered quantity as an `OutcomeMeasurement`: measurement id
  `<shot id>#<quantity>`, pseudonymous golfer id, condition (shaft) id, quantity,
  value in SI units, split role, source-file SHA-256, dataset id, rights status,
  block, epoch and instrument.
- The registered kinematic features, each in its registered unit, the grip and club
  pose track, the impact time and the capture admission result. A shot without
  kinematics must carry the `capture_not_admitted` exclusion, unless it has no value
  for any quantity (for example an `unregistered_shot`).
- Any exclusion, with its rule id, written down at collection time.

The values are typed into the files that `shot-files` writes: `collection-log.csv`
during collection (epoch, instrument and exclusions, no measured value),
`calibration-shots.csv` after collection and `held-out-shots.csv` only after sealing.
Keep every raw export. Its digest goes into the study data manifest
(`data-manifest`), which the seal pins.

## Exclusions

Quoted from the committed pre-registration. No other exclusion is allowed.

| Rule Id                | Rule                                                                                                                                         |
| ---------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| `missing_quantity`     | A shot whose value for a scored quantity is missing or cannot be parsed is excluded for that quantity only.                                  |
| `unregistered_shot`    | A shot that the launch monitor did not register is excluded.                                                                                 |
| `capture_not_admitted` | A swing whose motion capture fails the existing capture admission gates is excluded; the gates are applied without reference to the outcome. |
| `no_outcome_trimming`  | No shot is excluded because of its outcome value; there is no outlier trimming.                                                              |

Only the first three can exclude a shot in this study. (The registration's fifth
rule, `too_few_calibration_values`, applies to the open-data rung.) Every planned
shot is either present for every scored quantity or carries an exclusion;
otherwise the data are refused. A planned pair of a held-out and a reference visit
that cannot be compared is published with one code: `status_not_usable`,
`missing_bench_record`, `derived_quantity`, `ambiguous_shot_match`,
`epoch_crossing` or `too_few_valid_shots`.

**Decide every exclusion from the status of the instrument alone**, at collection
time and before anyone looks at a value. The software cannot check that this was done:
the values exist when the data manifest is written, and it cannot tell why a shot was
excluded. The report lists the excluded pairs, the repeat blocks without a null
change and the shots excluded at each visit of each repeat block.

Exclusions come only from the signed plan, the receipts and the sealed data
manifest. A visit that was not measured in its planned epoch (`relocated_visits`)
and a shot that more than one record claims (`ambiguous_shots`) take a pair out only
if the manifest states them. An undeclared one, or a duplicate record, is an error.

## After Collection

1. A second person compares every row of `collection-log.csv` with the notes of the
   session, without opening an export of a scored block. Then write the data manifest
   from the completed `collection-log.csv` and the raw
   exports (`data-manifest`).
2. Fill `calibration-shots.csv`, and read no held-out value. The second person
   compares every filled row with the log and the export.
3. Seal (`seal`): check each shaft's condition against its bench record, calibrate on
   calibration shots only and predict every planned held-out shaft. Send the manifest
   digest to someone else.
4. Only now fill `held-out-shots.csv`. The second person compares every filled row
   with the log and the export.
5. Score (`score`): the change of each held-out shaft against the reference shaft
   within each block. An opening is written to the unblinding log before the held-out
   data is loaded.
6. Check the stored scorecard with `verify`, which computes it again and writes
   nothing.
7. Publish the report whether the study passes or fails.

The first reading of the held-out data is the confirmatory one. A retry after a
failed load, under the same seal, stays confirmatory, and the report counts the loads
that failed. A reading under another seal that shares the study, the data manifest or
a raw export, or with changed data, is exploratory and cannot promote a claim. Keep
one seal directory per study and do not delete its unblinding log.

A held-out visit whose mean kinematics lie more than 8 (draft) standard deviations of
the golfer's calibration shots from their mean has no regression baseline, and the
quantity is blocked. Mean and standard deviation leave out shots further than 5 robust
standard deviations (1.4826 times the median absolute deviation) from the median of
their shaft, so that one wild calibration value cannot widen the limit
(`test_noise_ceiling.py::test_one_wild_calibration_shot_does_not_widen_the_spread`).
If more than half of the shots equal the median, because the feature is recorded in
coarse steps, the 90 % quantile of the distances over 1.645 replaces that estimate. A
quantity is also blocked if a registered feature has one single value over both visits
of each scored pair of a golfer. Record features finely: coarse steps can block an
honest quantity at the seal
([rates](noise_ceiling_costs.md#how-often-coarse-steps-block-an-honest-study)).

The software refuses a held-out record in calibration. It cannot detect a shot that
was relabelled before loading, values given to the wrong shot, visit, shaft or block,
records that were invented consistently, data opened outside the tool, a deleted log
with a new seal, or a study sealed again in a new directory. So the role of every
shot is fixed by the collection log.

## What This Study Cannot Show

- **More than this golfer.** It is a single-subject design. The population
  statement of any claim is that golfer. Blocks are repeated measures, not
  independent people.
- **The shaft effect without adaptation.** A golfer may respond to a shaft. The
  measured change includes that response, and the fixed-hand-motion prediction
  does not. This is by design: the rung is scored against measured outcomes, so a
  large response shows up as a failed gate. It cannot be separated into parts.
- **Off-centre strikes, internal loads or other equipment changes.** None is
  modelled or scored.
