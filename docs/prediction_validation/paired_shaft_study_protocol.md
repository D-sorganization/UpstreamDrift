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
2. A shaft bench record for every shaft (DV-17186; see the
   [bench record guide](shaft_bench_record.md)).
3. A pre-registration signed by the repository owner. See
   [the user guide](README.md#what-only-the-owner-can-do).
4. The split plan and the block-order digest, recorded and dated.
5. A written decision on the three open points below.
6. Resolution of the audit findings on the prediction path. While `UD-L-19` is
   open, the physics plant returns no numbers.

**Open points in the registration.** The owner has to settle these before signing:

- `side_spin` is a registered quantity, but the physics plant does not produce it.
  As written, the study could not pass.
- The registered split orders unit ids by hash. This study holds out whole shafts.
- The registration has no field for shot counts, block order or held-out shafts.
  This protocol proposes recording them with the block-order digest.

## Equipment and Instruments

These are requirements, not product recommendations.

- One clubhead and at least three shafts, fitted so the head can be moved between
  them without changing its setup. One is the calibration shaft and the others are
  held out.
- A club and grip pose capture system that records the grip position and club
  orientation through impact, with a stated sample rate and accuracy.
- A launch monitor that reports the registered quantities, with a stated accuracy
  for each.
- One ball model for the whole study, and a fixed target line.
- Head geometry (loft, lie, centre of mass, face) and each shaft's mass and
  length, measured and recorded.
- A controlled store for participant data, outside the repository.

## Design

**Randomised blocks.** Each block visits every shaft once. The order of shafts in
each block is fixed by a seed before collection:

```python
from src.shared.python.prediction_validation.study_design import (
    PairedStudyDesign,
    block_order,
    block_order_digest,
    meets_preregistered_minimums,
)
from src.shared.python.prediction_validation.preregistration import (
    load_preregistration,
)

design = PairedStudyDesign(
    shaft_ids=("shaft_a", "shaft_b", "shaft_c"),
    blocks=blocks,
    shots_per_shaft_per_block=shots,
    seed=seed,
    calibration_shaft="shaft_a",
)
check = meets_preregistered_minimums(design, load_preregistration())
order = block_order(design)
digest = block_order_digest(design)
```

`blocks`, `shots` and `seed` are chosen from the calculation below and recorded.
`check.ok` must be true. Record `order` and `digest`; do not change the order
after collection starts. The scored unit is one block by one held-out shaft and
the cluster is the block. The registered minimums are 12 units and 6 clusters, so
two held-out shafts need at least six blocks. Excluded shots can leave a planned
study short, so plan a margin.

## Shots per Shaft and Block

1. In a separate calibration session on the calibration shaft, measure the
   shot-to-shot standard deviation `sd` of every registered quantity. Use
   `calibration_repeatability` (`repeatability.py`). Never use held-out shots.
2. A measured change between two shafts, with `n` shots on each, has standard
   error `sd * sqrt(2 / n)` (`change_noise_floor`).
3. Choose a target standard error for each quantity, and take
   `n = shots_for_noise_floor(sd, target)`, which is the smallest
   `n` with `sd * sqrt(2 / n) <= target`. Use the largest `n` over quantities,
   and at least 2.
4. Check what the whole study can detect with
   `detectable_change(sd, shots, blocks, confidence=..., power=...)`:
   `(z((1 + confidence) / 2) + z(power)) * sd * sqrt(2 / (shots * blocks))`.
   It assumes independent shots, equal variance and no carry-over between shafts.

The accuracy gate allows an error of the registered multiple of the noise floor,
so more shots make the gate stricter.

Calibration also needs enough shots: to estimate the fit weights from the data,
each quantity needs at least 30 pooled degrees of freedom (31 shots at a single
condition). Otherwise the noise standard deviations must be declared.

## Session Procedure

1. Record the environment and check the capture and launch monitor calibration.
2. Warm up with a shaft-neutral routine of fixed length.
3. Collect the calibration shots on the calibration shaft. They are kept separate
   from the shots used in scored blocks.
4. Run the blocks in the recorded order, with fixed rest between shaft changes.
5. Do not tell the golfer a predicted result. Blind the shaft identity where the
   equipment allows it, and record whether it did.
6. Record every swing, including mis-hits and capture failures.

## What Is Recorded per Shot

- Shot number, time, block, position in the block and shaft id.
- Each registered quantity as an `OutcomeMeasurement`: measurement id,
  pseudonymous subject id, condition id, quantity, value in SI units, split role,
  source-file SHA-256, dataset id and rights status.
- The grip and club pose track, the impact time and the capture admission result.
- Any exclusion, with its rule id.

## Exclusions

Quoted from the committed pre-registration. No other exclusion is allowed.

| Rule Id                | Rule                                                                                                                                         |
| ---------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| `missing_quantity`     | A shot whose value for a scored quantity is missing or cannot be parsed is excluded for that quantity only.                                  |
| `unregistered_shot`    | A shot that the launch monitor did not register is excluded.                                                                                 |
| `capture_not_admitted` | A swing whose motion capture fails the existing capture admission gates is excluded; the gates are applied without reference to the outcome. |
| `no_outcome_trimming`  | No shot is excluded because of its outcome value; there is no outlier trimming.                                                              |

## After Collection

1. Verify file digests against the collection log.
2. Calibrate on calibration data only (`calibrate_subject`).
3. Write prediction receipts for each held-out shaft, with a noise model that
   states the planned shot counts.
4. Form the measured change of each held-out shaft against the calibration shaft
   within each block, and score it.
5. Apply the tier decision. Publish the scorecard whether it passes or fails.

The record types refuse a held-out record in calibration and a calibration unit in
scoring. They cannot detect a shot that was relabelled before loading, so the role
of every shot is fixed by the collection log.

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
