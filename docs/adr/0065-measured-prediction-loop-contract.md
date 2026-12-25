# ADR-0065: Measured Prediction Loop Contract for Held-Out Scoring of What-If Predictions

- Status: Proposed
- Date: 2026-12-23
- Decision Makers: Repository owner; Board disposition on Repository_Management#3346 pending
- Related Issues/PRs: epic #17175; work packages #17176 to #17191; strategy epic
  #16492; provider epics #15824, #15808, #15493, #15794 and #15019

## Context

The platform computes counterfactual quantities: the drift and control
decomposition (SPEC.md §4; ADR-0062) and shaft flex sweeps under a fixed hand
motion. Nothing scores a predicted change against a measurement that the model
did not see. The decomposition is exact at a fixed state and not additive over
trajectories, so it does not predict a measured outcome change.

The accepted product strategy (Repository_Management#3247, executed in #16492)
defines a scoped claim record with the tiers `verified`, `validated` and
`experimental`, and a headless-first core with a GUI feature freeze.

The [2026-12-22 technical and scientific audit](../development/technical-scientific-audit/2026-12-22/README.md)
found verdict and ledger integrity defects on the prediction path. A fail-closed
contract is therefore needed before any prediction number is published.

## Decision

Adopt one Measured Prediction Loop: declare an intervention on a fitted swing,
predict the change in measurable outcomes with an interval, emit a prediction
receipt, and score the receipts against held-out measurements. The first release
targets equipment changes, such as a shaft swap.

### Contract Rules

1. Only measurable outcomes are scored: club speed, delivery at impact, ball
   speed, launch angle, spin and carry. Joint torques and other internal loads
   are never scored.
2. Thresholds, metrics, data split and exclusions are hash-pinned before held-out
   data is read. Calibration and held-out data never mix.
3. A prediction must beat two baselines, and twice its own predicted change, on
   the same held-out units.
4. Every receipt declares its adaptation assumption. Version 1 admits only
   `fixed_hand_motion`; any other value yields `blocked`.
5. Unmet prerequisites yield `blocked` and no numbers. A failed gate is published
   with its numbers and the tier stays `experimental`.
6. The loop is headless: no PyQt, no React, and no matplotlib import at module
   import time.
7. Cross-engine agreement is verification and can never promote a tier.
8. Only the paired-study rung can make a claim eligible for `validated`, and
   only with a signed pre-registration, resolved prerequisites, evidence that was
   not read before, and every gate passed that the registered promotion rule asks
   for: those of all scored quantities, or those of the promoted quantity.

Nothing in this work may invent a measurement, sign the pre-registration, or
state that a physical validation happened.

### Package Boundary

One shared package, `src/shared/python/prediction_validation/`, owns the records,
method and scorecard. Physics enters through a `PredictionPlant` protocol, and
engines and data sources are injected by callers. The package imports nothing
from `src.engines`, `src.api`, `src.launchers` or `src.robotics`, so `src/shared`
keeps its dependency direction.

### Records and Claims

Every record has a JSON schema: the intervention spec, prediction receipt, outcome
measurement, scorecard, claim record, pre-registration, study plan, study data
manifest, seal and shaft bench record. A receipt is either `predicted`, with one
claim per change, or `blocked`, with blockers only.

Claims use the scoped claim record: tier, quantity, population, tolerance with
unit, evidence reference and adaptation assumption. A `validated` claim needs a
positive finite tolerance and an evidence reference. Receipts carry
`experimental` claims unless the scorecard path explicitly promotes them. A
`verified` record may describe a quantity that is not scored, such as an
inverse-dynamics torque, but it cannot be attached to a scorecard. The scorecard
never mutates an existing claim.

### Prediction Method

The plant maps subject parameters and an equipment condition to outcomes. The
subject parameters carry an estimate with a covariance, fitted to calibration
measurements or declared as a prior. Sampled parameter vectors evaluate the
baseline and intervention conditions with common random numbers, so the sampled
change reflects the intervention rather than independent sampling noise.

Each predicted change reports two intervals. The expected interval covers
parameter uncertainty in the expected change. The predictive interval also
covers shot-to-shot noise in a measured mean difference, and is omitted when no
noise model is supplied. A no-op intervention must return exactly zero change
and zero-width intervals.

### Calibration

The equations, tolerances and evidence are in design-manual chapter 71. The
decisions and their reasons are:

- **Declared noise is not rescaled by the fit residuals.** A known scale would be
  replaced by chance. A fit that contradicts the declared noise is refused.
- **A weak design is refused.** The covariance is linearised. Where the linearity
  check fails, intervals were too narrow in simulation, so no numbers are issued.
- **The first linearity check does not look at the measured values.** A rule that
  saw the noise would accept a selected part of the studies, and intervals do not
  keep their coverage in a selected part.
- **Numerical allowances are nuisance parameters.** A study cannot fit or narrow
  them.
- **A fitted estimate names its plant.** It is not used with another one.

### Baselines and Scorecard Gates

The two baselines are `no_change`, which predicts zero, and `kinematic_regression`,
a ridge regression on declared kinematic features fitted on calibration units only.
Every declared feature carries a registered unit in the pre-registration, and every
feature and quantity a registered plausible range; a value outside is refused at
entry. The records must state the unit of every feature they carry; records in
another unit are refused. On the paired-study rung a held-out visit further than the
registered feature distance from the golfer's calibration mean has no regression
baseline, and its quantity is blocked; so is a quantity with a registered feature
that has no usable spread in the calibration data, or one single value over both visits
of each scored pair of a golfer.

For each quantity the scorecard records these gates: minimum units, minimum
clusters, minimum yield of the planned targets, accuracy against a pre-registered
multiple of measurement repeatability, improvement over each baseline, interval
coverage and interval sharpness. On the paired-study rung the noise comes from the
null changes of usable repeat blocks, so a registered minimum yield of those blocks
gates each quantity as well: below the floor the quantity is blocked, and the report
lists every lost block with its recorded reason. The yield does not bound what a
wrong value or a chosen exclusion does to the noise, so the pre-registration also
holds a ceiling of the noise of every quantity, which the owner must enter before
signing; above it the quantity is blocked. Below both, selection is limited, not
closed, and the manual chapter states by how much. A cluster is the unit of
independent observation: the subject in multi-subject data, and the randomised block
in a single-golfer paired study. The verdict is `passed`, `failed`, `blocked` or
`insufficient_data`. A blocked result carries reasons and no metrics. A failed
result carries its metrics and is published.

Improvement means that the lower limit of a Student t interval on equal-weighted
cluster means of the squared-error reduction is above zero, at a confidence that
holds over all scored quantities. It replaced a percentile bootstrap, whose
false-pass rate with few clusters was well above nominal. The interval holds its
rate only when cluster means are near normal, and no number of clean clusters
excludes rare gross misses, so a validated claim holds only to that resolution.
The coverage band allows for errors shared within a cluster. It cannot reject
intervals that are too wide while units are few, so sharpness is gated directly.
Chapter 71 gives the simulated error rates.

The scorecard trusts no assertion that could relax a gate or unlock promotion. It
derives each such value from records it can verify, or checks it against a digest
that the pre-registration pins. It verifies the pin, derives repeatability from
calibration records, checks every unit against the split plan and its receipt, and
refuses synthetic data on a measured rung. Promotion rebuilds the scorecard from
those records; a scorecard document read from disk never promotes a receipt. It is
checked by computing it again from the study files with `ud-sim predict study verify`.

### Paired Study: Plan, Seal and Unblinding

The paired study is scored against a study plan that the owner signs before
collection, and runs in two phases. Predictions are sealed before held-out data is
read, and the reading is logged. A second reading under another seal or with changed
data is exploratory and cannot promote, because the first reading could have
informed it. The seal, not the plan, pins the raw data digests, because the plan is
signed before any data exists. The limit is that software cannot detect kinematics
or outcomes invented consistently, a small error of scale in the kinematics, values
given to the wrong shot or visit, a wrong value inside its range that leaves the
noise below the ceiling, the true reason for an exclusion, code replaced in the
process that computes a result, data opened outside the tool or a deleted log, and
that a scorecard file written by hand is answered only by `verify`.

Entry points that can lead to a tier, a promotion or a rendered page accept the
exact library types only and rebuild each record from its document form, so an
object altered inside the process cannot reach a verdict. Code in the same
process can still replace the library, so a claim is checked by recomputing it
from the study files (`ud-sim predict study verify`, which writes nothing). The
seal and the scorecard name the digest of the readiness-ledger rules they were
judged against, and another ledger is refused. Both logs are changed only under
an exclusive lock file, so simultaneous scorings do not lose a log entry.

### Pre-Registration and Split Discipline

The pre-registration states the scored quantities, metrics, baselines, split,
exclusions, thresholds and gates. Signing pins the digest of the document body
(excluding the sign-off) in an owner sign-off; a signed document whose pin does
not match its body is rejected. Splits are seeded and hash-ordered, within
subject or by subject, or declared by a design that holds out whole conditions, in
which case the pre-registration pins the split digest. A split leak, including
duplicate content across roles, is refused, and calibration refuses held-out
measurements. A signer named as an agent or a bot is refused. The signer check
requires a full name of two or more words in plain Latin letters, without digits
or a title and without a word that names software, a role, an AI product or a
placeholder; it guards against accidents and proves nothing about who typed it.

A non-synthetic rung is blocked without a signed, matching pin. The synthetic
rung may be scored unsigned and is always labelled synthetic.

### Prerequisites and Evidence Rungs

The readiness ledger, `src/config/prediction_validation_readiness.json`, gains a
`prerequisites` block listing audit findings as `open` or `resolved`, with their
fix evidence. A plant declares the findings on its own path, and any open one
blocks it.

| Rung | Name           | What It Can Support                             |
| ---- | -------------- | ----------------------------------------------- |
| 1    | `synthetic`    | Internal consistency on a manufactured plant    |
| 2    | `open_data`    | Outcome prediction on public data; no promotion |
| 3    | `bench`        | Measured equipment properties; no promotion     |
| 4    | `paired_study` | The only rung that can make a claim `validated` |

### Work Package Numbering

The Board proposal numbered the work packages MPL-0 to MPL-15. The repository
numbers them MPL-1 to MPL-16, with ledger keys M1 to M16, because the
readiness-ledger key grammar does not allow zero.

## Addendum of 2026-12-24: Changes After the Third Review

The decision stands. The third review changed how it is carried out; chapter 71
gives the calculations.

- **Sealed regression baseline.** On the paired-study rung, the kinematic
  regression is centred per golfer and shaft, sealed before unblinding and computed
  again when the seal is checked. No caller states its change.
- **Noise from null changes.** Noise comes from repeat blocks with two visits to
  the reference shaft, and predictive intervals use Student t with the degrees of
  freedom of that estimate.
- **Doubled-prediction comparison.** Beating no change alone accepted a model that
  predicts a small part of the true change.
- **Promotion rule.** The pre-registration states whether all quantities must pass
  or each is promoted alone. The second is refused without the confidence divided
  over the quantities.
- **Evidence behind a score.** The scorecard derives predictions, exclusions, the
  reading and the units from the study evidence. An opening is logged before the
  held-out loader runs.
- **Tolerance.** A repeated prediction may differ from the sealed one by $10^{-4}$
  of the width of its predictive interval.
- **Findings by stage.** The ledger lists findings by plant id and stage model id,
  so a plant's own declaration can add findings and never remove one.
- **Design check.** It now runs once, at the centre and corners of the middle half
  of the bounds, and there is no check at the fit. This replaces the wording about
  the first linearity check under Calibration.
- **Signer.** Vendor, product and model names and future dates are refused as well.
  The second addendum states the name rules in force.

## Addendum of 2026-12-24: Changes After the Fourth Review

The decision stands. Chapter 71 gives the calculations.

- **Units and range of kinematic features.** The pre-registration states the unit of
  every feature, and records in another unit are refused. A held-out visit further
  from the golfer's calibration swings than the registered limit blocks the quantity.
- **Rebuilt records.** Records are read again from their own JSON text before anything
  is decided. This stops altered objects, not altered code.
- **Yield of repeat blocks.** A quantity needs a null change from at least the
  registered share of the planned repeat blocks. This limits, and does not remove,
  what a choice among exclusions can do.
- **Blocked quantities.** A blocked quantity has no number. The overall verdict is
  then `failed`, or `blocked` if every quantity is, and under `all_quantities` nothing
  is promoted.
- **Design check limits.** The pre-registration bounds the probe distance and the
  tolerance of the design check.
- **Ledger.** The seal and the scorecard name a digest of the ledger's plant rules.
  It covers what concerns the sealed plant: whether the ledger knows or refuses it,
  the findings on its path, their status, and the evidence of each resolved one. A
  change to a finding on no path of that plant does not invalidate a seal.
- **Log.** A lock file lets one command at a time change a log of held-out readings.
  The software only adds entries to a log; nothing protects the file from a person.
- **Verification.** `ud-sim predict study verify` computes a logged scorecard again. A
  scorecard read from disk is checked with it.
- **Signer.** A signature is a full name in plain Latin letters, without a title;
  letters from other scripts and from the IPA and extended Latin blocks are refused,
  as are software, role, vendor, product, model and placeholder words and future dates
  (rules in `signer_names.py`), at signing and at loading. There is no override. This
  replaces the mixed-alphabet rule. It costs some real names; the list of product
  names that people also have is one constant and changes only by reviewed pull
  request. It is not a security boundary: the control is the owner's review of the
  signed file in a pull request.

## Addendum of 2026-12-24: Changes After an Independent Review

The decision stands. Chapter 71 gives the calculations.

An independent review found that one wrong shot value enlarged the noise floor enough
to loosen every limit, that mistakes in a kinematics file switched off the regression
baseline, and that exclusions chosen inside the visits of repeat blocks enlarged the
noise floor without losing a block.

- **Plausible ranges.** The pre-registration registers one for every scored quantity
  and kinematic feature, and a value outside is refused where it is read.
- **Noise ceiling.** The pre-registration registers the largest admitted noise of
  every quantity. The draft holds no value, and it cannot be signed until the owner
  has entered all of them.
- **Range check of kinematics.** Wild calibration values are left out of the mean and
  spread of the distance limit.
- **Features that do not vary.** A registered feature without spread in the
  calibration data, or with one value in all held-out shots of a golfer, blocks the
  quantity. The second rule was replaced, see below.
- **Report.** It shows the null change of every repeat block with the shots each visit
  lost, and says how much of the measured change the regression explains.

A fixed distance rule on the shot values within a block was considered and rejected. A
real mishit is a valid measurement, and a rule that refuses it pushes the operator to
exclude it because of its value, which makes the noise wrong in the other direction.
The limit of such a rule would also be an unregistered number that decides which data
count. The ranges and ceilings are registered, signed by the owner and never compare a
shot with its neighbours.

Not solved, because software cannot detect it:

- a wrong value inside its range that leaves the noise below the ceiling;
- rows given to the wrong shot, visit, shaft or block;
- yards entered as metres, a zero for one of the three angles, and miles per hour read
  as metres per second below about 27 m/s of club speed, 40 m/s of ball speed or
  6.3 m/s of hand speed;
- false exclusion entries that stay below the ceiling: at a ceiling of 2 times the
  true noise a wrong model still passes in about 40 % of simulated studies
  (`test_documented_noise_ceiling_evidence.py::test_what_the_ceiling_does_to_that_choice`);
- kinematics that carry little real information but still vary.

A second independent review on the same day found that the range check of kinematics
blocked honest studies whose downswing time was recorded in steps of 10 ms, and that a
ceiling typed in rpm instead of rad/s passed every check. It led to these changes:

- **Coarse features.** If more than half of a golfer's shots equal the median, the
  spread comes from the 90 % quantile of the distances. A feature without a usable
  spread is reported at the seal and not after the held-out data are read.
- **Copied kinematics.** The rule for held-out data compares the visit means that are
  scored: a feature with the same mean in both visits of every scored pair of a golfer
  blocks the quantity. It replaces the rule about one single value in all shots.
- **Basis of the ceilings.** `noise_ceiling_basis` records whether the ceilings are a
  factor between 1 and 3 times the noise of a pilot, with the digest of its records, or
  were entered by hand. A ceiling typed on the command line carries its unit, and a bare
  number is refused. A ceiling as wide as the plausible range cannot be signed. Every
  command that shows the document prints each ceiling with its unit and its share of
  that width, and the seal prints it beside the noise of the study.
- **No registered share of the range width.** A limit below the full width was
  considered and rejected. Honest noise is a different share for every quantity, no
  measured noise exists to choose a limit from, a slip of 2.2 times (mph as m/s) stays
  inside any limit that admits an honest ceiling, and widening a range would loosen it.
- **Open-data rung.** The plausible ranges are applied there too.

A ceiling that is a few times too large is still not found; it is only shown.

A further review on the same day found that the documents gave the cost of a ceiling
only for a known multiple of the true noise, although the recommended way multiplies the
noise that a pilot estimates. It also found that equal visit means occur by chance in
coarse steps. The changes:

- **Cost of a pilot factor.** 1.5 times the noise of a pilot blocks one of seven honest
  quantities in 47.2 % of studies with 12 repeat blocks in both, and not in 5.3 %, which
  holds for the true noise. Both tables are in
  [the page on costs](../prediction_validation/noise_ceiling_costs.md) and are bound to
  tests. The admitted range of the factor, 1 to 3, stays.
- **Equal means.** The rule on held-out data asks for one single value over both visits
  of each scored pair, no longer for equal means. It blocks no simulated honest study.
  The price is that a visit pasted into the other visit of its block is not found.
- **Features that follow the shaft.** If fewer than one calibration shot in ten differs
  from the most frequent value of its shaft, the spread is that between the shafts. The
  price is that a cell copied within every shaft, a different one each, is not found.
- **Limit for one step.** The 90 % quantile may be 1.5 times the smallest distances. This
  blocks some honest studies at the seal if a golfer has few calibration shots. A limit
  of 2.5 blocked none, but missed many more copied columns. A block at the seal costs no
  held-out data, so 1.5 was kept and the rates are stated.
- **Rules changed after a seal.** A seal shows the noise of the calibration data, so
  whoever seals again can choose a ceiling to fit. `seal` now writes the ceilings and
  features it used into the log, before it shows the noise of a blocked quantity. A later seal of the same study
  in that directory records every difference, and scorecard and report state it. Making
  such a study exploratory was rejected: no held-out value was read, and a corrected slip
  would cost the study.
- **Pilot.** A pilot needs the reference shaft and bench record of the study, and the
  registered minimum and share of repeat blocks that gave a null change.

Not solved: `noise-floor` writes nothing, so nobody can know from the files whether the
calibration noise was looked at before the first seal, and a second directory has a log of
its own.

## Alternatives Considered

1. **Keep counterfactual tools as unscored features.** Rejected: their outputs
   would have no route out of `experimental`, and what-if numbers would ship
   with no measured error attached.
2. **Validate by cross-engine agreement alone.** Rejected: engines can share the
   same wrong assumption or input, so agreement verifies implementation and says
   nothing about the physical golfer.
3. **Validate absolute outcome prediction instead of predicted change.**
   Rejected: reproducing the level of an observed swing does not test what an
   intervention does, which is the quantity a what-if reports.
4. **Score against a single baseline.** Rejected: `no_change` alone does not show
   that physics adds anything beyond kinematics, and a regression alone does not
   show that predicting any change beats predicting none.
5. **Tune thresholds after seeing results.** Rejected: a threshold chosen with
   the held-out data in view can always be met and is no longer a test.

## Consequences

- Positive:
  - What-if outputs gain a defined route to `validated` for a scoped quantity and
    population.
  - Published numbers carry a tier, interval and stage provenance, and the
    reporting path is exercised against external data.
- Negative:
  - The first published scorecard may be a null result, and the fixed hand motion
    assumption may be the reason.
  - Predictions on real-physics plants stay `blocked` while the audit
    prerequisites on their path are open.
  - The pre-registration cannot be signed by an agent, so non-synthetic scoring
    waits for the owner.
- Neutral:
  - Rungs 3 and 4 need physical measurement and are deferred validation
    (DV-17186 and DV-17187). Software does not substitute for them.
  - New what-if or prediction features emit receipts through the shared package.
- Follow-ups:
  - Record the Board disposition and revise this status.

## Validation

Tests in `tests/unit/prediction_validation/` must prove:

- schema round trips, and rejection of malformed records;
- exact zero change and zero-width intervals for a no-op intervention;
- synthetic recovery of a known effect with nominal interval coverage;
- an adaptation negative control that must fail the scorecard;
- refusal of calibration designs whose intervals would be too narrow;
- that the paired-study driver seals before it reads held-out data;
- refusal of split leaks and of pre-registration pin mismatches;
- that a blocked receipt or scorecard carries no numbers; and
- that a cross-engine comparison cannot promote a tier.

Ledger tests in `tests/config/prediction_validation_readiness/` check the
readiness entries and prerequisite block. The governed documentation gate is:

```bash
python3 -m scripts.check_design_manual_governance
```
