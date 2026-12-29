# What Noise Ceilings and the Feature Check Cost

This page belongs to the [paired study runbook](paired_study_runbook.md). It holds the
numbers for choosing the noise ceilings before signing, and says how often the check of
the kinematic features blocks an honest study. All numbers are computed or simulated;
no study has been run. Each names the committed test that computes it.

## Which Table to Use

| Where the Ceiling Comes From                                           | Table                                                       |
| ---------------------------------------------------------------------- | ----------------------------------------------------------- |
| `pin-split` with a pilot and `--ceiling-factor`                        | [What a Pilot Factor Costs](#what-a-pilot-factor-costs)     |
| Typed by hand from the noise of pilot repeat blocks                    | The same                                                    |
| Typed by hand from a noise that is known well, such as from many shots | [What a Known Multiple Costs](#what-a-known-multiple-costs) |

The two differ because a pilot does not know the true noise. It estimates it from a few
repeat blocks, and the study estimates its own noise in the same way. A ceiling of 1.5
times the pilot's noise is therefore not a ceiling of 1.5 times the true noise.

## What a Pilot Factor Costs

Percent of honest studies that are blocked because the study's noise is above the factor
times the pilot's noise, although nothing is wrong. "Any" is any of seven registered
quantities, taken as independent. The columns give the repeat blocks of the pilot and
the study:

| Factor | 12 and 12, One | 12 and 12, Any | 12 and 24, One | 12 and 24, Any | 24 and 24, One | 24 and 24, Any |
| ------ | -------------- | -------------- | -------------- | -------------- | -------------- | -------------- |
| 1.25   | 22.5 %         | 83.3 %         | 21.2 %         | 81.1 %         | 14.1 %         | 65.4 %         |
| 1.5    | 8.7 %          | 47.2 %         | 7.2 %          | 40.9 %         | 2.6 %          | 17.0 %         |
| 1.75   | 3.2 %          | 20.3 %         | 2.4 %          | 15.4 %         | 0.4 %          | 2.8 %          |
| 2      | 1.2 %          | 7.9 %          | 0.8 %          | 5.4 %          | 0.1 %          | 0.4 %          |
| 2.5    | 0.2 %          | 1.2 %          | 0.1 %          | 0.7 %          | 0.0 %          | 0.0 %          |
| 3      | 0.0 %          | 0.2 %          | 0.0 %          | 0.1 %          | 0.0 %          | 0.0 %          |

The values are exact for normal shots: the squared ratio of two such noise estimates
follows an F distribution with one degree of freedom per repeat block
(`test_pilot_ceiling_costs.py::test_the_documented_costs_of_a_pilot_factor_are_exact`).
The software blocks simulated honest studies as often
(`::test_the_software_blocks_honest_studies_that_often`).

A pilot also decides how much a ceiling still stops. In 95 % of pilots the ceiling lies
between these multiples of the **true** noise
(`::test_the_documented_scatter_of_a_pilot_is_exact`):

| Repeat Blocks of the Pilot | Pilot's Noise over the True Noise | Factor 1.25 | Factor 1.5 | Factor 1.75 | Factor 2   | Factor 2.5 | Factor 3   |
| -------------------------- | --------------------------------- | ----------- | ---------- | ----------- | ---------- | ---------- | ---------- |
| 12                         | 0.61 to 1.39                      | 0.8 to 1.7  | 0.9 to 2.1 | 1.1 to 2.4  | 1.2 to 2.8 | 1.5 to 3.5 | 1.8 to 4.2 |
| 24                         | 0.72 to 1.28                      | 0.9 to 1.6  | 1.1 to 1.9 | 1.3 to 2.2  | 1.4 to 2.6 | 1.8 to 3.2 | 2.2 to 3.8 |

Look up both ends in the "at most" columns of the next table. On the pilot route those
columns are a range and not one number.

**What follows for the factor.**

- With 12 repeat blocks in the pilot and in the study, 2.5 blocks one of seven honest
  quantities in 1.2 % of studies, and 2 already in 7.9 %. A ceiling of 2.5 times the
  pilot's noise is 1.5 to 3.5 times the true noise. It stops gross errors only, such as
  one shot entered as 0, which made the noise 6.2 times too large. A model that is off
  by 2 standard deviations can pass in 84.7 % of studies or more, if something inflates
  the noise right up to the ceiling.
- With 24 in both, 1.75 blocks one of seven in 2.8 %. The ceiling is then 1.3 to 2.2
  times the true noise, which can stop more, but not reliably.
- A factor of 1.25 or 1.5 on a pilot of 12 repeat blocks stops about every second honest
  study or more. More repeat blocks in the pilot help more than a smaller factor.

## What a Known Multiple Costs

This table holds for a ceiling that is a known multiple of the **true** noise. **It does
not give the cost of a factor on a pilot.** Percent of simulated studies with seven
registered quantities. A "wrong model" is off by 1.5 or 2 standard deviations of a
measured change on both shafts, and passes the accuracy and coverage gates:

| Repeat Blocks and Ceiling | One Honest Quantity Blocked | Any of Seven Blocked | Wrong by 1.5 Passes at Most | Wrong by 2 Passes at Most |
| ------------------------- | --------------------------- | -------------------- | --------------------------- | ------------------------- |
| 12, honest noise          |                             |                      | 38.8                        | 9.3                       |
| 12, 1.25 times            | 9.5                         | 50.2                 | 88.5                        | 32.2                      |
| 12, 1.5 times             | 0.8                         | 5.3                  | 99.6                        | 84.7                      |
| 12, 2 times               | 0.0                         | 0.0                  | 100.0                       | 100.0                     |
| 24, honest noise          |                             |                      | 32.2                        | 4.1                       |
| 24, 1.25 times            | 3.9                         | 24.3                 | 81.7                        | 22.2                      |
| 24, 1.5 times             | 0.0                         | 0.3                  | 98.9                        | 74.9                      |
| 24, 2 times               | 0.0                         | 0.0                  | 100.0                       | 100.0                     |

"At most" is the case in which something inflates the noise right up to the ceiling. The
numbers come from `test_documented_noise_ceiling_evidence.py`. A ceiling far above the
true noise is none.

## How Often Coarse Steps Block an Honest Study

`seal` blocks a quantity if one value fills most of a golfer's calibration shots of a
registered feature and no recording step explains it. A feature in coarse steps can look
like that by chance, and the fewer calibration shots a golfer has, the more often.
Percent of 400 simulated honest studies that `seal` blocks, for a downswing duration in
steps of 10 ms, in the draft's design of 12 blocks shared among the golfers. The columns
give the shot-to-shot standard deviation and the mean:

| Golfers | Calibration Shots per Golfer | 5 ms, 250 ms | 6 ms, 250 ms | 6 ms, 254 ms | 7 ms, 250 ms | 8 ms, 250 ms |
| ------- | ---------------------------- | ------------ | ------------ | ------------ | ------------ | ------------ |
| 1       | 432                          | 0.0 %        | 0.0 %        | 0.0 %        | 0.0 %        | 0.0 %        |
| 4       | 108                          | 0.0 %        | 0.0 %        | 0.5 %        | 0.0 %        | 1.8 %        |
| 6       | 72                           | 0.0 %        | 0.0 %        | 0.8 %        | 0.5 %        | 5.8 %        |
| 12      | 36                           | 2.2 %        | 1.2 %        | 3.8 %        | 2.8 %        | 12.0 %       |

(`test_coarse_feature_rates.py::test_the_documented_rates_of_honest_studies`.) In steps
of 1 ms none of the simulated studies was blocked
(`::test_a_fine_step_blocks_no_honest_study`). None of any design was blocked after the
held-out data were read.

The other end is a feature that varies far less than its step. If fewer than about one
shot in ten differs from the most frequent value of its shaft, the feature is judged by
the difference between the shafts alone, and it is blocked if there is none. That needs no
small number of shots: with one golfer and 432 shots a standard deviation of
3.3 ms blocks 3.5 % of the studies, and one of 2.5 ms 100.0 %
(`::test_a_feature_far_below_its_step_is_blocked_with_one_golfer_too`).

The limit behind these rates, 1.5 times the smallest distances, was kept. A limit of 2.5
blocked no honest study of this grid, but found a value copied into 60 to 80 % of the
rows less often: with one golfer in 20 to 82 of 100 columns instead of 54 to 100
(`::test_a_wider_limit_finds_fewer_copied_columns`).
