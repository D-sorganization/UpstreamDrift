# UD-J-02: Replace the CV-Based Robustness Score With a Measure That Responds to Disturbance Size

| Field                    | Value                                                                                                   |
| ------------------------ | ------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-J-02`                                                                                               |
| Severity                 | Medium                                                                                                  |
| Category                 | scientific-accuracy                                                                                     |
| Auditor Confidence       | Confirmed-Reproduced                                                                                    |
| Independent Verification | Confirmed by independent verifier                                                                       |
| Domain                   | [UD-J](../domains/UD-J.md) — Estimation, Closed-Loop Null-Space Analysis, Perturbation and Optimisation |
| Suggested Issue Template | Physics                                                                                                 |
| Suggested Labels         | `physics`, `needs-triage`                                                                               |
| Size                     | M                                                                                                       |
| Suggested Assignee       | Low-level agent                                                                                         |
| Wave                     | 2                                                                                                       |
| Depends On               | None                                                                                                    |
| Related                  | `UD-J-10`                                                                                               |
| Shares Files With        | `UD-E-10`, `UD-J-03`, `UD-J-10`, `UD-J-11`                                                              |
| Owner Decision Needed    | No                                                                                                      |
| Prior Coverage           | none                                                                                                    |
| Baseline Commit          | `06eb3654b6e3`                                                                                          |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Ran both analyser base classes with an independent two-joint closed-form plant and 300 trials. The score was 1.0000 with no noise but 0.8507 at amplitude 1e-9 and 0.8504 at 1e-3, so it jumps as soon as any noise exists. At the default 0.1 it was 0.8208. Tracking-error variation stayed at 0.524 for every amplitude; the constant depends on the plant. Shifting the energy zero by −3 J or +100 J moved the score from 0.769 to 0.238 or 0.802. The score is not entirely insensitive: it falls to 0.67 at amplitude 1 and 0.64 at 3. Lowered to Medium: the shipped Cross-Engine Dashboard and `POST /analysis/cross-engine` use a different formula, and these analysers and `rank_engines` have no caller outside tests beyond package exports.

## Locations

- `src/shared/python/loop_nullspace/paired_statistics.py` (lines 15)
- `src/shared/python/perturbation/analyzer_base.py` (lines 290-301)
- `src/shared/python/perturbation/cross_engine_runner.py` (lines 700-722)
- `src/shared/python/perturbation/perturbation_base.py` (lines 314, 692-697, 770-778)
- `src/shared/python/perturbation/robustness_score.py` (lines 6-26)
- `src/shared/python/perturbation/statistics.py` (lines 13-45)

## Problem

The score is `1/(1 + mean CV)` over six scalar metrics. Two of them (`trajectory_rmse`,
`trajectory_max_deviation`) are deviation magnitudes: how far a perturbed run departs from the nominal run is
their **mean**, but the score uses only their CV, which is a constant of the noise distribution (about 0.76)
at every noise amplitude. `motion_duration` is constant (CV 0). The energy CV depends on the potential-energy
datum. A metric with zero mean is given CV 0. The score is therefore dominated by a constant and barely
moves when the disturbance changes by eight orders of magnitude; `rank_engines` sorts engines by it.

## Evidence

`perturbation_base.py:770-778`:

```python
    cv_values: list[float] = []
    for stats in metric_stats.values():
        ...
        if std > 0 and abs(mean) > 1e-12:
            cv_values.append(std / abs(mean))
        else:
            cv_values.append(0.0)
    return cv_values
```

(the `...` stands for three lines that read `std` and `mean` from `stats`).

`../evidence/UD-J/run.sh.txt r02_perturbation.py` (1-DOF double integrator with a closed-form solution, 200 trials per row):

```
amp= 0.0e+00  RS=1.0000  CV: ee_speed_final=1.67e-16, peak_ee_speed=1.67e-16, total_energy_final=1.8e-16, trajectory_rmse=0, trajectory_max_deviati=0, motion_duration=0
amp= 1.0e-09  RS=0.7957  CV: ee_speed_final=4.51e-10, peak_ee_speed=4.51e-10, total_energy_final=8.23e-10, trajectory_rmse=0.763, trajectory_max_deviati=0.777, motion_duration=0
amp= 1.0e-03  RS=0.7955  CV: ee_speed_final=0.000451, peak_ee_speed=0.000451, total_energy_final=0.000823, trajectory_rmse=0.763, trajectory_max_deviati=0.777, motion_duration=0
amp= 1.0e-01  RS=0.7779  CV: ee_speed_final=0.0452, peak_ee_speed=0.0452, total_energy_final=0.0821, trajectory_rmse=0.763, trajectory_max_deviati=0.777, motion_duration=0
gain= 1.0e-03  RS=0.7955  rmse_mean=1.887e-07  speed_std=1.204e-06
gain= 1.0e+00  RS=0.7955  rmse_mean=1.887e-04  speed_std=1.204e-03
gain= 1.0e+03  RS=0.7955  rmse_mean=1.887e-01  speed_std=1.204e+00
PE datum=    0.00  RS=0.7450  E mean=9.9094 std=2.3965
PE datum=   -2.48  RS=0.7376  E mean=7.4294 std=2.3965
PE datum=  100.00  RS=0.7659  E mean=109.9094 std=2.3965
values [-5.  5. -3.  3. -8.  8.] mean 0.0 std 5.715 -> CV used: [0.0]
```

Reading the rows: the outcome dispersion (speed CV) rises by a factor of 10⁸ between amplitude 1e-9 and
1e-1 while the score moves from 0.7957 to 0.7779; `1/(1 + (0.763 + 0.777)/6) = 0.7957` reproduces the score
from the two constant terms alone. The `gain` rows scale the plant response (nominal and perturbed alike), so
an unchanged score there is what a relative measure should give; they are shown because `rmse_mean`, the
quantity that does carry the deviation size, is not used. The `PE datum` rows are the same physical
experiment (noise 0.3) with a different zero of potential energy.

Refutation attempt: `perturbation/statistics.py:13-45` already defines `safe_cv`, which returns NaN with the
reason "cv undefined ... for a zero-centred outcome", but `_compute_cv_values` does not use it.
`loop_nullspace/paired_statistics.py:15` states "The coefficient of variation is never reported" for the
newer campaign path, so the project already rejects CV for this purpose.

## Why It Is Wrong

A robustness measure must grow worse as the same plant is disturbed harder. Here the score is 1.0000 at zero
noise, 0.7957 at amplitude 1e-9 and 0.7955 at 1e-3: a discontinuity at zero followed by a plateau. The cause
is that `SD/|mean|` of a deviation magnitude is a shape constant (for a half-normal variable
`√(π/2 − 1) ≈ 0.756`), independent of how large the deviations are. Potential energy is defined up to a
constant, so a statistic that divides by mean total energy is not physical (0.7376 to 0.7659 for one
experiment). Assigning CV 0 to a zero-mean outcome scores the most dispersed possible outcome as perfectly
robust.

## Impact

`PerturbationSummary.robustness_score` for MuJoCo, Pinocchio, MyoSuite, OpenSim (`perturbation_base`) and Drake
(`analyzer_base`), and `cross_engine_runner.rank_engines`, which sorts by it. Differences between engines or
profiles in this number mostly reflect the energy datum and sampling noise in two shape constants. The
pendulum analyzer computes its score from a single primary-metric CV
(`pendulum_simulator/pendulum_perturbation_analyzer.py:491`, outside this slice, not examined), so pendulum
and other-engine scores are also not the same quantity. These analyzers are exported library classes; no
launcher tile or API route that calls them was found by grep (see Open Questions). The newer
`run_canonical_batch` path does not use the score.

## Fix Specification

1. In `perturbation/robustness_score.py` add `compute_outcome_dispersion_index(metric_stats, reference_scales)`
   returning, per metric, a dimensionless dispersion:
   - `end_effector_speed_final`, `peak_end_effector_speed`: `SD / nominal value` (nominal run, not the
     ensemble mean);
   - final energy: use **kinetic** energy only, `SD(KE_final) / nominal KE_final`; if only total energy is
     available from an engine, omit the term and record the reason;
   - `trajectory_rmse`: `mean(trajectory_rmse) / RMS(nominal trajectory about its time mean)`;
   - `trajectory_max_deviation`: `mean / (max − min of nominal trajectory)`;
   - `motion_duration`: excluded.
2. Redefine the score as `1 / (1 + D)` with `D` the mean of the available terms. When a reference scale is
   below `1e-12`, that term is NaN with a reason string (same style as `CV_UNDEFINED_REASON` in
   `perturbation/statistics.py`) and is excluded; if every term is excluded the score is NaN, not 1.
3. Delete `_compute_cv_values` in `perturbation_base.py` and the copy at `analyzer_base.py:290-301`; both
   bases call the shared function. The nominal run is already cached (`self._nominal_result`,
   `perturbation_base.py:314`, used for `trajectory_rmse` at `:381-382`); extract its metrics once and pass
   them as `reference_scales`.
4. Store the per-metric terms, the reference scales and `noise_amplitude` alongside the score in
   `PerturbationSummary` so the number can be audited. State in the docstring of
   `compute_robustness_score` that the definition changed and that scores from earlier runs are not
   comparable.
5. Update the `rank_engines` docstring: a ranking is valid only for identical `PerturbationConfig` and the
   same nominal profile.
6. Do not keep the old formula behind a flag, and do not clamp or rescale the new score to resemble old values.

## Tests to Add

`tests/unit/perturbation/test_robustness_score_dispersion.py`, using the closed-form toy plant of
`work/UD-J/r02_perturbation.py` (linear in the torque coefficients, so `D` must be proportional to amplitude):

- `test_dispersion_proportional_to_noise_amplitude`: `D(2a)/D(a) == 2 ± 0.1` for `a = 1e-3`, 400 trials,
  fixed seed; scores at `a = 1e-6, 1e-3, 1e-1` strictly decreasing.
- `test_score_continuous_at_zero_noise`: `score(a=1e-9) > 0.999999`.
- `test_score_invariant_to_energy_datum`: adding 100 J to potential energy changes the score by < 1e-12.
- `test_zero_reference_scale_is_nan_not_robust`: a metric with nominal value 0 yields a NaN term with a
  reason, and never a contribution of 0.
- `test_both_bases_agree`: the same metric rows give the same score through `perturbation_base` and
  `analyzer_base`.

## Acceptance Criteria

- [ ] On a linear plant the dispersion index is proportional to noise amplitude (ratio 2.0 ± 0.1 when the
      amplitude doubles).
- [ ] The score tends to 1 continuously as amplitude → 0.
- [ ] No term divides by a mean of a quantity with an arbitrary datum, and no CV of a deviation magnitude
      enters the score.
- [ ] One implementation serves both analyzer bases.

## Size and Dependencies

M (about 200 lines). Do together with UD-J-10 (single analyzer base) or immediately before it.

## Reproduction Scripts

- [`run.sh.txt`](../evidence/UD-J/run.sh.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
