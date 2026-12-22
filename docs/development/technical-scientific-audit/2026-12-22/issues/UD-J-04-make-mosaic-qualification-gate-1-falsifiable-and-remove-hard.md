# UD-J-04: Make MOSAIC Qualification Gate 1 Falsifiable and Remove Hard-Coded Gate Inputs

| Field                    | Value                                                                                                   |
| ------------------------ | ------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-J-04`                                                                                               |
| Severity                 | High                                                                                                    |
| Category                 | validation-gap                                                                                          |
| Auditor Confidence       | Confirmed-Reproduced                                                                                    |
| Independent Verification | Confirmed by independent verifier                                                                       |
| Domain                   | [UD-J](../domains/UD-J.md) — Estimation, Closed-Loop Null-Space Analysis, Perturbation and Optimisation |
| Suggested Issue Template | Bug                                                                                                     |
| Suggested Labels         | `bug`, `needs-triage`                                                                                   |
| Size                     | M                                                                                                       |
| Suggested Assignee       | Low-level agent                                                                                         |
| Wave                     | 1                                                                                                       |
| Depends On               | None                                                                                                    |
| Related                  | `UD-J-05`                                                                                               |
| Shares Files With        | `UD-J-05`                                                                                               |
| Owner Decision Needed    | No                                                                                                      |
| Prior Coverage           | none                                                                                                    |
| Baseline Commit          | `06eb3654b6e3`                                                                                          |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Gate 1 never failed on 20,000 random, ramp and random-walk residuals; its metric cannot exceed 1 and the threshold is 1.5. An end-to-end leave-one-trial-out run with a deliberately coarse basis (6 coefficients, 200 frames) gave tracking errors of 14 and 17 mm and a real whiteness verdict of `fail`, yet Gate 1 read `passed` at 0.90 and 0.95. The planar oracle in receipt mode reported all seven gates passed with no fit, three of them fed literal constants. Limits: the fold stores the real verdict beside the gate, and the default configuration leaves three gates unqualified, so `all_gates_passed` is false there anyway. High is kept because the gate cannot fail. **Fix-spec correction:** the proposed three-coefficient test is rejected by the fixture's degree-5 basis; use six coefficients and about 200 frames, since 60 frames still pass.

## Locations

- `src/shared/python/estimation/mosaic/jerk_whiteness.py` (lines 156)
- `src/shared/python/estimation/mosaic/leave_one_trial_out.py` (lines 356-360, 398, 88)
- `src/shared/python/estimation/mosaic/planar_oracle.py` (lines 106-125, 106-126)
- `src/shared/python/estimation/mosaic/qualification_gates.py` (lines 54-96, 57)
- `tests/unit/estimation/mosaic/test_planar_oracle.py` (lines 28)

## Problem

Three separate defects make "all qualification gates passed" unfalsifiable for part of the gate set.
(a) `check_kinematic_whiteness` compares an autocorrelation metric with a default threshold of 1.5; an
autocorrelation magnitude cannot exceed 1, so the gate always passes. (b) Leave-one-trial-out passes
`abs(lag-1 autocorrelation)` with `whiteness_threshold = 1.5`, and discards the real verdict of
`evaluate_whiteness_gate` from `all_gates_passed`. (c) `PlanarConformanceOracle.run_conformance` calls three of
the seven gates with literal constants and, when it reads the committed receipt, checks physical consistency
on the ground-truth parameters instead of fitted ones.

## Evidence

`qualification_gates.py:57`, `:76`, `:82`:

```python
    threshold: float = 1.5,
...
            metric = float(np.max(np.abs(residual_autocorr[1:])))
...
    passed = metric <= threshold
```

`leave_one_trial_out.py:356-360`:

```python
    whiteness_metric = (
        abs(whiteness_res.autocorrelation_lag1)
        if whiteness_res.status in ("pass", "fail")
        else None
    )
```

`planar_oracle.py:106-125`:

```python
        fitted_parameters = (
            fit_report.fit.parameters if fit_report is not None else np.array(TRUE_PI)
        )
...
            check_kinematic_whiteness(whiteness_metric=1.0),
            check_declared_discrepancy(
                sigma_tau=0.2, basis_accel_error=0.01, mass_scale=2.3
            ),
...
            check_cross_trial_consistency(modes=(0.999,)),
```

`../evidence/UD-J/run.sh.txt r08_gates.py`:

```
LeaveOneTrialOutConfig.whiteness_threshold default = 1.5
  |lag-1 autocorrelation| = 0.99 -> passed: Kinematic whiteness metric 0.990 <= threshold 1.500
  |lag-1 autocorrelation| = 1.00 -> passed: Kinematic whiteness metric 1.000 <= threshold 1.500
  residual_autocorr=[1, .999, .998, .997] (default threshold) -> passed | Kinematic whiteness metric 0.999 <= threshold 1.500
PlanarConformanceOracle.run_conformance(use_committed_receipt=True):
  fit_report is None (no fit was run): True | all_gates_passed = True
  kinematic_whiteness        passed   metric=1.0 threshold=1.5 | Kinematic whiteness metric 1.000 <= threshold 1.500
  declared_discrepancy       passed   metric=0.2 threshold=0.023 | Declared sigma_tau 0.200 >= floor 0.023
  physical_consistency       passed   metric=None threshold=None | Planar parameters are physically consistent
  cross_trial_consistency    passed   metric=0.999 threshold=0.95 | Cross-trial first mode explains 99.9% >= 95.0%
```

(The other three gates — observability, open-loop replay, closed-loop effort — report measured metrics.)
Refutation attempt: the fold receipt does store `held_out_whiteness_status` (`leave_one_trial_out.py:398`), so
the real verdict is recorded, but `all_gates_passed` (`:397`, aggregated at `:463`) does not use it. The oracle
test asserts `report.all_gates_passed is True` (`test_planar_oracle.py:28`).

## Why It Is Wrong

A gate whose metric is bounded below its threshold is not a test. The gate docstring states the intent
("whitened marker residual RMS must be within a declared factor of 1 and uncorrelated in time"): 1.5 is an RMS
factor, applied to the wrong quantity. Constants passed to a gate are assertions, not measurements; the fleet
rule "Work You Cannot Execute: Defer It, Never Fake It" requires such gates to read `UNQUALIFIED`.

## Impact

`LeaveOneTrialOutReport` and `ConformanceReport.all_gates_passed` overstate qualification: an under-resolved
kinematic basis (the failure Gate 1 exists to catch) cannot fail the fold, and the planar oracle reports seven
passes when four were measured. Any evidence document that cites these booleans inherits the overstatement.

## Fix Specification

1. `qualification_gates.check_kinematic_whiteness`: change the signature to
   `(rms: float | None, max_abs_autocorr: float | None, *, rms_bounds=(0.6, 1.6), max_autocorr=0.25)`; pass
   only if `rms_bounds[0] <= rms <= rms_bounds[1]` and `max_abs_autocorr <= max_autocorr`; `UNQUALIFIED` if
   either input is `None`. Keep the old keyword `whiteness_metric` for one release with a
   `DeprecationWarning` that maps it to `max_abs_autocorr` and requires `threshold <= 1.0`
   (raise `ValueError` otherwise).
2. `leave_one_trial_out._evaluate_single_fold`: pass `rms=whiteness_res.rms` and
   `max_abs_autocorr=whiteness_res.details["max_abs_autocorr"]` (the per-channel maximum, already computed
   at `jerk_whiteness.py:156`).
   Replace `LeaveOneTrialOutConfig.whiteness_threshold` by `whiteness_max_autocorr: float = 0.25` and
   `whiteness_rms_bounds: tuple[float, float] = (0.6, 1.6)`; validate `0 < max_autocorr <= 1`.
3. `planar_oracle.run_conformance`: compute the whiteness inputs from the fit (`evaluate_whiteness_gate` on
   each trial's marker residual at the fitted solution); compute `basis_accel_error` with
   `jerk_whiteness.compute_basis_acceleration_error` on the fixture's analytic trajectory and take
   `sigma_tau` and `mass_scale` from the fixture priors; compute the cross-trial mode fractions from the
   fitted inputs (SVD of the stacked per-trial torque matrix). When `use_committed_receipt=True` and the
   receipt lacks a quantity, call the gate with `None` so it reports `UNQUALIFIED`; never substitute
   `TRUE_PI` for fitted parameters (store fitted parameters in the receipt, or return `UNQUALIFIED`).
4. Regenerate the committed receipt through the repository's own generator after step 3 and commit it in the
   same PR; do not hand-edit it.
5. Update `tests/unit/estimation/mosaic/test_planar_oracle.py` to assert each gate's `metric_value` is not
   one of the former literals.

## Tests to Add

`tests/unit/estimation/mosaic/test_qualification_gates.py`:

- `test_whiteness_gate_fails_on_correlated_residual`: `max_abs_autocorr=0.9, rms=1.0` → `FAILED`.
- `test_whiteness_gate_fails_on_rms`: `rms=2.5, max_abs_autocorr=0.0` → `FAILED`.
- `test_whiteness_threshold_above_one_rejected`.
  `tests/unit/estimation/mosaic/test_leave_one_trial_out.py::test_fold_fails_when_basis_under_resolved`: a
  3-coefficient basis on the planar fixture yields `all_gates_passed is False`.
  `tests/unit/estimation/mosaic/test_planar_oracle.py::test_receipt_mode_is_unqualified_without_fit_quantities`.

## Acceptance Criteria

- [ ] No call site passes a literal number as a gate metric.
- [ ] Gate 1 fails for an AR(1) residual with ρ = 0.9.
- [ ] Receipt mode never evaluates physical consistency on `TRUE_PI`.
- [ ] `all_gates_passed` is `False` whenever `held_out_whiteness_status == "fail"`.

## Size and Dependencies

M (about 300 lines). Independent of UD-J-05, but do both in the same release so Gate 1 and the whiteness
gate use the same per-channel rule.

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
