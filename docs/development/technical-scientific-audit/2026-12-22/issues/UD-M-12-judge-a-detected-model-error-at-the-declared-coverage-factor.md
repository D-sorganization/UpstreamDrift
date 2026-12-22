# UD-M-12: Judge a Detected Model Error at the Declared Coverage Factor, Not at One Sigma

| Field                    | Value                                                                                     |
| ------------------------ | ----------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-M-12`                                                                                 |
| Severity                 | Low                                                                                       |
| Category                 | scientific-accuracy                                                                       |
| Auditor Confidence       | Confirmed-Reproduced                                                                      |
| Independent Verification | Not independently re-verified                                                             |
| Domain                   | [UD-M](../domains/UD-M.md) — BunkerShot3D: Granular/Sand–Club–Ball Simulation and Its V&V |
| Suggested Issue Template | Physics                                                                                   |
| Suggested Labels         | `physics`, `needs-triage`                                                                 |
| Size                     | S                                                                                         |
| Suggested Assignee       | Low-level agent                                                                           |
| Wave                     | 3                                                                                         |
| Depends On               | None                                                                                      |
| Related                  | `UD-M-03`                                                                                 |
| Shares Files With        | None                                                                                      |
| Owner Decision Needed    | No                                                                                        |
| Prior Coverage           | None.                                                                                     |
| Baseline Commit          | `06eb3654b6e3`                                                                            |

## Locations

- `docs/bunkershot3d/transfer-qualification.md` (lines 97)
- `src/bunkershot3d/ball/qualification.py`
- `src/bunkershot3d/ball/qualification_fit.py` (lines 484-485, 519-537, 537)
- `src/bunkershot3d/vandv/validation.py` (lines 267-288, 328-334, 35-36)
- `tests/bunkershot3d/ball/test_transfer_qualification.py` (lines 556)

## Problem

`ValidationComparison` carries a coverage factor `k = 2` and `ValidationResult` an expanded uncertainty
`U = k u_val`, but no verdict uses them. As soon as `|E|` exceeds the standard (one-sigma) uncertainty
`u_val`, `statement()` says the model error "is bounded by" `E ± u_val` and "a real model error has been
detected". The launch-transfer qualification counts the same cases as `model_error_detected_count`.

## Evidence

`validation.py:329-334`:

```python
            low, high = self.model_error_interval or (0.0, 0.0)
            lines.append(
                f"  model-form error is bounded by [{low:+.4g}, {high:+.4g}] "
                f"{unit}; the interval excludes zero, so a real model error "
                "has been detected."
            )
```

`qualification_fit.py:537`:

```python
        model_error_detected_count=len(results) - noise_limited,
```

Reproduction (`../evidence/UD-M/repro_one_sigma.py.txt`): `validate()` on S = 1.75, D = 1.0, `u_exp` = 0.5, other terms zero.

```text
E = 0.75  u_val = 0.5  |E|/u_val = 1.5  U = k u_val = 1.0
noise_limited = False  E - U = -0.25
sole_depth_m: S = 1.75 m, D = 1 m, E = +0.75 m
  u_num = 0 (u_h + u_it + u_ro, simple addition), u_input = 0, u_exp = 0.5
  u_val = 0.5 m, U = 2 u_val = 1 m
  model-form error is bounded by [+0.25, +1.25] m; the interval excludes zero, so a real model error has been detected.
```

The expanded interval printed on the line above, `E ± U = [−0.25, +1.75]`, includes zero.

## Why It Is Wrong

`u_val` is a standard uncertainty. `E ± u_val` covers the model error with roughly 68 % confidence under a
Gaussian assumption, and `E ± 2 u_val` with roughly 95 %. With no model error at all, `|E| > u_val` occurs
about one time in three, so "bounded" and "detected" overstate it. The module itself defines `k` as "Two,
for approximately 95% coverage" (`validation.py:71-72`). The noise-limited test `|E| <= u_val` is V&V 20's
own criterion and is not disputed here; what is wrong is treating its complement as a detection.

## Impact

No shipped comparison reaches this branch today (the plate comparison is noise-limited). It decides the
first sentence printed when a resolving measurement arrives, and with real strokes about a third of the
noise-only cases would be counted in `model_error_detected_count`. The regime's qualified/not-qualified
decision does not use that count.

## Fix Specification

1. Add to `ValidationResult`: `expanded_model_error_interval -> (E − U, E + U) | None`, using the existing
   `expanded_uncertainty`, and `model_error_detected -> bool`, true when `u_val` is known and
   `|E| > expanded_uncertainty`.
2. In `statement()` use three branches: `|E| <= u_val`, the present noise-limited text; `u_val < |E| <= U`,
   "UNRESOLVED: |E| exceeds u_val but not U = k u_val; a model error is suggested, not established at
   k = …"; `|E| > U`, "model-form error lies in [E − U, E + U] at k = …; zero is outside that interval".
3. In `qualification_fit.py:537` count `sum(1 for r in results if r.model_error_detected)` and add
   `unresolved_count` to `RegimeVerdict` (`ball/qualification.py`), so that the three counts sum to the
   number of strokes. Set it to 0 in the other constructor (`qualification_fit.py:484-485`), add a column to
   the table (`:650-665`), correct the field description at `qualification.py:897`, and update
   `docs/bunkershot3d/transfer-qualification.md:97`. Extend
   `tests/bunkershot3d/ball/test_transfer_qualification.py:556` to the three-way sum. The existing
   expectations hold: the biased fixture at `:517` sits at `|E|/u_val` = 9.47 for all six strokes and the
   default fixture at 0.45 or less (`../evidence/UD-M/check_transfer_counts.py.txt`).
4. Change `ValidationReport.informative_results` to use `model_error_detected`.
5. Keep `noise_limited` and `model_error_interval` as they are, documented as standard-uncertainty (k = 1)
   quantities, and reword `validation.py:35-36` to match.

## Tests to Add

- `test_between_one_and_two_sigma_is_not_a_detection`: the reproduction case is not `noise_limited`, not
  `model_error_detected`, and its statement contains "UNRESOLVED".
- `test_beyond_the_expanded_uncertainty_is_a_detection`: S = 2.5, D = 1.0, `u_exp` = 0.5.
- `test_statement_names_the_coverage_factor`.

`test_a_large_error_bounds_the_model_form_error_away_from_zero` (`test_validation.py:117-122`, `E` = 60
`u_val`) stays a detection; its text assertion has to follow the new wording.

## Acceptance Criteria

- [ ] No statement or count reports a detected model error unless `|E| > k u_val`.
- [ ] The three regime counts add up to the number of strokes.
- [ ] The existing boundary test for `noise_limited` passes unchanged.

## Size and Dependencies

S. Coordinate with UD-M-03, which starts consuming these verdicts.

## Reproduction Scripts

- [`check_transfer_counts.py.txt`](../evidence/UD-M/check_transfer_counts.py.txt)
- [`repro_one_sigma.py.txt`](../evidence/UD-M/repro_one_sigma.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
