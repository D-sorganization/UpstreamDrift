# UD-K-05: Compute X-Factor Stretch and Transition Time From Swing Events and Unwrap Yaw in the Spinal Analyzer

| Field                    | Value                                                                                               |
| ------------------------ | --------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-K-05`                                                                                           |
| Severity                 | Medium                                                                                              |
| Category                 | implementation-bug                                                                                  |
| Auditor Confidence       | Confirmed-Reproduced                                                                                |
| Independent Verification | Not independently re-verified                                                                       |
| Domain                   | [UD-K](../domains/UD-K.md) — Biomechanics, Anthropometrics, Joint Angles, Spine, Injury and Lifting |
| Suggested Issue Template | Bug                                                                                                 |
| Suggested Labels         | `bug`, `needs-triage`                                                                               |
| Size                     | M                                                                                                   |
| Suggested Assignee       | Low-level agent                                                                                     |
| Wave                     | 2                                                                                                   |
| Depends On               | None                                                                                                |
| Related                  | `UD-K-09`                                                                                           |
| Shares Files With        | `UD-K-03`, `UD-K-09`, `UD-K-12`, `UD-K-13`, `UD-K-15`                                               |
| Owner Decision Needed    | No                                                                                                  |
| Prior Coverage           | none                                                                                                |
| Baseline Commit          | `06eb3654b6e3`                                                                                      |

## Locations

- `src/shared/python/biomechanics/metric_definitions/xfactor_kinematic_sequence.py`
- `src/shared/python/biomechanics/x_factor_literature.py`
- `src/shared/python/injury/injury_risk.py` (lines 233)
- `src/shared/python/injury/spinal_load_analysis.py` (lines 487-502, 617-618)
- `src/shared/python/spine/golf_terms.py` (lines 170-178, 178)

## Problem

`SpinalLoadAnalyzer._compute_x_factor` has three defects that feed its risk bands.

1. "Transition duration" is the time from peak X-factor to the _last sample of the recording_. It measures how long the capture kept running, not anything about the swing. The fallback `else 0.25` can never execute because `len(time) > peak_idx` is always true.
2. "X-factor stretch" is the largest absolute X-factor anywhere in the record, including the follow-through. That is the peak X-factor, not the stretch (see UD-K-09).
3. The legacy Euler-yaw variant subtracts two yaw angles without wrapping. When either yaw crosses ±180° the difference jumps by 360°.

## Evidence

`spinal_load_analysis.py:487-502`:

```python
        # Find peak (maximum separation)
        peak_idx = np.argmax(np.abs(x_factor_angle))
        x_factor_stretch = np.abs(x_factor_angle[peak_idx])
        x_factor_stretch_time = time[peak_idx]

        # Calculate rate of change (derivative)
        dt = np.mean(np.diff(time)) if len(time) > 1 else 0.001
        x_factor_rate = np.gradient(x_factor_angle, dt)
        separation_rate = np.max(np.abs(x_factor_rate))

        # Estimate transition duration (from peak X-factor to impact)
        # Impact is typically when club is vertical (near end of motion)
        # Approximate as time from peak to end
        transition_duration = (
            time[-1] - x_factor_stretch_time if len(time) > peak_idx else 0.25
        )
```

`golf_terms.py:178`: `return np.degrees(yaw_t - yaw_p)`.

`spinal_load_analysis.py:617-618`: `if x_stretch >= self.X_FACTOR_HIGH or trans_time <= self.TRANSITION_HIGH:` / `result.x_factor_risk = SpinalRiskLevel.CRITICAL` (with `TRANSITION_HIGH = 0.15` s at `:218`).

Reproduction (`../evidence/UD-K/spinal_xfactor_check.py.txt`; one synthetic swing, X-factor 36° at the top, 42° at 0.97 s, impact at 1.05 s; only the length of the recording changes):

```
record length 1.10 s: analyzer x_factor_stretch= 41.8 deg at t=0.97 s, transition_duration=0.13 s, x_factor_risk=CRITICAL; repo Cheetham stretch=5.8 deg (top 36 -> max 42)
record length 1.25 s: analyzer x_factor_stretch= 41.8 deg at t=0.97 s, transition_duration=0.28 s, x_factor_risk=CAUTION; repo Cheetham stretch=5.8 deg (top 36 -> max 42)
record length 1.60 s: analyzer x_factor_stretch= 41.8 deg at t=0.97 s, transition_duration=0.63 s, x_factor_risk=SAFE; repo Cheetham stretch=5.8 deg (top 36 -> max 42)
record length 3.00 s: analyzer x_factor_stretch= 41.8 deg at t=0.97 s, transition_duration=2.03 s, x_factor_risk=SAFE; repo Cheetham stretch=5.8 deg (top 36 -> max 42)
wrapped yaw, true separation 30.0 deg everywhere: min=-330.0 max=30.0 x_factor_stretch=330.0 deg, separation_rate=45000 deg/s
```

## Why It Is Wrong

The same swing is graded CRITICAL, CAUTION or SAFE depending only on when the operator stopped recording. A transition time must be the interval between two swing events (peak separation to impact, or top to impact). Angles are defined modulo 360°; a difference of two wrapped angles must be wrapped to (−180°, 180°] or, for a time series, unwrapped, before taking magnitudes and derivatives. A 330° pelvis–thorax separation is anatomically impossible and the derived 45,000 deg/s rate is an artefact.

## Impact

Every `SpinalLoadResult.x_factor_risk` and the `overall_risk` that takes the maximum over categories; the "Rapid transition" recommendation (`:742-746`); and `InjuryRiskScorer`, which reads `x_factor.x_factor_stretch` (`injury_risk.py:233`). No caller of `SpinalLoadAnalyzer` exists in `src/` outside `injury/`, so the exposure today is library use and the example function.

## Fix Specification

1. Add optional keyword arguments `top_idx: int | None = None` and `impact_idx: int | None = None` to `SpinalLoadAnalyzer.analyze` and pass them to `_compute_x_factor`.
2. In `_euler_yaw` (`golf_terms.py:170-178`) keep the registered legacy term bit-for-bit (it is versioned `_legacy_v1`) and register a new term `x_factor_euler_yaw_v2` that returns `np.degrees(np.unwrap(yaw_t - yaw_p))` for series input (NaN-preserving, as `turn._unwrap_with_nan` does) and the wrapped difference for a scalar. Add it to `biomechanics/x_factor_literature.py::_VARIANTS` with the same family as the legacy term. Switch `_compute_x_factor` to the new term.
3. When both indices are given: `x_factor_at_top = xf[top_idx]`; search `xf[top_idx:impact_idx + 1]` for the maximum in the sign of `xf[top_idx]`; `x_factor_peak = |that maximum|`; `x_factor_stretch = max(0, x_factor_peak - |x_factor_at_top|)` using `compute_cheetham_xfactor_stretch` from `biomechanics/metric_definitions/xfactor_kinematic_sequence.py` on `sign * xf`; `transition_duration = time[impact_idx] - time[peak index]`.
4. When the indices are not given: set `transition_duration = float("nan")` and `x_factor_stretch = float("nan")`, keep `x_factor_peak` over the whole record, and make `_assess_risk` skip any comparison whose operand is NaN (the X-factor band then depends on `x_factor_peak` only). Remove the dead `else 0.25`.
5. Add `x_factor_peak` to `XFactorMetrics`; compare `X_FACTOR_SAFE/CAUTION/HIGH` (45/55/65°) with `x_factor_peak`, since those numbers are peak-separation magnitudes. Update `injury_risk.py:233` to read `x_factor_peak`.
6. Compute `x_factor_rate` with `np.gradient(x_factor_angle, time)` (real sample times), not a mean `dt`.
7. Update the `create_example_analysis` helper and the module docstring. Do not change the band values.

## Tests to Add

In `tests/unit/injury/test_unit_spinal_load_analysis.py`:

- `test_transition_duration_independent_of_record_length` — the synthetic swing above with `top_idx`/`impact_idx`: identical `transition_duration == pytest.approx(0.08, abs=0.005)` and identical `x_factor_risk` for record lengths 1.10, 1.60 and 3.00 s.
- `test_stretch_is_increase_after_top` — `x_factor_stretch == pytest.approx(5.8, abs=0.3)` and `x_factor_peak == pytest.approx(41.8, abs=0.3)`.
- `test_without_events_transition_is_nan_and_not_scored`.
- `tests/shared/python/spine/test_golf_terms.py::test_euler_yaw_v2_unwraps` — constant 30° separation with both yaws passing through 180°: all values within 1e-9 of 30.

## Acceptance Criteria

- [ ] `x_factor_risk` is identical for the same swing recorded for different durations.
- [ ] A constant true separation gives a constant X-factor for any absolute heading.
- [ ] `x_factor_stretch` equals the repository's Cheetham definition when events are supplied.
- [ ] `x_factor_euler_yaw_legacy_v1` output is unchanged (regression test on the old values).

## Size and Dependencies

M (about 200 lines with tests). Shares the naming decision with UD-K-09; do UD-K-09 first or together.

## Reproduction Scripts

- [`spinal_xfactor_check.py.txt`](../evidence/UD-K/spinal_xfactor_check.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
