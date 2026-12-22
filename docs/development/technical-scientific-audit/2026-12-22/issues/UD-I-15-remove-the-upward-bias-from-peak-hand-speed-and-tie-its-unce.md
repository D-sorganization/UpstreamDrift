# UD-I-15: Remove the Upward Bias From Peak Hand Speed and Tie Its Uncertainty to the Data

| Field                    | Value                                                                                                         |
| ------------------------ | ------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-I-15`                                                                                                     |
| Severity                 | Medium                                                                                                        |
| Category                 | scientific-accuracy                                                                                           |
| Auditor Confidence       | Confirmed-Reproduced                                                                                          |
| Independent Verification | Not independently re-verified                                                                                 |
| Domain                   | [UD-I](../domains/UD-I.md) — Motion Capture, Signal Processing, Force Plates, Pose Estimation and Capture Rig |
| Suggested Issue Template | Physics                                                                                                       |
| Suggested Labels         | `physics`, `needs-triage`                                                                                     |
| Size                     | M                                                                                                             |
| Suggested Assignee       | Low-level agent                                                                                               |
| Wave                     | 2                                                                                                             |
| Depends On               | `UD-I-14`                                                                                                     |
| Related                  | None                                                                                                          |
| Shares Files With        | None                                                                                                          |
| Owner Decision Needed    | No                                                                                                            |
| Prior Coverage           | none                                                                                                          |
| Baseline Commit          | `06eb3654b6e3`                                                                                                |

## Locations

- `src/motion_capture/reconstruct/analytics.py` (lines 234-240, 43-46)

## Problem

Peak hand speed is the maximum of a speed series obtained by smoothing the mid-hands position with a fixed
assumed measurement noise (2 mm) and differentiating. Three consequences:

1. When the real joint noise is larger than 2 mm the smoother under-smooths; the maximum of a noisy,
   non-negative speed series is biased upward.
2. The reported uncertainty is `√2 · ‖σ_fit‖ · fps / 2`. It treats neighbouring fit errors as independent
   (after smoothing they are strongly correlated) and scales with frame rate, so it is 0.29 m/s at 120 fps and
   0.54 m/s at 240 fps for **noise-free** input.
3. Because the assumed noise is fixed, the reported uncertainty does not change as the real noise rises from
   0 to 5 mm, while the bias grows past it.

## Evidence

`analytics.py:234-240`:

```python
    options = smoother or SmootherOptions(
        acceleration_sigma=HAND_ACCELERATION_SIGMA,
        measurement_sigma=HAND_POSITION_SIGMA_M,
    )
    fit = smooth(hands, None, fps, options)
    velocity = np.gradient(fit.values, 1.0 / fps, axis=0)
```

`../evidence/UD-I/r07_hand_speed_bias.py.txt` (synthetic hand path with a true peak of 12.00 m/s, independent Gaussian
noise on each wrist, 20 seeds), actual output:

```
fps=120: true peak hand speed = 12.00 m/s
  joint noise sigma=   0 mm -> reported peak mean= 11.95 (bias -0.05, sd 0.00) m/s; reported uncertainty=0.29 m/s
  joint noise sigma=   5 mm -> reported peak mean= 12.26 (bias +0.26, sd 0.16) m/s; reported uncertainty=0.29 m/s
  joint noise sigma=  10 mm -> reported peak mean= 12.56 (bias +0.56, sd 0.33) m/s; reported uncertainty=0.42 m/s
fps=240: true peak hand speed = 12.00 m/s
  joint noise sigma=   0 mm -> reported peak mean= 11.99 (bias -0.01, sd 0.00) m/s; reported uncertainty=0.54 m/s
  joint noise sigma=   2 mm -> reported peak mean= 12.29 (bias +0.29, sd 0.09) m/s; reported uncertainty=0.54 m/s
  joint noise sigma=   5 mm -> reported peak mean= 12.82 (bias +0.82, sd 0.19) m/s; reported uncertainty=0.54 m/s
  joint noise sigma=  10 mm -> reported peak mean= 13.39 (bias +1.39, sd 0.41) m/s; reported uncertainty=0.75 m/s
```

(2 mm and 20 mm rows at 120 fps omitted here; full output is produced by the script.)

## Why It Is Wrong

An uncertainty must bound the error it accompanies. At 240 fps with 5 mm markerless joint noise (a realistic
level for multi-camera pose estimation) the systematic error is +0.82 m/s against a stated ±0.54 m/s, and the
error is one-sided. A faster camera makes both the bias and the stated uncertainty worse, which is the
opposite of the physical situation.

## Impact

Peak hand speed is a headline swing metric. It is over-stated by 2–10 % depending on camera rate and
reconstruction noise, with an uncertainty that does not reflect either.

## Fix Specification

1. Estimate the measurement noise from the data: call the existing `temporal.noise_estimate` on the mid-hands
   series and use `max(estimate, 0.0005)` as `measurement_sigma` unless the caller supplies `smoother`.
   Record the value used in the returned series.
2. Compute the velocity uncertainty from the smoother posterior, not from independent errors: for the central
   difference `v_i = (x_{i+1} − x_{i−1})·fps/2`, `var(v_i) = (Σ_{i+1,i+1} + Σ_{i−1,i−1} − 2Σ_{i+1,i−1})·(fps/2)²`.
   Extend `temporal._solve` (after UD-I-14) to return the second off-diagonal `Σ_{i+1,i−1}` from the same block
   solves.
3. Report the peak as the maximum of the smoothed speed and add a field `peak_hand_speed_bias_note` only if
   the Monte-Carlo test below cannot be met; do not subtract an empirical bias.
4. Do **not** hand-tune `HAND_POSITION_SIGMA_M` to fit the synthetic case.

## Tests to Add

- `tests/motion_capture/reconstruct/test_peak_hand_speed_bias.py` (fixed seeds, the generator from `r07`):
  for fps in (120, 240) and noise in (0, 2, 5, 10) mm: `|mean bias| ≤ reported uncertainty`; for zero noise
  the reported uncertainty is below 0.1 m/s; reported uncertainty increases monotonically with noise.

## Acceptance Criteria

- [ ] `r07` shows `|bias| ≤ reported uncertainty` on every row.
- [ ] Reported uncertainty for noise-free input is below 0.1 m/s at both frame rates.
- [ ] If a row cannot be met, the PR states which and why instead of widening a tolerance.

## Size and Dependencies

M. Depends on UD-I-14.

## Reproduction Scripts

- [`r07_hand_speed_bias.py.txt`](../evidence/UD-I/r07_hand_speed_bias.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
