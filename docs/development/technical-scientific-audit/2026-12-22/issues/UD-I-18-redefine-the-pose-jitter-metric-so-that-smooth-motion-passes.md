# UD-I-18: Redefine the Pose "Jitter" Metric so That Smooth Motion Passes and Empty Input Does Not

| Field                    | Value                                                                                                         |
| ------------------------ | ------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-I-18`                                                                                                     |
| Severity                 | Medium                                                                                                        |
| Category                 | validation-gap                                                                                                |
| Auditor Confidence       | Confirmed-Reproduced                                                                                          |
| Independent Verification | Not independently re-verified                                                                                 |
| Domain                   | [UD-I](../domains/UD-I.md) — Motion Capture, Signal Processing, Force Plates, Pose Estimation and Capture Rig |
| Suggested Issue Template | Bug                                                                                                           |
| Suggested Labels         | `bug`, `needs-triage`                                                                                         |
| Size                     | S                                                                                                             |
| Suggested Assignee       | Low-level agent                                                                                               |
| Wave                     | 2                                                                                                             |
| Depends On               | None                                                                                                          |
| Related                  | None                                                                                                          |
| Shares Files With        | None                                                                                                          |
| Owner Decision Needed    | No                                                                                                            |
| Prior Coverage           | none                                                                                                          |
| Baseline Commit          | `06eb3654b6e3`                                                                                                |

## Locations

- `src/shared/python/pose_estimation/validation_metrics.py` (lines 212-213, 39-40)

## Problem

`compute_temporal_jitter` defines jitter as the standard deviation of joint angular velocity over the trial
and grades it against 5 °/s ("excellent") and 15 °/s ("acceptable"). Any real movement has an angular
velocity that varies by far more than that, so every moving trial grades "poor" regardless of noise, while a
noisy but stationary joint grades "excellent". With no usable series the aggregate is 0.0 and the grade is
"excellent".

## Evidence

`validation_metrics.py:212-213`, `:224`:

```python
        omega = np.diff(angles) / dt
        jitter = float(np.std(omega))
...
    aggregate_jitter = float(np.mean(all_jitter)) if all_jitter else 0.0
```

`../evidence/UD-I/r16_validation_metrics.py.txt`, actual output:

```
smooth noise-free 90-deg/0.5-s motion -> {'per_joint': {'elbow': {'jitter_rad_s': 3.503642470737375, 'grade': 'poor'}}, 'aggregate_jitter_rad_s': 3.503642470737375, 'aggregate_grade': 'poor'}
empty input -> {'per_joint': {}, 'aggregate_jitter_rad_s': 0.0, 'aggregate_grade': 'excellent'}
stationary joint with 0.02-deg noise -> {'per_joint': {'elbow': {'jitter_rad_s': 0.054994638627005855, 'grade': 'excellent'}}, 'aggregate_jitter_rad_s': 0.054994638627005855, 'aggregate_grade': 'excellent'}
thresholds (rad/s): 0.08726646259971647 0.2617993877991494
```

## Why It Is Wrong

Jitter is high-frequency fluctuation about the underlying motion. The standard deviation of velocity measures
how much the movement speeds up and slows down, which for a golf swing is hundreds of degrees per second by
design. A metric that cannot separate signal from noise cannot grade tracking quality, and a quality grade of
"excellent" for no data is a gate that passes vacuously.

## Impact

No production caller was found in `src/` outside the module, so current exposure is limited to anyone using
the module directly; the thresholds are named `S3_TOLERANCES`, implying use as acceptance criteria.

## Fix Specification

1. Define jitter as the noise level of the angle series: `sigma = 1.4826 · MAD(Δ²θ) / √6` (the second
   difference removes constant velocity; √6 is the white-noise gain of the second difference — the same
   estimator as `motion_capture/reconstruct/temporal.noise_estimate`, which was verified). Report it in
   radians as `jitter_rad` and keep `jitter_rad_s` out of the result.
2. Set thresholds in angle units with a stated basis (for example 0.5° excellent, 1.5° acceptable) and record
   the basis in a comment; they are provisional until validated against reference data — label them so.
3. If no joint has at least 5 samples, return `aggregate_grade = "insufficient_data"` and
   `aggregate_jitter_rad = nan`.
4. Unwrap angles (`np.unwrap`) before differencing.
5. Do **not** keep the old key with new semantics.

## Tests to Add

- Smooth 90° motion, no noise → "excellent"; same motion with 2° white noise → "poor"; stationary joint with
  0.02° noise → "excellent"; empty input → "insufficient_data"; a series crossing ±π → no spike.

## Acceptance Criteria

- [ ] `r16` grades the smooth noise-free motion "excellent" and empty input "insufficient_data".
- [ ] Grade depends on noise level, not on movement speed (asserted by test).

## Size and Dependencies

S. Independent.

## Reproduction Scripts

- [`r16_validation_metrics.py.txt`](../evidence/UD-I/r16_validation_metrics.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
