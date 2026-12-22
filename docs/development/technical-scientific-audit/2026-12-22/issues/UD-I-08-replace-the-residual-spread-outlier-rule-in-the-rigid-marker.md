# UD-I-08: Replace the Residual-Spread Outlier Rule in the Rigid Marker Fit and Let the Fit Fail

| Field                    | Value                                                                                                         |
| ------------------------ | ------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-I-08`                                                                                                     |
| Severity                 | Medium                                                                                                        |
| Category                 | numerical-method                                                                                              |
| Auditor Confidence       | Confirmed-Reproduced                                                                                          |
| Independent Verification | Partially confirmed by independent verifier (see Verification Notes)                                          |
| Domain                   | [UD-I](../domains/UD-I.md) — Motion Capture, Signal Processing, Force Plates, Pose Estimation and Capture Rig |
| Suggested Issue Template | Physics                                                                                                       |
| Suggested Labels         | `physics`, `needs-triage`                                                                                     |
| Size                     | M                                                                                                             |
| Suggested Assignee       | Senior agent or interactive session                                                                           |
| Wave                     | 2                                                                                                             |
| Depends On               | None                                                                                                          |
| Related                  | None                                                                                                          |
| Shares Files With        | None                                                                                                          |
| Owner Decision Needed    | No                                                                                                            |
| Prior Coverage           | none                                                                                                          |
| Baseline Commit          | `06eb3654b6e3`                                                                                                |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

The rejection rule is wrong as described. Over 500 random poses with six markers and 1 mm noise, 99% of fits rejected at least one good marker, 1.3 of 6 markers were used on average, 28% reported an infinite RMS, and all returned `success=True`. Collinear markers also "succeed". The returned pose suffers much less: median error 0.40° against 0.34° using all markers. **Correction:** the cited consumer does not use this code. `video_pose_pipeline.py:93` only declares an attribute set to `None`, and I found no caller of `fit_segment_pose` outside the tests. **Severity lowered to Medium** for that reason, and fix step 6 has nothing to act on. The fix also conflicts with the existing `test_outlier_detection`, which uses four collinear markers and expects success; that test must be rewritten.

## Locations

- `src/shared/python/data_io/marker_mapping.py` (lines 239-245, 279-280)
- `src/shared/python/gui_pkg/video_pose_pipeline.py` (lines 93)

## Problem

After each Kabsch fit, markers are rejected when their residual exceeds `outlier_threshold` (default 3) times
the **standard deviation of the residual magnitudes**. Residual magnitudes are positive and of similar size,
so their spread is much smaller than their level: with good data almost every marker exceeds "3 × spread" and
is rejected. With exact data the spread is rounding noise and a marker is still rejected. The loop then stops
on a mask with fewer than three inliers, the returned transform comes from an earlier iteration, and the
statistics are computed on the final mask. The result is always `success=True`, even with zero inliers and
an infinite RMS.

## Evidence

`marker_mapping.py:239-245`:

```python
            inlier_residuals = residuals[inlier_mask]
            if len(inlier_residuals) > 0:
                std = np.std(inlier_residuals)
                new_outliers = residuals > outlier_threshold * std
                if np.array_equal(new_outliers, ~inlier_mask):
                    break
                inlier_mask = ~new_outliers
```

`marker_mapping.py:279-280`:

```python
        return RegistrationResult(
            success=True,
```

Reproduction `../evidence/UD-I/r10_marker_fit.py.txt` (six markers on a rigid segment, known pose). Actual output:

```
exact rigid data (no noise)        : success=True used=5/6 outliers=[1] rms=5e-17 m fit_quality=1.000 rot_err=0.000 deg
1 mm isotropic Gaussian noise      : success=True used=1/6 outliers=[0, 1, 3, 4, 5] rms=0.000453 m fit_quality=0.956 rot_err=0.163 deg
uniform 5 mm radial displacement   : success=True used=0/6 outliers=[0, 1, 2, 3, 4, 5] rms=inf m fit_quality=0.000 rot_err=0.000 deg
1 mm noise + one 80 mm gross marker: success=True used=2/6 outliers=[0, 2, 4, 5] rms=0.000697 m fit_quality=0.933 rot_err=0.579 deg
```

In the last case the grossly wrong marker is index 2; three good markers are also discarded.

## Why It Is Wrong

An outlier test must compare each residual with the expected residual **level** (for example a robust scale
of the residuals, or a stated measurement noise), not with the spread of the levels. A pose cannot be fitted
from fewer than three non-collinear points, so a result reporting one or zero used markers cannot be a
success. The reported RMS and quality describe a subset that did not produce the returned transform.

## Impact

Reported fit quality, used-marker count and outlier list are meaningless for normal data; callers that trust
`success` cannot detect a failed registration; markers flagged as outliers are good ones.

## Fix Specification

1. Replace the rejection rule with leave-one-out pruning (prototype in `../evidence/UD-I/r15_marker_fit_proposed.py.txt`):
   compute the all-marker RMS; while more than `min_markers` (new parameter, default 4) remain and RMS exceeds
   `noise_floor_m` (new parameter, default 1e-6): for each remaining marker compute the RMS of the fit without
   it; if the best removal reduces RMS by at least `improvement_ratio` (new parameter, default 3.0), remove
   that marker and repeat; otherwise stop.
2. Always refit on the final inlier set and compute residuals, RMS, max error and condition number from that
   final fit, so that statistics and transform belong together.
3. Return `success=False` with a `message` when fewer than 3 inliers remain, when the inlier offsets are
   collinear or coincident (second singular value of the centred offsets below 1e-9 × the first), or when the
   final RMS is not finite.
4. Keep `_fit_rigid_transform` unchanged (verified correct).
5. Keep the keyword `outlier_threshold` in the signature for one release, ignore it, and emit a
   `DeprecationWarning` when a caller passes a non-default value.
6. Update `video_pose_pipeline.py:93` to check `success`.
7. Do **not** scale the threshold by `np.std` of residual magnitudes in any form.

Prototype output for the same four cases (`r15`): exact, 1 mm noise and uniform 5 mm → 6/6 used; gross marker
→ `used 5/6 outliers=[2] rms=1.30e-03 m rot_err=0.579 deg`; 0 of 500 pure-noise trials reject a marker.

## Tests to Add

- Extend `tests/unit/test_marker_mapping.py` with the four cases above: expected used-marker counts 6, 6, 6, 5;
  outlier list `[2]` in the gross case; RMS within 20 % of the injected noise level in the noise case.
- Three collinear markers → `success is False`.
- 500 seeded pure-noise trials (1 mm) → no rejection.

## Acceptance Criteria

- [ ] `../evidence/UD-I/r10_marker_fit.py.txt` reports `used=6/6` for the first three cases and `used=5/6 outliers=[2]` for
      the fourth.
- [ ] `success` is `False` for every case with fewer than three usable markers.
- [ ] Reported RMS equals the RMS of the returned transform on the reported inliers (asserted in a test).

## Size and Dependencies

M. Independent.

## Reproduction Scripts

- [`r10_marker_fit.py.txt`](../evidence/UD-I/r10_marker_fit.py.txt)
- [`r15_marker_fit_proposed.py.txt`](../evidence/UD-I/r15_marker_fit_proposed.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
