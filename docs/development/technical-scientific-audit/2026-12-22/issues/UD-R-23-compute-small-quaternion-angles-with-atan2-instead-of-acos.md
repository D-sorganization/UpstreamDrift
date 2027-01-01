# UD-R-23: Compute Small Quaternion Angles With `atan2` Instead of `acos`

| Field                    | Value                                                                                                                                                                                              |
| ------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-R-23`                                                                                                                                                                                          |
| Severity                 | Low                                                                                                                                                                                                |
| Category                 | numerical-method                                                                                                                                                                                   |
| Auditor Confidence       | Confirmed-Reproduced                                                                                                                                                                               |
| Independent Verification | Not independently re-verified                                                                                                                                                                      |
| Domain                   | [UD-R](../domains/UD-R.md) — Findings Still Open From the 2026-10-16 Review                                                                                                                        |
| Suggested Issue Template | Physics                                                                                                                                                                                            |
| Suggested Labels         | `physics`, `needs-triage`                                                                                                                                                                          |
| Size                     | S                                                                                                                                                                                                  |
| Suggested Assignee       | Low-level agent                                                                                                                                                                                    |
| Wave                     | 3                                                                                                                                                                                                  |
| Depends On               | None                                                                                                                                                                                               |
| Related                  | None                                                                                                                                                                                               |
| Shares Files With        | `UD-H-09`, `UD-R-16`                                                                                                                                                                               |
| Owner Decision Needed    | No                                                                                                                                                                                                 |
| Prior Coverage           | F-UD-016 (Medium) — **partly fixed**: inputs are now normalised (#13868, PR #13933); the `acos` form is unchanged. Rated Low for what remains, because the error matters only below about 1e-6 rad |
| Baseline Commit          | `06eb3654b6e3`                                                                                                                                                                                     |

## Locations

- `src/shared/python/motion_matching/_geodesic.py` (lines 91-92)
- `src/shared/python/motion_matching/club_only/path_impact_gate.py` (lines 80-82)

## Problem

The angle between two unit quaternions is computed as `2·acos(|q1·q2|)`. Near zero the dot product rounds to 1
and the angle is lost. The Frobenius variant has the same cancellation in `1 − d²`.

## Evidence

`_geodesic.py:91-92` and `:115-117`:

```python
    dots = _quaternion_abs_dot_products(q1, q2)
    return 2.0 * np.arccos(dots)
```

```python
    dots = _quaternion_abs_dot_products(q1, q2)
    frob_sq = np.maximum(0.0, 8.0 * (1.0 - dots * dots))
    return np.sqrt(frob_sq)
```

`../evidence/UD-R/repro_f016.py.txt`:

```text
  true angle    repo 2*acos   rel err     atan2 form   rel err    frobenius
     1.0e-05   9.999912e-06   8.8e-06   1.000000e-05   1.1e-11   1.4142e-05
     1.0e-07   8.940697e-08   1.1e-01   1.000000e-07   1.2e-09   1.2644e-07
     3.0e-08   0.000000e+00   1.0e+00   3.000000e-08   9.5e-10   0.0000e+00
```

## Why It Is Wrong

`acos(1 − ε)` behaves like `sqrt(2ε)`, so a rounding error of 1e-16 in the dot product becomes 1e-8 in the
angle. The half-angle `atan2` form uses the difference of the quaternions, which is computed accurately.

## Impact

Exact-match and round-trip tests can report zero error for a real difference of up to 3e-8 rad, and
finite-difference gradients taken very close to a perfect orientation match are dominated by rounding. Fit
residuals of real swings (1e-3 rad and above) are accurate to better than 1e-9 relative.

## Fix Specification

1. In `_geodesic.py` add a private helper that returns `(|q1 − s·q2|, |q1 + s·q2|)` row by row for the
   normalised inputs, with `s = +1` where `q1·q2 >= 0` and `−1` otherwise.
2. `quaternion_geodesic_angles`: return `4 * np.arctan2(minus, plus)`.
3. `rotmat_frobenius_distances`: return `2*sqrt(2) * sin(θ/2)`, where `sin(θ/2) = minus * plus / 2` for unit
   quaternions (this keeps relative accuracy at small angles).
4. Update line 8 of the module docstring, which states the `acos` formula as the convention.
5. `src/shared/python/motion_matching/club_only/path_impact_gate.py:80-82` repeats the `2·arccos` expression for
   arrays of shape `(..., 4)`. Let the helper of step 1 work along the last axis and call it there too.

## Tests to Add

In `tests/unit/motion_matching/test_geodesic.py`:

- `test_small_angles_keep_relative_accuracy` — angles `1e-3 … 1e-9` about a skew axis, `rel=1e-7`, for both functions.
- `test_angle_is_pi_for_opposite_rotation` — 180° about x gives π, `abs=1e-12`.

## Acceptance Criteria

- [ ] The new small-angle test passes and fails on the current code.
- [ ] The eleven existing tests in the module pass unchanged.

## Size and Dependencies

S. Independent.

## Reproduction Scripts

- [`repro_f016.py.txt`](../evidence/UD-R/repro_f016.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
