# UD-B-09: Make the Inverse-Dynamics Finite Differences Second-Order on Non-Uniform Time Grids and Reject Degenerate Timestamps

| Field                    | Value                                                                                                    |
| ------------------------ | -------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-B-09`                                                                                                |
| Severity                 | Medium                                                                                                   |
| Category                 | numerical-method                                                                                         |
| Auditor Confidence       | Confirmed-Reproduced                                                                                     |
| Independent Verification | Not independently re-verified                                                                            |
| Domain                   | [UD-B](../domains/UD-B.md) — Dynamics Kernels: Spatial Algebra, Screw Theory, ZTCF/ZVCF, Pendulum Models |
| Suggested Issue Template | Physics                                                                                                  |
| Suggested Labels         | `physics`, `needs-triage`                                                                                |
| Size                     | M                                                                                                        |
| Suggested Assignee       | Low-level agent                                                                                          |
| Wave                     | 2                                                                                                        |
| Depends On               | None                                                                                                     |
| Related                  | None                                                                                                     |
| Shares Files With        | `UD-G-12`, `UD-I-21`, `UD-O-06`                                                                          |
| Owner Decision Needed    | No                                                                                                       |
| Prior Coverage           | none                                                                                                     |
| Baseline Commit          | `06eb3654b6e3`                                                                                           |

## Locations

- `rust_core/upstream-pinocchio-id/src/finite_diff.rs` (lines 4-15)
- `src/shared/python/motion_pipeline/matching/inverse_dyn_pinocchio.py` (lines 139-160, 141-143)

## Problem

The Rust kernel that prepares velocities and accelerations for Pinocchio inverse dynamics, and the Python reference it mirrors, are documented as "non-uniform-dt aware". The interior velocity is the secant `(q[i+1] - q[i-1]) / (t[i+1] - t[i-1])`, which is second-order only when the two neighbouring intervals are equal; on a non-uniform grid it is first-order. The end-point accelerations are copies of the nearest interior value, which is first-order even on a uniform grid. A zero or negative time step leaves the corresponding velocity and acceleration rows at zero with no error.

## Evidence

`finite_diff.rs:4-7` and `:14-15`:

```rust
//! array. The scheme is **non-uniform-dt aware**:
//!
//! - Interior `qdot[i]` uses centred difference over `times[i+1] - times[i-1]`.
...
//! Edge cases (zero `dt`, fewer than 2 frames) zero out the corresponding
//! row, just like the Python reference.
```

`finite_diff.rs:97-99`, `:106` and `:172-176`:

```rust
    for i in 1..n_frames.saturating_sub(1) {
        let dt = times[i + 1] - times[i - 1];
        if dt > 0.0 {
            ...
                .for_each(|o, &qn, &qp| *o = (qn - qp) / dt);
...
    // Endpoints copy nearest interior row.
    let row1 = qddot.row(1).to_owned();
    let rown2 = qddot.row(n_frames - 2).to_owned();
    qddot.row_mut(0).assign(&row1);
    qddot.row_mut(n_frames - 1).assign(&rown2);
```

Python reference (`inverse_dyn_pinocchio.py:141-143`): `dt = times[i + 1] - times[i - 1]` / `if dt > 0:` / `qdot[i] = (q[i + 1] - q[i - 1]) / dt`.

Reproduction (`../evidence/UD-B/check_finite_diff.py.txt`: 2 Hz, 1 rad sinusoid; `qdot_repo`/`qddot_repo` are line-for-line ports; `qdot_nonuniform` is the standard three-point formula):

```python
def qdot_nonuniform(q, t):
    v = qdot_repo(q, t)
    for i in range(1, len(t)-1):
        b = t[i]-t[i-1]; f = t[i+1]-t[i]
        v[i] = -f/(b*(b+f))*q[i-1] + (f-b)/(b*f)*q[i] + b/(f*(b+f))*q[i+1]
    return v
```

Output:

```text
uniform 100 Hz: max|qdot err| repo=0.0330 rad/s (0.26% of peak)  3-pt nonuniform=0.0330;  qddot repo interior err=0.207 rad/s^2 (0.13% of peak)
     endpoints: qdot err first/last = 0.0330/0.0330 rad/s; qddot err first/last = 19.766/19.766 rad/s^2
100 Hz with +-30% timestamp jitter: max|qdot err| repo=0.4050 rad/s (3.22% of peak)  3-pt nonuniform=0.0533;  qddot repo interior err=3.274 rad/s^2 (2.07% of peak)
alternating 5 ms / 15 ms (dropped/merged frames): max|qdot err| repo=0.7890 rad/s (6.28% of peak)  3-pt nonuniform=0.0248;  qddot repo interior err=6.611 rad/s^2 (4.19% of peak)
duplicate timestamp t[2]==t[3]: qddot rows 2,3 = [0. 0.]  (true ~ [-39.27153288 -39.27153288] )
```

The end-point acceleration error of 19.8 rad/s^2 is 12.5 % of the peak acceleration (157.9 rad/s^2), on a uniform grid.

## Why It Is Wrong

Taylor expansion with `b = t[i] - t[i-1]`, `f = t[i+1] - t[i]`: the secant equals `q'(t_i) + (f - b)/2 * q''(t_i) + O(h^2)`, so its leading error is proportional to the interval mismatch. The quadratic through the three points gives `q'(t_i) = -f/(b(b+f)) q[i-1] + (f-b)/(bf) q[i] + b/(f(b+f)) q[i+1]` with error `O(h^2)` — and it is the derivative of the same quadratic whose second derivative the code already uses for the acceleration, so the current velocity and acceleration are not derivatives of one interpolant. The second derivative of a three-point quadratic is constant, so copying it to the end point carries an error `h * q'''`. For a degenerate time step, returning zeros feeds `qdot = qddot = 0` to RNEA, which returns the gravity-only torque for that frame as if it were a measured result.

## Impact

For uniformly sampled motion capture the interior values are fine. For variable-rate sources (video-derived poses, records with dropped or merged frames) joint velocities are biased by a few percent of peak, and velocity-product (Coriolis/centrifugal) torque terms by roughly twice that. The first and last frame of every inverse-dynamics result carry a first-order acceleration error. Duplicate timestamps produce silently wrong torques at the affected frames.

## Fix Specification

1. Interior velocity, both kernels: replace the secant with the three-point non-uniform formula above (it reduces to the centred difference when `b == f`, so uniform-grid results do not change).
2. End-point velocity: use the one-sided three-point formula on the first/last three samples (second-order) when `n >= 3`; keep the two-point formula only for `n == 2`.
3. End-point acceleration: when `n >= 4`, use the one-sided four-point non-uniform stencil (Fornberg weights for the second derivative at the first/last node); when `n == 3`, keep the copy and document it as first-order.
4. Degenerate timestamps: return `FiniteDiffError::NonMonotonicTimes { index }` from the Rust functions and raise `ValueError` in the Python reference when any `t[i+1] - t[i] <= 0`. Remove the `.max(1e-9)` floors, which turn a duplicate end timestamp into a velocity of order 1e9 times the position difference.
5. Change both kernels in the same PR and keep the existing Python/Rust parity test green; update the module documentation so that "non-uniform-dt aware" is true.
6. Do not relax the parity tolerance between the two kernels to absorb a one-sided change.

## Tests to Add

- `rust_core/upstream-pinocchio-id/tests/finite_diff_accuracy.rs::qdot_is_second_order_on_nonuniform_grid` — `q = sin(4*pi*t)` on the alternating 5 ms/15 ms grid: max interior error < 0.05 rad/s (current: 0.789); halving every interval reduces the error by a factor between 3.5 and 4.5.
- `::qddot_endpoints_second_order` — uniform 100 Hz, same signal: end-point error < 2 rad/s^2 (current: 19.8).
- `::non_monotonic_times_rejected` — `t = [0, .01, .02, .02, .03]` returns `Err(NonMonotonicTimes)`.
- `tests/unit/motion_pipeline/matching/test_inverse_dyn_finite_diff.py` — the same three cases against the Python reference, plus `::test_uniform_grid_interior_unchanged` asserting bit-for-bit (1e-15) equality of interior velocities with the previous formula on a uniform grid.

## Acceptance Criteria

- [ ] Interior velocity error on the 5/15 ms grid is below 0.05 rad/s for the test signal and converges at second order.
- [ ] End-point acceleration error on a uniform grid is reduced by at least a factor of 10.
- [ ] Non-increasing timestamps raise in both kernels.
- [ ] Python/Rust parity test passes unchanged in tolerance.

## Size and Dependencies

M (100–400 lines across Rust, Python and tests). No dependencies.

## Reproduction Scripts

- [`check_finite_diff.py.txt`](../evidence/UD-B/check_finite_diff.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
