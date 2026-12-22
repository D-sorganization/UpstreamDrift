# UD-I-07: Make the Rust Kalman Kernel a Zero-Phase Smoother Like the Python Path, and Test Parity Against It

| Field                    | Value                                                                                                         |
| ------------------------ | ------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-I-07`                                                                                                     |
| Severity                 | Medium                                                                                                        |
| Category                 | numerical-method                                                                                              |
| Auditor Confidence       | Confirmed-Reproduced                                                                                          |
| Independent Verification | Confirmed by independent verifier                                                                             |
| Domain                   | [UD-I](../domains/UD-I.md) — Motion Capture, Signal Processing, Force Plates, Pose Estimation and Capture Rig |
| Suggested Issue Template | Physics                                                                                                       |
| Suggested Labels         | `physics`, `needs-triage`                                                                                     |
| Size                     | S                                                                                                             |
| Suggested Assignee       | Low-level agent                                                                                               |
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

Built the Rust wheel from a copy of the crate and called the public `apply_filter` with default noise settings. For a 2 Hz sine at 100 Hz the wheel path lags 25.5 ms with gain 0.929; the Python path lags 0.0 ms with gain 0.864; the largest difference is 0.293 of the amplitude. The lag is 26.6 ms at 1 Hz and 20.2 ms at 5 Hz. The repository's Rust parity and Kalman test files both pass with the wheel installed (19 tests), so they do not detect the divergence. The "Python reference" in the parity test is a forward-only loop written inside the test. **Severity lowered to Medium:** Kalman is an optional filter. The default is Butterworth, and no shipped code selects Kalman; a user has to request it.

## Locations

- `rust_core/upstream-mocap-preproc/src/filter.rs` (lines 597-598, 597-618)
- `rust_core/upstream-mocap-preproc/tests/generate_parity_filter.py`

## Problem

`FilterType.KALMAN` dispatches to the Rust kernel when the wheel is installed and to
`_kalman_filter_python` otherwise. The Python implementation is a steady-state forward filter followed by a
Rauch–Tung–Striebel backward pass (a zero-phase smoother). The Rust kernel is a forward-only, causal filter
with a time-varying gain. They are different estimators: the Rust output lags the signal. The test named
`test_kalman_matches_python_reference` compares the Rust kernel with a forward-only loop written inline in
the test, not with the repository's Python implementation, so it passes.

## Evidence

`filter.rs:597-598`, `:608-616`:

```rust
/// 1D random-walk Kalman filter matching the Python `_kalman_filter`
/// implementation (state-dim 1, measurement-dim 1, F=H=I, Q, R, P0=1).
...
    for (t, &z) in x.iter().enumerate() {
        // Predict: state stays (F=I), P += Q
        p += q;
        // Update with measurement z
        let k = p / (p + r);
        state += k * (z - state);
        p *= 1.0 - k;
        out[t] = state;
    }
```

`test_rust_parity.py:102`, `:111-118`:

```python
    """1D random-walk Kalman: compare against an inline Python equivalent."""
...
            state = x[0]
            p = 1.0
            for t, z in enumerate(x):
                p += q
                k = p / (p + r)
                state = state + k * (z - state)
                p = (1.0 - k) * p
                ref[t, i, j] = state
```

Reproduction: `rs_probe2/` links the repository crate and prints `kalman_1d` for a 2 Hz unit sine at 100 Hz
(Q = 1e-3, R = 1e-2); `../evidence/UD-I/r14_kalman_rust_vs_python.py.txt` runs `_kalman_filter_python` on the same signal.
Actual output:

```
Rust wheel importable in this env: False
input 2 Hz sine @100 Hz, Q=1e-3, R=1e-2
  Python production path (_kalman_filter_python): gain=0.864 lag=+0.0 ms
  Rust kalman_1d (what apply_filter dispatches to with the wheel): gain=0.929 lag=+25.5 ms
  max |Rust - Python| = 0.293 (signal amplitude 1.0); RMSE = 0.199
```

## Why It Is Wrong

A causal filter delays the signal; a fixed-interval smoother does not. A 25 ms delay at 2 Hz is 18° of phase,
and at downswing speeds (hands ≈ 10 m/s) 25 ms is 25 cm of position. Results must not depend on which
backend happens to be installed, and a parity test must compare against the implementation it claims parity
with.

## Impact

Event timing, velocities and anything synchronised with other channels (force plates, club data) shift when
the wheel is present. Existing regression baselines produced on one backend do not hold on the other.

## Fix Specification

1. Rust `kalman_1d`: implement the same algorithm as `_kalman_filter_python` — steady-state posterior
   variance `p = 0.5 * (-q + sqrt(q*q + 4*q*r))`, prior `p_prior = p + q`, gain `k = p_prior / (p_prior + r)`,
   forward pass `x[t] = x[t-1] + k * (z[t] - x[t-1])` initialised at `z[0]`, then backward pass
   `xs[t] = x[t] + c * (xs[t+1] - x[t])` with `c = p / p_prior`. Read `_kalman_filter_python` and mirror its
   exact initialisation and edge handling; update the doc comment.
2. Replace the body of `test_kalman_matches_python_reference` with a comparison against
   `filter_mod._kalman_filter_python(data, q, r)` at `rtol=1e-9`.
3. Add a parity fixture to `rust_core/upstream-mocap-preproc/tests/` generated from the Python function
   (extend `generate_parity_filter.py`).
4. Until the rebuilt wheel ships, make `_kalman_filter` in `filter.py` call the Python implementation
   unconditionally (remove the Rust branch), so both installations agree.
5. Do **not** change the Python smoother to a causal filter, and do **not** relax the parity tolerance.

## Tests to Add

- The corrected parity test above (wheel required).
- `tests/unit/motion_pipeline/preprocessing/test_kalman_zero_phase.py` (no wheel needed): a 2 Hz sine through
  `apply_filter(..., FilterType.KALMAN)` has phase lag below 0.5 ms and the output of the time-reversed input
  equals the time-reversed output to 1e-9 away from the ends.

## Acceptance Criteria

- [ ] `rs_probe2` output and the Python path agree to 1e-9 on the sine test.
- [ ] No test compares the Rust kernel with a re-implementation local to the test file.

## Size and Dependencies

S (Rust rebuild required). Independent.

## Reproduction Scripts

- [`r14_kalman_rust_vs_python.py.txt`](../evidence/UD-I/r14_kalman_rust_vs_python.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
