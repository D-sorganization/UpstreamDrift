# UD-I-11: Correct the Zero-Lag Butterworth Cutoff for the Second Pass and Reject Cutoffs Above Nyquist

| Field                    | Value                                                                                                         |
| ------------------------ | ------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-I-11`                                                                                                     |
| Severity                 | Medium                                                                                                        |
| Category                 | numerical-method                                                                                              |
| Auditor Confidence       | Confirmed-Reproduced                                                                                          |
| Independent Verification | Not independently re-verified                                                                                 |
| Domain                   | [UD-I](../domains/UD-I.md) — Motion Capture, Signal Processing, Force Plates, Pose Estimation and Capture Rig |
| Suggested Issue Template | Physics                                                                                                       |
| Suggested Labels         | `physics`, `needs-triage`                                                                                     |
| Size                     | S                                                                                                             |
| Suggested Assignee       | Low-level agent                                                                                               |
| Wave                     | 2                                                                                                             |
| Depends On               | None                                                                                                          |
| Related                  | `UD-I-13`                                                                                                     |
| Shares Files With        | None                                                                                                          |
| Owner Decision Needed    | No                                                                                                            |
| Prior Coverage           | none                                                                                                          |
| Baseline Commit          | `06eb3654b6e3`                                                                                                |

## Locations

- `rust_core/upstream-mocap-preproc/src/filter.rs` (lines 341-343)
- `src/shared/python/motion_pipeline/preprocessing/_filter_pure_python.py` (lines 177-188, 180-188)

## Problem

The Butterworth path designs a filter at the requested cutoff and applies it forward and backward
(`filtfilt`). The second pass squares the magnitude response, so the delivered filter has −6 dB at the
requested cutoff and its −3 dB point is about 20 % lower. The biomechanics convention (Winter) is to quote
the −3 dB cutoff of the net zero-lag filter and to raise the design cutoff by the factor `1/C`,
`C = (2^(1/n) − 1)^(1/4)` for `n` passes of a second-order section. No correction is applied and the
convention is not documented. Separately, a cutoff at or above Nyquist is silently replaced by 0.99 × Nyquist
in both the Python and the Rust implementation.

## Evidence

`_filter_pure_python.py:180-188`:

```python
        # Ensure cutoff is valid
        if normalized_cutoff >= 1.0:
            normalized_cutoff = 0.99

        b, a = butter(order, normalized_cutoff, btype="low")

        # Apply filter to every (marker/keypoint, xyz) slice at once
        # instead of one scipy call per slice (issue #8924).
        return filtfilt(b, a, data, axis=0)
```

`filter.rs:341-343`:

```rust
    if normalized >= 1.0 {
        normalized = 0.99;
    }
```

Reproduction `../evidence/UD-I/r01_filter_cutoff.py.txt`. Actual output:

```
gain at nominal cutoff fc=12 Hz : 0.5 (a -3 dB filter gives 0.7071)
actual -3 dB frequency          : 9.66 Hz  ratio 0.805
Winter C for 2 passes (2^(1/2)-1)^(1/4): 0.8022
corrected design fc_adj         : 14.891 Hz -> |H|^2 at 12 Hz = 0.7071
default cutoff=6 Hz @120 fps -> actual -3 dB at 4.828 Hz
cutoff 500 Hz at fps 100 (above Nyquist) accepted silently; rms change: 0.0678
```

## Why It Is Wrong

For an order-`n` Butterworth applied twice, `|H|⁴ = 1/2` at `Ω = Ωc·(√2 − 1)^(1/(2n))`; for `n = 2` that is
0.802 Ωc (Winter, _Biomechanics and Motor Control of Human Movement_, digital-filtering section; Robertson and
Dowling, J. Electromyogr. Kinesiol. 2003). A user who asks for the literature value "12 Hz, zero-lag
fourth-order" receives 9.66 Hz. A cutoff above Nyquist is a configuration error (usually a wrong `fps`); a
filter at 0.99 Nyquist is neither what was requested nor a no-op.

## Impact

Peak velocities and accelerations of fast segments are attenuated more than the stated cutoff implies; results
cannot be compared with published cutoffs. The honest note at `filter.py:58-60` that 6 Hz is too low for golf
understates it: the configuration default (`apply.py:53`) delivers 4.8 Hz at 120 fps.

## Fix Specification

1. Add a keyword to `apply_filter` and `FilterStep`: `cutoff_convention: Literal["zero_lag_3db",
"single_pass_design"] = "zero_lag_3db"`.
2. For `"zero_lag_3db"` compute the design cutoff in the Python facade before dispatching to either backend:
   `wc = tan(pi * fc / fs) / (sqrt(2) - 1) ** (1 / (2 * order))`, `fc_design = atan(wc) * fs / pi`.
   For `"single_pass_design"` use `fc` unchanged (current behaviour).
3. Validate before dispatch: `0 < fc_design < 0.5 * fs`, otherwise `ValueError` stating `fc`, `fs` and the
   design cutoff. Remove the Python clamp; leave the Rust clamp in place as a last-resort guard but it must be
   unreachable from Python.
4. Write to output metadata: `filter_cutoff_requested_hz`, `filter_cutoff_design_hz`, `filter_effective_order`
   (= `2 * order`), `filter_convention`.
5. Document in the `apply_filter` docstring that `order` is the per-pass order.
6. This changes numerical output for existing configurations. Regenerate affected golden files only after
   confirming each difference is the expected bandwidth change, and record it in the change fragment. Do
   **not** change any test tolerance.
7. Update the design-manual QMD section on filtering in the same change.

## Tests to Add

- `tests/unit/motion_pipeline/preprocessing/test_butterworth_cutoff.py`: for `(fs, fc, order)` in
  `(240, 12, 2)`, `(120, 6, 2)`, `(1000, 50, 4)`, the steady-state gain of a sine at `fc` is `0.7071 ± 0.002`
  with the default convention and `0.5 ± 0.002` with `"single_pass_design"`; `fc >= fs/2` raises; metadata
  fields present.

## Acceptance Criteria

- [ ] `../evidence/UD-I/r01_filter_cutoff.py.txt` prints `gain at nominal cutoff fc=12 Hz : 0.7071`.
- [ ] A cutoff at or above Nyquist raises in both backends' Python entry point.
- [ ] Both conventions are selectable and recorded in metadata.

## Size and Dependencies

S. Coordinate with UD-I-13 (the resample anti-alias filter should use the same helper).

## Reproduction Scripts

- [`r01_filter_cutoff.py.txt`](../evidence/UD-I/r01_filter_cutoff.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
