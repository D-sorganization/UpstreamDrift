# UD-G-09: Correct the Zero-Phase Filter Cutoff for the Second Pass

| Field                    | Value                                                                                                                |
| ------------------------ | -------------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-G-09`                                                                                                            |
| Severity                 | Medium                                                                                                               |
| Category                 | numerical-method                                                                                                     |
| Auditor Confidence       | Confirmed-Reproduced                                                                                                 |
| Independent Verification | Not independently re-verified                                                                                        |
| Domain                   | [UD-G](../domains/UD-G.md) — Motion Matching Core (Kinematic/Kinetic Match, Cost, Inverse Dynamics, Counterfactuals) |
| Suggested Issue Template | Physics                                                                                                              |
| Suggested Labels         | `physics`, `needs-triage`                                                                                            |
| Size                     | S                                                                                                                    |
| Suggested Assignee       | Low-level agent                                                                                                      |
| Wave                     | 2                                                                                                                    |
| Depends On               | `UD-G-05`                                                                                                            |
| Related                  | None                                                                                                                 |
| Shares Files With        | `UD-G-01`, `UD-G-04`, `UD-G-05`, `UD-G-06`                                                                           |
| Owner Decision Needed    | No                                                                                                                   |
| Prior Coverage           | None found.                                                                                                          |
| Baseline Commit          | `06eb3654b6e3`                                                                                                       |

## Locations

- `docs/motion_pipeline/kinetic_match.md` (lines 52)
- `src/config/kinetic_match.json` (lines 16, 6)
- `src/shared/python/motion_matching/execution/downswing.py` (lines 55-57)
- `src/shared/python/motion_matching/kinematic_smoothing.py` (lines 137-149)

## Problem

Both smoothing helpers design a Butterworth low-pass at the requested cutoff and apply it forward and backward (`filtfilt`, `sosfiltfilt`). Two passes square the magnitude response, so the response at the requested cutoff is −6 dB, not −3 dB, and the real −3 dB point is lower. The setting and the receipt record 20 Hz; the filter applied is a 17.9 Hz filter.

## Evidence

```python
# execution/downswing.py:56–57
    b, a = butter(4, cutoff_hz / (0.5 * rate))
    return np.asarray(filtfilt(b, a, q_ref, axis=0, padlen=min(60, len(q_ref) - 1)))
```

```python
# kinematic_smoothing.py:145, 149
        sos = signal.butter(order, eff_cutoff, fs=fs, btype="low", output="sos")
        ...
        q_smooth_2d = signal.sosfiltfilt(sos, q_2d, axis=0, padlen=effective_padlen)
```

Measured with the real `condition()` (the first four lines of the output under UD-G-05): at 500, 360 and 1,000 Hz sampling, the gain at the nominal 20 Hz is 0.500 (−6.02 dB) and the −3 dB point is 17.93, 17.95 and 17.92 Hz.

Refutation attempts: checked whether the cutoff is pre-divided by a correction factor anywhere before `butter` (no); checked whether the documentation defines the cutoff as the single-pass design value (`docs/motion_pipeline/kinetic_match.md:52` says only "Low-passes the reference (`cutoff_hz`)").

## Why It Is Wrong

For an order-`n` Butterworth filter applied twice, `|H(f)|² = 1 / (1 + (f/f_c)^{2n})²`. Setting this to ½ gives `f_{−3dB} = f_c · (√2 − 1)^{1/(2n)}`, which is `0.8957 · f_c` for `n = 4`. This is the standard dual-pass correction in biomechanics (Winter, _Biomechanics and Motor Control of Human Movement_, 4th ed., 2009, section on smoothing and the cutoff correction for multiple passes; Robertson and Dowling, "Design and responses of Butterworth and critically damped digital filters", _J. Electromyogr. Kinesiol._ 13, 2003).

## Impact

Every acceleration that feeds inverse dynamics is smoothed about 10% harder than the recorded provenance says. At 20 Hz the signal is passed at half amplitude where the stated cutoff implies 0.71, and accelerations weight that band by frequency squared. Results are not reproducible by someone who implements "4th-order zero-phase Butterworth at 20 Hz" from the receipt with the textbook correction. The effect is modest next to UD-G-05 but systematic and on the default path.

## Fix Specification

1. Add one shared helper, for example `motion_matching/_zero_phase.py::dual_pass_design_cutoff(cutoff_hz: float, order: int) -> float`, returning `cutoff_hz / (2 ** 0.5 - 1) ** (1 / (2 * order))`.
2. In `execution/downswing.py::condition` and `kinematic_smoothing.smooth_kinematic_trajectory`, design the filter at the corrected value so that the −3 dB point of the two-pass response equals the requested `cutoff_hz`. Clamp the design value below Nyquist as `kinematic_smoothing` already does for the request, and raise `ValueError` if the corrected value reaches Nyquist.
3. Record both numbers in the receipt: `cutoff_hz` (effective −3 dB) and `filter_design_cutoff_hz`.
4. This changes numerical results. Follow the repository rule for calculation changes: update the calculation reference and the design-manual chapter in the same change, re-generate any committed evidence that depends on the filter, and say so in the change fragment. Search for other `filtfilt` and `sosfiltfilt` calls in `src/` and list, do not silently change, the ones outside these two helpers.
5. Do **not** keep the old behaviour behind an undocumented default. If backward compatibility is needed, add an explicit `cutoff_convention: "effective" | "single_pass_design"` setting whose value is written to the receipt.

## Tests to Add

- Unit test: feed sinusoids through `condition()` and assert the gain at `cutoff_hz` is `1/√2` within 1% at 360, 500 and 1,000 Hz sampling.
- The same test for `smooth_kinematic_trajectory`.
- Unit test of `dual_pass_design_cutoff(20, 4)` against `22.33` (20 / 0.8957).

## Acceptance Criteria

- [ ] The first lines of `repro_H_filter_cutoff_and_impact.py` report an effective −3 dB cutoff of 20.0 Hz ± 0.2 Hz for a nominal 20 Hz.
- [ ] Receipts carry both the effective and the design cutoff.
- [ ] The design manual states the convention.

## Size and Dependencies

S for the code; M with the evidence regeneration. Land after UD-G-05, which edits `condition()`.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
