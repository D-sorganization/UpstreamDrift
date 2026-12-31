# UD-E-13: Correct the Cut-Off of the Zero-Phase Butterworth Filters or Report the Effective Value

| Field                    | Value                                                               |
| ------------------------ | ------------------------------------------------------------------- |
| Audit ID                 | `UD-E-13`                                                           |
| Severity                 | Low                                                                 |
| Category                 | numerical-method                                                    |
| Auditor Confidence       | Confirmed-Reproduced                                                |
| Independent Verification | Not independently re-verified                                       |
| Domain                   | [UD-E](../domains/UD-E.md) — OpenSim Engine Layer and Muscle Models |
| Suggested Issue Template | Physics                                                             |
| Suggested Labels         | `physics`, `needs-triage`                                           |
| Size                     | S                                                                   |
| Suggested Assignee       | Low-level agent                                                     |
| Wave                     | 3                                                                   |
| Depends On               | None                                                                |
| Related                  | None                                                                |
| Shares Files With        | `UD-E-08`                                                           |
| Owner Decision Needed    | No                                                                  |
| Prior Coverage           | none                                                                |
| Baseline Commit          | `06eb3654b6e3`                                                      |

## Locations

- `src/engines/physics_engines/opensim/python/grip_bushing_sim.py` (lines 94-115)
- `src/engines/physics_engines/opensim/python/musculoskeletal_pipeline.py` (lines 307-308, 64)
- `src/engines/physics_engines/opensim/python/musculoskeletal_swing.py` (lines 246-265, 264-265)

## Problem

Both filters design a Butterworth low-pass at the nominal cut-off and apply it forward and backward. The
double pass squares the magnitude response, so the -3 dB point of what is actually applied is lower than the
nominal value: 12.0–12.3 Hz for the "15 Hz" kinematics filter and 22.5 Hz for the "25 Hz" bushing filter.
The pipeline receipt reports the nominal 15 Hz.

## Evidence

`musculoskeletal_swing.py:264-265`: `b, a = butter(2, cutoff_hz / (fs / 2.0))` / `return {k: filtfilt(b, a, np.asarray(v, dtype=float)) for k, v in columns.items()}`

`musculoskeletal_pipeline.py:307-308`: `"kinematics low-passed at "` / `f"{cfg.cutoff_hz} Hz (zero-phase 2nd-order Butterworth)",`

Reproduction (`../evidence/UD-E/repro_units_filter.py.txt`, `scipy.signal.freqz`, squared magnitude):

```
fs=   120 Hz  butter(2, 15 Hz)+filtfilt: gain at 15 Hz = 0.5000 (-6.02 dB); actual -3 dB frequency = 12.254 Hz
fs=   240 Hz  butter(2, 15 Hz)+filtfilt: gain at 15 Hz = 0.5000 (-6.02 dB); actual -3 dB frequency = 12.089 Hz
fs=  1000 Hz  butter(2, 15 Hz)+filtfilt: gain at 15 Hz = 0.5000 (-6.02 dB); actual -3 dB frequency = 12.037 Hz
Winter correction factor (2^(1/2)-1)^(1/4) = 0.8022432629231502
butter(4, 25 Hz, fs=240)+sosfiltfilt: actual -3 dB frequency = 22.549 Hz
```

## Why It Is Wrong

For an order-`N` Butterworth applied twice, `|H|^2 = 1 / (1 + (f/fc)^(2N))` is the cascade's magnitude, which
equals `1/sqrt(2)` at `f = fc (sqrt(2) - 1)^(1/(2N))`: 0.802 `fc` for `N = 2`, 0.896 `fc` for `N = 4`
(Winter, _Biomechanics and Motor Control of Human Movement_, 4th ed., section 3.4.4.2; Robertson & Dowling 2003).

## Impact

Kinematics entering inverse dynamics and static optimisation are smoothed about 20 % more heavily than the
receipt states; second derivatives of a fast swing are attenuated accordingly. Results remain
self-consistent, so this is a reporting/reproducibility defect unless a 15 Hz bandwidth is actually required.

## Fix Specification

1. Add one helper (for example `src/shared/python/signal_utils.py` if a shared filter helper does not already
   exist — search `src/shared/python` for `filtfilt` first and reuse):
   `zero_phase_butter_wn(cutoff_hz, fs, order, passes=2)` returning the normalised design frequency
   `(2 / pi) * atan(tan(pi * cutoff_hz / fs) / (2 ** (1 / passes) - 1) ** (1 / (2 * order)))`
   (pre-warped, so the -3 dB point of the forward-backward cascade is `cutoff_hz`).
2. Use it in `smooth_kinematics` (`order = 2`) and `lowpass_trajectory` (`order = 4`).
3. Keep the receipt text but make it exact: "zero-phase (forward-backward) 2nd-order Butterworth, -3 dB at {cutoff} Hz".
4. This changes numerical outputs. Note it in the SPEC change fragment and regenerate any golden output of
   the muscle pipeline in the same PR; do not widen tolerances to absorb the change.
5. If the owner prefers to keep current numbers, the alternative fix is to leave the design as is and report
   the effective cut-off (`cutoff_hz * 0.802`) in the receipt. Choose one; do not leave the mismatch.

## Tests to Add

- `tests/unit/engines/opensim/test_zero_phase_cutoff.py`: for `fs` in `{120, 240, 1000}` build the design with
  the helper, compute `|H|^2` with `scipy.signal.freqz`, and assert it equals `1/sqrt(2)` at the nominal
  cut-off to 1e-3; filter a 15 Hz sine through `smooth_kinematics(cutoff_hz=15)` and assert the steady-state
  amplitude ratio is `0.707 +/- 0.01`.

## Acceptance Criteria

- [ ] `repro_units_filter.py` reports "actual -3 dB frequency" within 0.5 % of the nominal value, or the receipt states the effective value.

## Size and Dependencies

S. Independent.

## Reproduction Scripts

- [`repro_units_filter.py.txt`](../evidence/UD-E/repro_units_filter.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
