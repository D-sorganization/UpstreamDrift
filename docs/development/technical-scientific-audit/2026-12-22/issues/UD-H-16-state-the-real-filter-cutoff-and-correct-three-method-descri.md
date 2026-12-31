# UD-H-16: State the Real Filter Cutoff and Correct Three Method Descriptions

| Field                    | Value                                                                                                 |
| ------------------------ | ----------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-H-16`                                                                                             |
| Severity                 | Low                                                                                                   |
| Category                 | docs-vs-code                                                                                          |
| Auditor Confidence       | Confirmed-Reproduced                                                                                  |
| Independent Verification | Not independently re-verified                                                                         |
| Domain                   | [UD-H](../domains/UD-H.md) — Motion Matching Pipeline, Club-Only Matching, Loaders and Matching Tools |
| Suggested Issue Template | Bug                                                                                                   |
| Suggested Labels         | `bug`, `needs-triage`                                                                                 |
| Size                     | S                                                                                                     |
| Suggested Assignee       | Low-level agent                                                                                       |
| Wave                     | 3                                                                                                     |
| Depends On               | None                                                                                                  |
| Related                  | None                                                                                                  |
| Shares Files With        | `UD-H-01`, `UD-H-05`, `UD-H-08`, `UD-H-10`, `UD-H-14`                                                 |
| Owner Decision Needed    | No                                                                                                    |
| Prior Coverage           | none                                                                                                  |
| Baseline Commit          | `06eb3654b6e3`                                                                                        |

## Locations

- `docs/development/full_body_models/RECEIPTS.md`
- `src/shared/python/motion_matching/loaders/_align.py` (lines 25-26)
- `src/shared/python/motion_matching/loaders/_marker_clusters.py` (lines 150-154, 197)
- `src/shared/python/motion_matching/loaders/c3d_body.py` (lines 202, 6)
- `src/shared/python/motion_matching/pipeline/reference.py` (lines 164-167)

## Problem

1. The reference is smoothed with a 4th-order Butterworth applied forward and backward. The receipts and
   constants call the design frequency (12 Hz) the cutoff, but the dual pass squares the magnitude
   response: the gain at 12 Hz is −6 dB and the −3 dB point is 10.76 Hz.
2. `detect_impact_index` says "5-point central difference"; the code is a 3-point central difference.
3. `fill_short_gaps` says "natural cubic spline"; the code is a least-squares cubic polynomial
   (`np.polyfit`) through the neighbouring samples.
4. `c3d_body.py` says marker resampling is "NaN-preserving cubic"; the code is `np.interp` (linear).

## Evidence

`reference.py:165-167`: `b, a = butter(4, normalised_cutoff)` … `return filtfilt(b, a, q, axis=0, padlen=padlen)`.

`../evidence/UD-H/t14_filter.py.txt`:

```
fs=360 Hz: dual-pass gain at 12 Hz = 0.500 (-6.0 dB); -3 dB at 10.76 Hz
Winter single-pass design cutoff for a true 12 Hz dual-pass 4th-order: 13.40 Hz
```

`_marker_clusters.py:197`: `poly = np.polyfit(anchors.astype(np.float64), c[anchors], deg=order)`;
`c3d_body.py:202`: `out[:, k] = np.interp(sim_t, t_ok, c_ok, left=np.nan, right=np.nan)`.

## Why It Is Wrong

A Butterworth filter of order `n` has `|H(f)|² = 1 / (1 + (f/f_c)^(2n))`. Applying it forward and
backward gives the gain `|H|² `, which equals `1/√2` (−3 dB) where `(f/f_c)^(2n) = √2 − 1`, i.e. at
`f = f_c · (√2 − 1)^(1/(2n))` — 0.896·`f_c` for `n = 4`. This is the dual-pass cutoff correction described
for the second-order case in Winter, _Biomechanics and Motor Control of Human Movement_ (digital
filtering chapter) and generalised in Robertson and Dowling, "Design and responses of Butterworth and
critically damped digital filters", _J. Electromyogr. Kinesiol._ 13 (2003). A reader comparing "12 Hz"
with literature values assumes the −3 dB point.

## Impact

Reported cutoffs are about 10 % higher than the effective ones; method descriptions used in the design
manual would be wrong. No numerical result changes.

## Fix Specification

1. Do **not** change the filter (results and committed receipts depend on it). In `reference.py` and
   wherever the receipt writes `cutoff_hz`, add `effective_minus3db_hz = cutoff_hz * (2**0.5 - 1) ** (1 / 8)`
   and a sentence in the docstring and `RECEIPTS.md`.
2. Correct the three docstrings to describe the code as it is.

## Tests to Add

`tests/unit/motion_matching/pipeline/test_reference_filter_response.py::test_effective_cutoff_reported`
— `freqz` of the design filter squared is −3.01 ± 0.05 dB at the reported effective frequency.

## Acceptance Criteria

- [ ] Receipts carry both the design and the effective cutoff.
- [ ] The three docstrings name the method the code uses.

## Size and Dependencies

S. Independent.

## Reproduction Scripts

- [`t14_filter.py.txt`](../evidence/UD-H/t14_filter.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
