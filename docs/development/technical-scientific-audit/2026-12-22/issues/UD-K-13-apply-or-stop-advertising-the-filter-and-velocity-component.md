# UD-K-13: Apply or Stop Advertising the Filter and Velocity Component in the Cheetham Kinematic-Sequence Metric

| Field                    | Value                                                                                               |
| ------------------------ | --------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-K-13`                                                                                           |
| Severity                 | Low                                                                                                 |
| Category                 | docs-vs-code                                                                                        |
| Auditor Confidence       | Confirmed-By-Reading                                                                                |
| Independent Verification | Not independently re-verified                                                                       |
| Domain                   | [UD-K](../domains/UD-K.md) — Biomechanics, Anthropometrics, Joint Angles, Spine, Injury and Lifting |
| Suggested Issue Template | Bug                                                                                                 |
| Suggested Labels         | `bug`, `needs-triage`                                                                               |
| Size                     | S                                                                                                   |
| Suggested Assignee       | Low-level agent                                                                                     |
| Wave                     | 3                                                                                                   |
| Depends On               | `UD-K-05`                                                                                           |
| Related                  | None                                                                                                |
| Shares Files With        | `UD-K-05`, `UD-K-09`                                                                                |
| Owner Decision Needed    | No                                                                                                  |
| Prior Coverage           | none                                                                                                |
| Baseline Commit          | `06eb3654b6e3`                                                                                      |

## Locations

- `src/shared/python/biomechanics/grf_cop_filtering.py`
- `src/shared/python/biomechanics/metric_definitions/xfactor_kinematic_sequence.py` (lines 186-197, 69-73)
- `src/shared/python/biomechanics/x_factor_literature.py` (lines 55-59, 55-60)
- `tests/unit/biomechanics/test_x_factor_literature.py`

## Problem

`compute_cheetham_kinematic_sequence` returns a result that names a velocity component (default: swing-plane normal) and a filter (fourth-order zero-lag Butterworth, 12 Hz). The function applies neither. It takes whatever scalar series the caller passes, finds `argmax(|v|)` over the whole record, and stamps the descriptor on the result. A reader of the result is told the peaks come from 12 Hz-filtered swing-plane-normal velocities when they may be raw finite differences of any component. Two smaller points in the same family: the peak search is not restricted to the downswing, and `is_valid_sequence` is `True` for any subset of the expected segments (two segments in order count as a valid sequence). Separately, the X-factor registry marks the un-wrapped Euler-yaw difference (`x_factor_euler_yaw_legacy_v1`) as `literature_aligned=True`.

## Evidence

`xfactor_kinematic_sequence.py:186-197`:

```python
    v_comp = VelocityComponentKind(velocity_component)
    f_desc = filter_descriptor or KINEMATIC_SEQUENCE_CHEETHAM_ENTRY.filter_descriptor

    peaks: dict[str, KinematicSegmentPeak] = {}
    for seg, data in segment_velocities.items():
        v = np.asarray(data, dtype=float).reshape(-1)
        require(v.size == ts.size, f"segment '{seg}' size mismatch", (v.size, ts.size))
        idx = int(np.argmax(np.abs(v)))
        peak_t = float(ts[idx])
        peaks[seg] = KinematicSegmentPeak(
            seg, float(np.abs(v[idx])), peak_t, float(peak_t - impact_time_s)
        )
```

`x_factor_literature.py:55-59`: `"x_factor_euler_yaw_legacy_v1": XFactorVariantMeta(` … `literature_family="brown_kwon_joint_angle",` / `literature_aligned=True,`.

## Why It Is Wrong

Peak angular-velocity timing is sensitive to differentiation noise; an unfiltered marker-derived velocity can peak on a single noisy sample. Provenance metadata must describe what was done to the numbers. A whole-record search can select a follow-through or backswing peak. A sequence verdict over two segments is not the four-segment sequence the metric id names. The Euler-yaw term subtracts the third Euler angle of two segments (see UD-K-05), which is neither a joint-coordinate-system axial angle nor wrapped; calling it aligned with the Brown/Kwon joint-angle family overstates it.

## Impact

Receipts and reports that carry `filter_descriptor` or `velocity_component` from this result. No caller of the function was found in `src/` outside its own module, so current exposure is the public metric-definition API.

## Fix Specification

1. Add a parameter `already_filtered: bool = False`. When `False`, require `sample_rate >= f_desc.min_sampling_hz` (derive it from `ts`), then filter each series with `scipy.signal.butter(2, design_hz, fs=fs, output="sos")` and `sosfiltfilt`, where `design_hz = cutoff / ((2 ** 0.5 - 1) ** (1 / 4))` (two passes of a second-order filter give the fourth-order zero-lag response with the stated cutoff). Reuse `biomechanics/grf_cop_filtering.py`'s design helper rather than writing a second one. When `True`, record `filter_descriptor=None` or a descriptor with `method="caller_supplied"`.
2. Rename the returned field's meaning: `velocity_component` is "declared by caller"; add that wording to the docstring. Do not attempt projection inside this function.
3. Add optional `window: tuple[float, float] | None` (seconds) and restrict the peak search to it; default to `(top_time_s, impact_time_s + 0.05)` when the caller supplies `top_time_s`, otherwise keep the whole record and set a result flag `peak_window="full_record"`.
4. Set `is_valid_sequence` to `None` (change the type to `bool | None`) unless all segments of `expected_order` are present.
5. In `x_factor_literature.py`, set `literature_aligned=False` for `x_factor_euler_yaw_legacy_v1` and add a `non_literature_note` ("difference of the third Euler angle of two segments; not wrapped; not a joint coordinate system angle"). Update `tests/unit/biomechanics/test_x_factor_literature.py` expectations deliberately in the same PR.

## Tests to Add

In `tests/unit/biomechanics/metric_definitions/test_gm3_xfactor_kinematic_sequence.py`:

- `test_filter_is_applied` — a smooth 3 Hz bell plus a single-sample spike elsewhere: the reported peak time is the bell's, not the spike's.
- `test_partial_segment_set_has_no_verdict` — two segments: `is_valid_sequence is None`.
- `test_window_excludes_follow_through`.

## Acceptance Criteria

- [ ] The result's `filter_descriptor` is the filter that was actually applied, or says the caller supplied filtered data.
- [ ] A partial segment set never yields `is_valid_sequence is True`.
- [ ] `x_factor_euler_yaw_legacy_v1` is not labelled literature-aligned.

## Size and Dependencies

S–M (about 120 lines). After UD-K-05 (which adds the unwrapped Euler-yaw term).

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
