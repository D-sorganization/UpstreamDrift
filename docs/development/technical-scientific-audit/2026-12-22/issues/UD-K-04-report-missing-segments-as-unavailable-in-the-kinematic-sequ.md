# UD-K-04: Report Missing Segments as Unavailable in the Kinematic Sequence Instead of Zero

| Field                    | Value                                                                                               |
| ------------------------ | --------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-K-04`                                                                                           |
| Severity                 | Medium                                                                                              |
| Category                 | implementation-bug                                                                                  |
| Auditor Confidence       | Confirmed-Reproduced                                                                                |
| Independent Verification | Not independently re-verified                                                                       |
| Domain                   | [UD-K](../domains/UD-K.md) — Biomechanics, Anthropometrics, Joint Angles, Spine, Injury and Lifting |
| Suggested Issue Template | Bug                                                                                                 |
| Suggested Labels         | `bug`, `needs-triage`                                                                               |
| Size                     | M                                                                                                   |
| Suggested Assignee       | Low-level agent                                                                                     |
| Wave                     | 2                                                                                                   |
| Depends On               | None                                                                                                |
| Related                  | None                                                                                                |
| Shares Files With        | `UD-K-09`                                                                                           |
| Owner Decision Needed    | No                                                                                                  |
| Prior Coverage           | none                                                                                                |
| Baseline Commit          | `06eb3654b6e3`                                                                                      |

## Locations

- `src/shared/python/swing_comparison/metrics.py` (lines 401-424)

## Problem

When the markers for a segment are missing, `compute_kinematic_sequence` substitutes a zero vector, which gives an angular speed of exactly zero on every frame. The peak finder then returns "peak 0 deg/s at the first frame of the search window", which is the top of the backswing. Because that is the earliest possible time, a missing pelvis is sorted first, and the result says the swing was proximal-to-distal. The sibling module `swing_comparison/turn.py` states the opposite policy ("Unavailable never means zero").

## Evidence

`metrics.py:420-424`:

```python
    if left_pt is not None and right_pt is not None:
        return left_pt - right_pt

    # Fallback to zero vector
    return np.zeros((fallback_dim, 3), dtype=np.float64)
```

`metrics.py:545-550`:

```python
    if sub.size == 0 or np.all(np.isnan(sub)):
        return SegmentKinematicPeak(name, 0.0, float(t[fallback_idx]), fallback_idx)
    peak_val = float(np.nanmax(sub))
    local_idx = int(np.nanargmax(sub))
    global_idx = w_start + local_idx
    return SegmentKinematicPeak(name, peak_val, float(t[global_idx]), global_idx)
```

`metrics.py:613-614`: `order = tuple(p.name for p in peaks_sorted)` / `is_p2d = order == ("pelvis", "thorax", "lead_arm", "club")`.

Reproduction (`../evidence/UD-K/kinseq_missing_check.py.txt`; a synthetic swing whose true peak order is thorax, lead arm, pelvis, club):

```
pelvis markers present (true order thorax, arm, pelvis, club)
   order: ('thorax', 'lead_arm', 'pelvis', 'club') | is_proximal_to_distal: False | pelvis peak: 571.7 deg/s at frame 285
pelvis markers ABSENT
   order: ('pelvis', 'thorax', 'lead_arm', 'club') | is_proximal_to_distal: True | pelvis peak: 0.0 deg/s at frame 200
```

The same zero substitution exists for the thorax (`:480` `return np.zeros(len(t), dtype=np.float64), "unavailable"`), the lead arm (`:497`) and the club (`:525`).

## Why It Is Wrong

A sequence verdict is a statement about four measured peaks. With one of them unmeasured there is no verdict. Returning `True` converts absence of data into a positive finding, and `0.0 deg/s` is a physically possible value that a consumer cannot tell from a measurement. Only the thorax carries an availability flag (`thorax_proxy`); the other three segments have none.

## Impact

`compare()` and every receipt writer that calls `compute_all_metrics` publish `is_proximal_to_distal`, `order` and the four peaks. A capture without waist markers (or a model export that names them differently) reports a textbook sequence with a pelvis peak of 0 deg/s. The difference table in `_compute_scalar_metric_differences` then subtracts that zero from a real value in the other swing.

## Fix Specification

1. Add `available: bool = True` and `reason: str | None = None` to `SegmentKinematicPeak`; add them to `to_dict()` as `"available"` and `"reason"`.
2. Change `_resolve_vector` to return `None` when either side is missing, and `_segment_yaw_angular_speed`, `_lead_arm_angular_speed`, `_club_angular_speed` to return `None` in that case (`_thorax_yaw_angular_speed` returns `(None, "unavailable")`).
3. In `_extract_kinematic_peak`, accept `omega: np.ndarray | None`. For `None`, an empty window or an all-NaN window return `SegmentKinematicPeak(name, float("nan"), float("nan"), -1, available=False, reason=...)`.
4. In `compute_kinematic_sequence`, build `order` from available peaks only. Change `is_proximal_to_distal` to `bool | None`: `None` when any of the four segments is unavailable, otherwise the existing comparison. Add `unavailable_segments: tuple[str, ...]` to `KinematicSequenceMetrics` and to `to_dict()`.
5. In `_compute_scalar_metric_differences`, emit `None` (JSON null) for any difference that involves an unavailable peak, following the pattern already used by `_null_nan_turn_diffs`.
6. Search for consumers (`rg "is_proximal_to_distal|peak_speed_deg_s" src`) and make each handle `None`/NaN. Bump the receipt schema tag that carries the kinematic sequence if one exists, and note the change in a fragment.
7. Do not interpolate or estimate a missing segment from another one.

## Tests to Add

In `tests/unit/swing_comparison/test_metrics.py`:

- `test_kinematic_sequence_missing_pelvis_is_unavailable` — the synthetic swing above without waist markers: `pelvis.available is False`, `math.isnan(pelvis.peak_speed)`, `is_proximal_to_distal is None`, `"pelvis" not in order`.
- `test_kinematic_sequence_all_present_detects_out_of_order` — with waist markers: `order == ("thorax", "lead_arm", "pelvis", "club")`, `is_proximal_to_distal is False`.
- `test_compare_nulls_differences_for_unavailable_peaks` — one swing without club points: the club peak differences are `None`.

## Acceptance Criteria

- [ ] `../evidence/UD-K/kinseq_missing_check.py.txt` prints `is_proximal_to_distal: None` for the "ABSENT" case.
- [ ] No function in `swing_comparison/metrics.py` returns a zero array for missing input (`rg "np.zeros\(" src/shared/python/swing_comparison/metrics.py` shows no fallback use).
- [ ] The three tests pass and existing tests need no change of expected numbers for complete data.

## Size and Dependencies

M (about 150 lines with tests). Independent. If receipts are schema-versioned, coordinate with the receipt owner.

## Reproduction Scripts

- [`kinseq_missing_check.py.txt`](../evidence/UD-K/kinseq_missing_check.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
