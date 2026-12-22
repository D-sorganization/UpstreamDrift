# UD-B-08: Stop Deriving the Reference Segment Kinetic Energy From an End-of-Record Edge Value

| Field                    | Value                                                                                                    |
| ------------------------ | -------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-B-08`                                                                                                |
| Severity                 | Medium                                                                                                   |
| Category                 | validation-gap                                                                                           |
| Auditor Confidence       | Confirmed-Reproduced                                                                                     |
| Independent Verification | Not independently re-verified                                                                            |
| Domain                   | [UD-B](../domains/UD-B.md) — Dynamics Kernels: Spatial Algebra, Screw Theory, ZTCF/ZVCF, Pendulum Models |
| Suggested Issue Template | Bug                                                                                                      |
| Suggested Labels         | `bug`, `needs-triage`                                                                                    |
| Size                     | S                                                                                                        |
| Suggested Assignee       | Low-level agent                                                                                          |
| Wave                     | 2                                                                                                        |
| Depends On               | None                                                                                                     |
| Related                  | None                                                                                                     |
| Shares Files With        | None                                                                                                     |
| Owner Decision Needed    | No                                                                                                       |
| Prior Coverage           | none                                                                                                     |
| Baseline Commit          | `06eb3654b6e3`                                                                                           |

## Locations

- `src/shared/python/segment_kinetic_energy/reference_swing_limits.py` (lines 169, 31-35)
- `src/shared/python/segment_kinetic_energy/shading.py` (lines 17-25)
- `tests/unit/segment_kinetic_energy/test_reference_limits.py` (lines 20-44, 31-32)

## Problem

`REFERENCE_SWING_PEAK_SEGMENT_KE_J = 486.29 J` sets the fixed upper limit of the segment kinetic-energy colour scale, and the comment calls about 467 J the "measured impact-aware envelope" of the reference driver swing. That 467.097 J occurs on the very last retained sample of the post-impact segment, 0.47 s after impact, where the computed kinetic energy of the club body rises from 181 J to 467 J in 10 ms. Trimming 20 frames instead of 10 from each segment edge gives 180.5 J, stable for any larger trim. The guard is one-sided, the unit test pins the edge value to 0.02 J, and the test named for whole-body kinetic energy compares the per-segment peak with the whole-body bound.

## Evidence

Processing (`reference_swing_limits.py:31-35`, `:81-82`, `:147`):

```python
_EDGE_TRIM_FRAMES: Final[int] = 10
_DESPIKE_KERNEL: Final[int] = 5
_LOWPASS_HZ: Final[float] = 20.0
_IMPACT_EXCLUDE_RADIUS_FRAMES: Final[int] = 25
_WHOLE_BODY_KE_SANITY_J: Final[float] = 3000.0
...
    filtered = filtfilt(b, a, despiked, axis=0)
    return filtered[_EDGE_TRIM_FRAMES:-_EDGE_TRIM_FRAMES]
...
        qvel = np.gradient(segment.q, dt, axis=0, edge_order=2)
```

One-sided guard (`reference_swing_limits.py:169`): `if measured > REFERENCE_SWING_PEAK_SEGMENT_KE_J + 1e-3:` — any smaller measured value passes.

Tests (`test_reference_limits.py:31-32`, `:43-44`):

```python
    assert 300.0 < peak < REFERENCE_SWING_PEAK_SEGMENT_KE_J
    assert peak == pytest.approx(467.097, rel=0, abs=0.02)
...
    peak = compute_reference_swing_peak_segment_ke_j()
    assert peak < WHOLE_BODY_KE_SANITY_J
```

Reproduction 1 (`../evidence/UD-B/check_segment_ke.py.txt`, which re-implements the loop of `compute_reference_swing_peak_segment_ke_j` and records where the maximum occurs). Output:

```text
frames (908, 44) dt 0.002 duration 1.814
nq, nv, nbody: 44 44 25
peak segment: (467.0971238883028, ('solid_reference:GolfSwing3D_Kinetic/Club/Clubface Vector', 9, 410.8878178646987, 56.20930602360408, 1.794, 1384.1748502400883))
body mass kg: 1.4212715706945231  implied COM speed m/s: 24.045737181324256
max whole-body KE J: 1384.1748502400883
segment 0: t=[0.020,1.250] n=616
   club-body KE first 3: [13.3 13.6 13.8]  last 6: [241.7 256.9 272.2 287.2 301.3 315.3]  max at t=1.250 (index 615 of 616)
   whole-body KE last 6: [675.9 701.  725.2 747.7 767.2 785.2]  max 785.2 at t=1.250; median 23.3
segment 1: t=[1.394,1.794] n=201
   club-body KE first 3: [51.5 40.3 31.7]  last 6: [181.4 232.5 288.7 347.7 406.9 467.1]  max at t=1.794 (index 200 of 201)
   whole-body KE last 6: [ 490.5  640.1  809.4  993.2 1184.  1384.2]  max 1384.2 at t=1.794; median 108.2
impact frame index/time: 661 1.322
total model mass kg: 79.36; bodies with 'Club' in name: [('solid_reference:GolfSwing3D_Kinetic/Club/Clubface Vector', 1.421)]
```

The tuple after the peak value is (body, body index, translational J, rotational J, time s, whole-body KE J at that frame).

Reproduction 2 (`../evidence/UD-B/check_segment_ke_edges.py.txt`: same computation with `_EDGE_TRIM_FRAMES` varied, plus the raw joint speeds at the end of the record):

```python
def peak_with_trim(trim):
    rsl._EDGE_TRIM_FRAMES = trim
    segs = rsl._impact_gated_segments(q, t, dt=dt, repo_root=root)
    ...  # per segment: np.gradient, provider.frame_at, max over bodies and frames
```

Output:

```text
record: 908 frames, t=[0.000, 1.814] s; impact frame 661
raw |qdot|_inf, last 12 frames: [10.9 11.9 12.8 13.6 14.4 15.1 16.4 17.8 19.1 20.4 21.5 22.5]
raw |qdot|_inf, frames -60..-50   : [9.1 9.1 9.1 9.1 9.1 9.1 9.1 9.1 9.2 9.2]
edge trim 10 frames -> per segment (t0, t1, peak segment KE J, t_peak, max whole-body KE J): [(0.02, 1.25, 315.3, 1.25, 785.2), (1.394, 1.794, 467.1, 1.794, 1384.2)]
edge trim 20 frames -> ... [(0.04, 1.23, 180.5, 1.158, 553.5), (1.414, 1.774, 124.1, 1.516, 450.4)]
edge trim 30 frames -> ... [(0.06, 1.21, 180.5, 1.158, 466.5), (1.434, 1.754, 124.1, 1.516, 342.6)]
edge trim 50 frames -> ... [(0.1, 1.17, 180.5, 1.158, 466.5), (1.474, 1.714, 124.1, 1.516, 176.5)]
```

(The `np.float64(...)` wrappers of the printed tuples are removed for readability; the numbers are unchanged.) Both segment maxima at trim 10 sit on the last retained sample; from trim 20 upward the maximum is an interior value.

## Why It Is Wrong

A 20 Hz zero-phase Butterworth filter at 500 Hz has an edge transient of roughly one cut-off period, 25 samples; trimming 10 samples leaves most of it in the data, and `np.gradient(..., edge_order=2)` then applies one-sided stencils exactly at the retained edges. In addition the raw record itself ramps from a steady 9 rad/s to 22 rad/s in its final 12 frames. The resulting whole-body kinetic energy rises by 894 J in 10 ms, a mean power of about 89 kW — more than an order of magnitude beyond what a human body can deliver mechanically — so the edge value cannot be a property of the swing. A reference quantity that changes by a factor of 2.6 when one preprocessing constant changes from 10 to 20 is not a measured envelope.

## Impact

The colour-scale ceiling for the segment kinetic-energy view is set about 2.7 times above the highest robust value in the reference swing, which compresses the displayed range of real swings into the bottom third of the scale. The unit tests give the impression that the constant is tied to data: they would fail if someone removed the artefact, and they would pass for any measured peak between 300 J and 486 J. The whole-body sanity bound is never applied to whole-body energy by the test that names it.

## Fix Specification

1. In `_filter_position_segment`/`compute_reference_swing_peak_segment_ke_j`, differentiate the filtered segment before trimming, then discard at least `ceil(sample_hz / _LOWPASS_HZ)` frames (25 at 500 Hz) from each end of both `q` and `qvel`; express the trim in terms of the cut-off, not as a bare 10.
2. Add a robustness check inside the function: recompute the peak with the trim increased by 50 % and raise if the two peaks differ by more than 5 %.
3. Recompute `REFERENCE_SWING_PEAK_SEGMENT_KE_J` from the corrected procedure by running it (this audit measured 180.5 J for trims of 20–50 frames; do not copy that number without re-running), update the comment in `shading.py:17-24`, and decide the displayed ceiling from it (for example the next round value above).
4. Make `assert_reference_constant_matches_swing` two-sided: fail when the measured peak is above the constant or below, say, 80 % of it.
5. Fix `test_preprocessed_swing_whole_body_ke_stays_below_sanity` to assert on whole-body kinetic energy: return or expose `max_system_ke` from the computation and compare that with `WHOLE_BODY_KE_SANITY_J`; reconsider the 3000 J bound, which is far above the robust whole-body maximum of about 470–550 J measured here.
6. Investigate the end-of-record ramp in the source swing (`swing_q_driver` fixture) and record in its provenance file whether the final frames are extrapolated.
7. Do not keep the 467.097 golden value by raising the trim only for the post-impact segment or by special-casing the last frames.

## Tests to Add

- `tests/unit/segment_kinetic_energy/test_reference_limits.py::test_reference_peak_is_interior` — the time of the peak is at least 25 frames from either end of its segment.
- `::test_reference_peak_insensitive_to_edge_trim` — peaks with trim N and 1.5 N differ by less than 5 %.
- `::test_reference_constant_two_sided` — `0.8 * REFERENCE <= measured <= REFERENCE`.
- `::test_whole_body_ke_below_sanity` — asserts on the maximum whole-body kinetic energy returned by the computation, not on the segment peak.
- `::test_whole_body_power_is_humanly_possible` — maximum of `d(KE_whole_body)/dt` over the retained samples below 10 kW.

## Acceptance Criteria

- [ ] The reference peak is an interior sample and changes by less than 5 % when the edge trim is increased by 50 %.
- [ ] The constant, its comment and the tests agree with the recomputed value.
- [ ] The guard fails in both directions.
- [ ] The whole-body sanity test checks whole-body energy.

## Size and Dependencies

S–M (about 100–150 lines). No dependencies. See Open Questions for the club body's 1.42 kg mass, which affects the same number.

## Reproduction Scripts

- [`check_segment_ke.py.txt`](../evidence/UD-B/check_segment_ke.py.txt)
- [`check_segment_ke_edges.py.txt`](../evidence/UD-B/check_segment_ke_edges.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
