# UD-I-09: Stop Reporting Three-Point Marker Angles as Named Joint Rotations in SwingCaptureImporter

| Field                    | Value                                                                                                         |
| ------------------------ | ------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-I-09`                                                                                                     |
| Severity                 | High                                                                                                          |
| Category                 | scientific-accuracy                                                                                           |
| Auditor Confidence       | Confirmed-Reproduced                                                                                          |
| Independent Verification | Confirmed by independent verifier                                                                             |
| Domain                   | [UD-I](../domains/UD-I.md) — Motion Capture, Signal Processing, Force Plates, Pose Estimation and Capture Rig |
| Suggested Issue Template | Physics                                                                                                       |
| Suggested Labels         | `physics`, `needs-triage`                                                                                     |
| Size                     | M                                                                                                             |
| Suggested Assignee       | Low-level agent                                                                                               |
| Wave                     | 1                                                                                                             |
| Depends On               | `UD-I-01`                                                                                                     |
| Related                  | None                                                                                                          |
| Shares Files With        | None                                                                                                          |
| Owner Decision Needed    | No                                                                                                            |
| Prior Coverage           | overlaps #8865 (multiple C3D readers; still residual) for the direct ezc3d read only                          |
| Baseline Commit          | `06eb3654b6e3`                                                                                                |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Reproduced on synthetic data and through the `/dataset/import-swing` route, which the Dataset Generator web page calls. A 60° trunk turn on a fixed pelvis changed `trunk_rotation` by 9.2°. A NaN wrist sample turned a 122.1° elbow into 0° for one frame, with a 12,207°/s velocity spike. Real files are worse: `C3D_TA_Driver.c3d` and CMU `64_02.c3d` both return "success", but no default label matches, so the exported "positions" are raw marker x-coordinates, in millimetres for the CMU file (−1484 to 1311). The names do say `marker_…_x`. At a nominal 200 Hz (5.000 ms) the real sample interval was 5.012 and 5.025 ms in these two files. **Addition to the fix:** resampling uses a cubic spline, which turned one NaN into an all-NaN channel (11 of 38 channels in the Driver file). Step 3 alone would therefore lose whole channels; resampling must handle missing samples too.

## Locations

- `src/shared/python/data_io/swing_capture_import.py` (lines 172-179, 177-178)

## Problem

`SwingCaptureImporter` converts markers to "joint angles" for trajectory tracking. Four independent defects:

1. Every default mapping is the included angle between two marker-to-marker vectors. `trunk_rotation` is the
   angle at `RHIP` between `LHIP` and `C7`; `hip_rotation` is the angle at `RHIP` between `LHIP` and `RSHO`.
   Neither measures axial rotation. The `axis="y"` argument is stored and never used. `*_flexion` values are
   included angles (≈180° for a straight limb), not flexion.
2. `_compute_three_point_angle` returns `0.0` when a vector norm fails `> 1e-10`. A NaN (occluded) marker
   fails that test, so an occluded sample becomes an angle of exactly zero instead of missing.
3. When no mapping matches the marker labels, the importer logs a warning and returns the raw x-coordinates
   of every marker as "joint positions".
4. `_resample` builds `int(duration * rate)` samples spanning the full duration with `linspace`, so the true
   sample interval is not `1 / rate`, while the output is labelled with the target rate. `import_c3d` reads
   positions with ezc3d and applies no unit conversion (C3D default is millimetres).

## Evidence

`swing_capture_import.py:177-178`:

```python
    MarkerToJointMapping("hip_rotation", ["LHIP", "RHIP", "RSHO"], axis="y"),
    MarkerToJointMapping("trunk_rotation", ["LHIP", "RHIP", "C7"], axis="y"),
```

`:449-452`:

```python
        if norm1 > 1e-10 and norm2 > 1e-10:
            cos_angle = np.clip(np.dot(v1, v2) / (norm1 * norm2), -1.0, 1.0)
            return float(np.arccos(cos_angle))
        return 0.0
```

`:508-509`:

```python
            joint_names = [f"marker_{name}_x" for name in marker_data.marker_names]
            joint_angles = [marker_data.positions[:, i, 0] for i in range(n_markers)]  # type: ignore[misc]
```

`:570-572`:

```python
        duration = times[-1] - times[0]
        n_new_frames = int(duration * target_rate)
        new_times = np.linspace(times[0], times[-1], n_new_frames)
```

Reproduction `../evidence/UD-I/r11_swing_capture_import.py.txt` (synthetic markers with a thorax rotating 0 → 60° about the
vertical on a fixed pelvis; a fixed arm with 44.4° anatomical elbow flexion). Actual output:

```
true thorax-on-pelvis axial rotation: 0 -> 60 deg
importer 'trunk_rotation' (deg): first=73.5 last=80.9 change=7.4
importer 'elbow_flexion' for this fixed arm = 135.6 deg (included angle; anatomical flexion = 44.4 deg)
resample 100->200 Hz of 1.99 s: n_out=398, actual dt=0.005013 s (=199.50 Hz), labelled frame_rate=200.0
unmatched labels -> ['marker_LASI_x', 'marker_RASI_x', 'marker_SACR_x'] positions[0] = [-80.  80.   0.]
occluded RWRI at frame 50 -> 'elbow_flexion' frames 48..52 (deg): [135.6 135.6   0.  135.6 135.6] | max |velocity| = 6778 deg/s
```

## Why It Is Wrong

A 60° trunk turn reported as a 7.4° change is not a measurement of trunk rotation. A missing sample must stay
missing; a value of zero is a fabricated datum that creates a 6778 °/s velocity spike. Marker x-coordinates in
millimetres are not joint positions in radians. A stated 200 Hz series whose samples are 5.013 ms apart
mis-times every derived velocity by 0.25 %.

## Impact

`src/api/routes/dataset.py:426-439` exposes this importer as the swing-capture import endpoint ("Import a
golf swing capture file for RL training ... converts it to joint-space trajectories"). A trajectory built
this way does not describe the recorded swing; with unmatched labels it is raw marker coordinates.

## Fix Specification

1. Rename the outputs to what they are: for `computation == "angle_3pt"` emit keys `angle3pt_<name>` and add
   `metadata["angle_definition"][name] = {"type": "included_angle", "markers": [...]}`. Remove
   `trunk_rotation`, `hip_rotation` and `shoulder_abduction` from `DEFAULT_GOLF_MAPPING`.
2. Add a computation kind `"axial_rotation"` taking two marker pairs (for example pelvis line `LHIP→RHIP` and
   shoulder line `LSHO→RSHO`) and an `up_axis`: project both lines onto the plane normal to `up_axis` and
   return the signed angle via `atan2`. Use it for trunk and hip rotation. Raise `ValueError` if `axis` is
   given for a computation that does not use it.
3. `_compute_three_point_angle`: return `float("nan")` when any input is non-finite or a norm is below 1e-10.
   Propagate NaN; compute velocities with NaN-aware differencing (do not interpolate here); record the number
   of missing samples per channel in metadata.
4. Replace the raw-marker fallback with `raise ValueError` listing the labels found and the labels required.
5. `_resample`: `n_new = int(np.floor(duration * target_rate + 1e-9)) + 1`,
   `new_times = times[0] + np.arange(n_new) / target_rate`; interpolate only inside the source span.
6. `import_c3d`: delegate file reading to `motion_pipeline.sources.c3d_adapter.C3DAdapter` (which handles units
   and occlusion) and convert its `MarkerTrajectory` to the importer's `MarkerData`; delete the direct ezc3d
   call. This also retires one of the duplicate readers tracked under #8865.
7. Fix the docstring claim at `:195` ("All values are finite") to match the new missing-sample behaviour.
8. Do **not** keep the old key names as aliases for included angles.

## Tests to Add

- `tests/unit/data_io/test_swing_capture_import_angles.py`: thorax rotating 0 → 60° → `trunk_rotation` changes
  by 60° ± 0.1°, signed; occluded sample → NaN at that frame and no finite velocity above 100 °/s for the fixed
  arm; unmatched labels raise; resample 100 → 200 Hz → `np.diff(times)` all equal `0.005` to 1e-12; a C3D in
  millimetres and the same data in metres give identical angles and identical marker positions in metres.

## Acceptance Criteria

- [ ] `../evidence/UD-I/r11_swing_capture_import.py.txt` (adapted to new names) reports a 60° trunk change, NaN at the
      occluded frame, and `actual dt=0.005000 s`.
- [ ] No code path returns marker coordinates under a joint name.
- [ ] `swing_capture_import.py` contains no direct `ezc3d.c3d(` call.

## Size and Dependencies

M. Step 6 depends on UD-I-01 only for downstream handling; it can land first.

## Reproduction Scripts

- [`r11_swing_capture_import.py.txt`](../evidence/UD-I/r11_swing_capture_import.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
