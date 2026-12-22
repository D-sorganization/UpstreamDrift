# UD-I-13: Add an Anti-Alias Filter to Down-Sampling and Stop Copying Frame-0 Flags Into Every Output Frame

| Field                    | Value                                                                                                         |
| ------------------------ | ------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-I-13`                                                                                                     |
| Severity                 | Medium                                                                                                        |
| Category                 | numerical-method                                                                                              |
| Auditor Confidence       | Confirmed-Reproduced                                                                                          |
| Independent Verification | Not independently re-verified                                                                                 |
| Domain                   | [UD-I](../domains/UD-I.md) — Motion Capture, Signal Processing, Force Plates, Pose Estimation and Capture Rig |
| Suggested Issue Template | Physics                                                                                                       |
| Suggested Labels         | `physics`, `needs-triage`                                                                                     |
| Size                     | M                                                                                                             |
| Suggested Assignee       | Low-level agent                                                                                               |
| Wave                     | 2                                                                                                             |
| Depends On               | `UD-I-01`, `UD-I-11`                                                                                          |
| Related                  | None                                                                                                          |
| Shares Files With        | None                                                                                                          |
| Owner Decision Needed    | No                                                                                                            |
| Prior Coverage           | none (F-UD-017 concerns a different resampler)                                                                |
| Baseline Commit          | `06eb3654b6e3`                                                                                                |

## Locations

- `src/shared/python/motion_pipeline/preprocessing/_frame_arrays.py` (lines 306-309)
- `src/shared/python/motion_pipeline/preprocessing/resample.py` (lines 4)

## Problem

1. Both resample modules state "Frame-rate conversion with anti-aliasing". The implementation is linear
   interpolation only; nothing is low-pass filtered before down-sampling.
2. Output markers and keypoints take `residual`, `occluded` and `confidence` from the **first frame's** object
   for every output frame, so per-sample occlusion flags and confidences are lost.

## Evidence

`resample.py:4`:

```python
Part of issue #4564. Frame-rate conversion with anti-aliasing.
```

`_frame_arrays.py:306-309`:

```python
        for j, name in enumerate(marker_names):
            if name in traj.frames[0].markers:
                marker = traj.frames[0].markers[name]
                new_markers[name] = _marker_from_array(data, i, j, name, marker)
```

`../evidence/UD-I/r17_resample_alias.py.txt` (240 Hz capture carrying a 5 mm, 50 Hz vibration, resampled to 60 Hz), actual
output:

```
output rate 60.0 Hz (Nyquist 30 Hz), 120 frames
input: 5.0 mm at 50 Hz -> output: 4.96 mm at 10.0 Hz (aliased; nothing at 10 Hz existed in the input)
```

`../evidence/UD-I/r03_gapfill.py.txt`, actual output:

```
resample: source frames with A.occluded = 8 -> output frames with A.occluded = 0
resample keypoints: source confidences [0.1, 0.9] -> output confidences [0.9]
```

## Why It Is Wrong

Sampling below twice the highest frequency present folds that content into the pass band (Nyquist). A 50 Hz
component re-appears at 10 Hz, inside the band of human movement, at full amplitude. Copying frame-0
confidence gives low-confidence detections the confidence of an unrelated frame.

## Impact

Down-sampled high-rate captures (240 Hz optical, 1000 Hz analog-derived channels) acquire spurious low
frequency content that later filters cannot remove. Downstream weighting by confidence and occlusion handling
operate on wrong flags.

## Fix Specification

1. When `target_fps < source_fps`, low-pass each valid run with the zero-lag Butterworth helper from UD-I-11 at
   `0.8 * target_fps / 2` (−3 dB, order 2 per pass) before interpolation. Record
   `metadata["resample_antialias_hz"]`. When up-sampling, do not filter.
2. Add a keyword `antialias: bool = True`; with `False`, record `metadata["resample_antialias_hz"] = None`.
3. Per-sample attributes: `occluded` and key presence per UD-I-01 step 4; `residual` = linear interpolation of
   the bracketing residuals when both exist, else `None`; `confidence` = minimum of the two bracketing
   confidences.
4. Correct both module docstrings to describe what is implemented.
5. Do **not** use `scipy.signal.resample` (FFT, periodic assumption) on non-periodic trials.

## Tests to Add

- 50 Hz, 5 mm tone at 240 Hz → after resample to 60 Hz, spectral amplitude at 10 Hz below 0.25 mm.
- 2 Hz, 100 mm tone → amplitude preserved within 1 %.
- Confidence sequence `[0.1, 0.9, 0.9]` up-sampled ×2 → outputs between frames 0 and 1 carry 0.1.

## Acceptance Criteria

- [ ] `r17` reports an aliased amplitude below 0.25 mm.
- [ ] Occlusion and confidence survive resampling per sample.
- [ ] Docstrings match behaviour.

## Size and Dependencies

M. Depends on UD-I-01 (mask handling) and UD-I-11 (filter helper).

## Reproduction Scripts

- [`r03_gapfill.py.txt`](../evidence/UD-I/r03_gapfill.py.txt)
- [`r17_resample_alias.py.txt`](../evidence/UD-I/r17_resample_alias.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
