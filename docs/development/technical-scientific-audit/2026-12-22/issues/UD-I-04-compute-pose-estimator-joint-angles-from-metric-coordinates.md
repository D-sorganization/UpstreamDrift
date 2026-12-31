# UD-I-04: Compute Pose-Estimator Joint Angles From Metric Coordinates and Stop Using Confidence as Depth

| Field                    | Value                                                                                                         |
| ------------------------ | ------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-I-04`                                                                                                     |
| Severity                 | High                                                                                                          |
| Category                 | scientific-accuracy                                                                                           |
| Auditor Confidence       | Confirmed-Reproduced                                                                                          |
| Independent Verification | Partially confirmed by independent verifier (see Verification Notes)                                          |
| Domain                   | [UD-I](../domains/UD-I.md) — Motion Capture, Signal Processing, Force Plates, Pose Estimation and Capture Rig |
| Suggested Issue Template | Physics                                                                                                       |
| Suggested Labels         | `physics`, `needs-triage`                                                                                     |
| Size                     | M                                                                                                             |
| Suggested Assignee       | Senior agent or interactive session                                                                           |
| Wave                     | 1                                                                                                             |
| Depends On               | None                                                                                                          |
| Related                  | `UD-I-18`                                                                                                     |
| Shares Files With        | None                                                                                                          |
| Owner Decision Needed    | No                                                                                                            |
| Prior Coverage           | none                                                                                                          |
| Baseline Commit          | `06eb3654b6e3`                                                                                                |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

The angle error is real. With only the landmark network stubbed, a true 90° elbow came out as 121.3° in a 1920×1080 frame and 58.7° in portrait, and a true 60° shoulder-on-pelvis turn gave 0°. **The stated web impact is wrong.** Posting a video to `/analyze/video` with the default MediaPipe estimator returned HTTP 500, because the response contains NumPy arrays that Pydantic cannot serialise (same result with the lock-file FastAPI and Pydantic versions). The angles therefore never reach the web page, and the asynchronous route does not store them. They do reach users through the MediaPipe desktop tile, marked "ready", which by reading writes `joint_angles` to `output/mediapipe_results.json`; hence High. The OpenPose confidence-as-depth fault is negligible at pixel scale (90.0°). Fix step 6 must also convert the keypoint arrays to lists.

## Locations

- `src/api/routes/video.py`
- `src/shared/python/pose_estimation/joint_angle_utils.py` (lines 157-158)
- `src/shared/python/pose_estimation/mediapipe_estimator.py` (lines 244, 244-254)
- `src/shared/python/pose_estimation/openpose_estimator.py` (lines 163)

## Problem

`compute_joint_angles` treats its input as 3-D positions in an isotropic frame. Neither estimator supplies
that:

1. `MediaPipeEstimator` passes `result.pose_landmarks`, which are **normalised image coordinates** (x divided
   by image width, y by image height, z on roughly the x scale). On a non-square image the two axes have
   different scales, so every angle is distorted by the aspect ratio. MediaPipe also returns
   `pose_world_landmarks` in metres; the code never reads them.
2. `OpenPoseEstimator` stores each keypoint as `np.array([x, y, score])`. The detection confidence is then
   used as the z coordinate of a 3-D vector.
3. `_compute_trunk_rotation` ("X-factor") takes the first two components of the shoulder and hip lines. For
   image-plane keypoints that is the image plane, in which rotation about the vertical axis is invisible.
   The result is also unsigned (`arccos`).
4. The docstring lists "right/left ankle dorsiflexion"; no such angle is computed. Keys named `*_flexion`
   hold the included angle (π for a straight limb), whereas `reconstruct/analytics.py` uses `180° − angle` for
   the same names.

## Evidence

`mediapipe_estimator.py:244`, `:254`:

```python
        poses = result.pose_landmarks
...
            keypoints_3d[name] = np.array([landmark.x, landmark.y, landmark.z])
```

`openpose_estimator.py:163`:

```python
                    keypoints_dict[name] = np.array([x, y, score])
```

`joint_angle_utils.py:157-158`:

```python
    shoulder_vec = r_shoulder[:2] - l_shoulder[:2]
    hip_vec = r_hip[:2] - l_hip[:2]
```

Reproduction `../evidence/UD-I/r08_pose_angles.py.txt` (calls `compute_joint_angles` directly; no model needed). An arm
drawn with an exact 90° elbow in pixel space on a 1920 × 1080 frame; a torso with a true 60° shoulder-on-pelvis
rotation about the vertical viewed face-on; an OpenPose-style triple. Actual output:

```
isotropic pixel coords        : elbow included angle = 90.0 deg
MediaPipe normalized (x/W,y/H): elbow included angle = 58.7 deg
true X-factor 60 deg, face-on image-plane keypoints -> trunk_rotation = 0.0 deg
OpenPose (x_px, y_px, score) : third component used as z; keys = ['right_elbow_flexion']
  same 90-deg geometry, unit-scaled coords, scores (.95,.10,.95): 13.3 deg
documented 'ankle dorsiflexion' present? False
```

(With pixel-scale OpenPose coordinates the score difference is numerically small next to hundreds of pixels,
so the result is close to the 2-D image-plane angle; the last line shows what happens when coordinates are of
order one.)

Also measured (`../evidence/UD-I/r09_mp_kalman_lag.py.txt`): the estimator's default per-landmark Kalman filter is causal
with fixed per-frame `Q`, `R`, so its lag depends on frame rate — 51 px on a 1920-px frame at 30 fps for a
downswing-speed landmark, 15 px at 60 fps.

## Why It Is Wrong

An angle between two vectors is only meaningful when all components share one length scale. MediaPipe's own
documentation defines `pose_landmarks` as normalised by width and height separately and provides
`pose_world_landmarks` for metric use. A confidence value is not a coordinate. Axial rotation cannot be read
from a projection onto a plane that contains the rotation axis.

## Impact

`/api` video analysis (`src/api/routes/video.py:249`) and both estimator GUIs return these numbers as
`joint_angles`. A 90° elbow reported as 59° and an X-factor of 0° for a 60° turn are not usable for coaching
or for seeding motion matching.

## Fix Specification

1. `MediaPipeEstimator.estimate_from_image`: read `result.pose_world_landmarks[0]` when present and compute
   joint angles from those (metres). Keep `raw_keypoints` as the normalised landmarks for display. If world
   landmarks are absent, de-normalise before computing angles: `x*W, y*H, z*W` with `W, H = image.shape[1],
image.shape[0]`. Add `metadata`/attribute `joint_angle_source` = `"world_landmarks"` or
   `"image_denormalised"`.
2. Apply temporal smoothing to the array that feeds the angles as well as to the raw keypoints, with filter
   noise expressed per second and scaled by the actual frame interval (`Q·dt`), not per frame.
3. `OpenPoseEstimator`: store keypoints as `np.array([x, y])` and scores in `raw_confidences`; never place a
   score in a coordinate slot.
4. `compute_joint_angles`: add a required keyword `space: Literal["metric_3d", "image_2d"]` and an optional
   `up_axis: Literal["x", "y", "z", "-y"]`. Reject arrays whose length does not match the space (3 or 2).
   - `image_2d`: compute included angles in the image plane and suffix every key with `_image_plane`; do not
     emit `trunk_rotation`.
   - `metric_3d`: compute `trunk_rotation` as the signed angle (via `atan2` of cross and dot products) between
     the shoulder and hip lines projected onto the plane perpendicular to `up_axis`; if `up_axis` is `None`,
     omit it.
5. Fix the docstring: remove ankle dorsiflexion or implement it; state that `*_flexion` values are included
   angles (π = straight). Do **not** silently change the convention of existing keys.
6. Update `src/api/routes/video.py` to pass the angle-space label through in the response.

## Tests to Add

- `tests/unit/pose_estimation/test_joint_angle_spaces.py`: the 90° arm in metric 3-D → 90° ± 1e-9; the same
  arm as 2-D pixels with `space="image_2d"` → key `right_elbow_flexion_image_plane` = 90°; passing length-3
  arrays with `space="image_2d"` raises; torso with 60° axial rotation, `up_axis="y"` → `trunk_rotation` =
  +60° and −60° for the opposite turn; no `trunk_rotation` key for `image_2d`.
- Estimator tests with a stubbed landmarker result (both `pose_landmarks` and `pose_world_landmarks`
  populated, 16:9 image): angles equal those of the world landmarks.
- OpenPose test with a stubbed datum: no keypoint array has length 3; scores appear in `raw_confidences`.

## Acceptance Criteria

- [ ] `../evidence/UD-I/r08_pose_angles.py.txt` adapted to the new signature reports 90.0° for the metric and image-plane
      elbow and 60.0° for the metric trunk rotation.
- [ ] No call site passes normalised or score-carrying arrays to a 3-D angle computation.
- [ ] API responses label the angle space.

## Size and Dependencies

M. Independent. UD-I-18 touches the neighbouring `validation_metrics.py`.

## Reproduction Scripts

- [`r08_pose_angles.py.txt`](../evidence/UD-I/r08_pose_angles.py.txt)
- [`r09_mp_kalman_lag.py.txt`](../evidence/UD-I/r09_mp_kalman_lag.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
