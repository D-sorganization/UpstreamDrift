# Phone Video Intake

Run `python -m scripts.motion_capture.phone_intake path/to/job.json` in the
checkout with pinned Tools, OpenCV and (for stereo) ezc3d. Include the checkout
root and vendor/ud-tools/src on PYTHONPATH. Use a fresh private
job directory for each run. The operator must verify permission before setting
`consent` to true. Minimal single-view configuration follows.

```json
{
  "consent": false,
  "height_m": 1.8,
  "mass_kg": 75,
  "club": "iron",
  "fps": 60,
  "views": [{ "video": "face.mp4" }]
}
```

Use one golfer, fixed cameras, constant capture rate, one trimmed swing.
Without `tracks` the experimental whole-frame RTMPose COCO-17 detector
requires locally provisioned weights and ONNX Runtime. No download or
monocular lift is performed. Alternatively supply each view's `tracks` as
one object per decoded frame mapping COCO names to [x px, y px, score]
in decoded top-left coordinates. Default labels are bilateral shoulders,
elbows, wrists, hips, knees and ankles. An explicit `labels` subset must
include both wrists. Partial skeletons do not qualify for full-body fitting.

## Stereo and Evidence

Add a second view of the same swing, verify alignment independently, trim
to matching frames and set `synchronized` true. Each view needs `camera`
in CameraCalibration.to_dict() form with distinct camera_id, image_size_px
[width, height], intrinsics.matrix (3 by 3), zero distortion, and extrinsics
with rotation_world_from_camera and translation_world_from_camera_m.
Use undistorted imagery and matching intrinsics. World X points toward the
target and Y up. Scale comes from the measured baseline. Height and mass
are supplied metadata. The operator must check timestamps, calibration and
subject identity. Matching nominal rates alone cannot establish synchronization.

The result folder holds pixels.json and quality.json in view/frame and
frame/label order respectively. Every selected point needs score ≥0.3.
Stereo uses weighted DLT, positive depth and a maximum 8 px per-view
residual. These are screening choices, with no validated error guarantee.
No gaps are filled. Confidence is the lower input score, separate from the
raw reprojection error. A centered [1,2,1]/4 filter leaves endpoints intact.
Wrist midpoint speed supplies tentative address, top, peak and finish
frames (zero-based, divide by fps for seconds). Peak is not impact.
Only successful stereo writes capture.c3d in metres, Z up, with estimated
keypoints, event times and no force channels. Keep job and sidecars together.
No club trajectory, anatomical validation, model fit or kinetics are implied.

Run `python -m pytest tests/unit/scripts/test_phone_intake.py` for synthetic
projected tracks, real clip decoding, rejection cases and C3D round-trip.
