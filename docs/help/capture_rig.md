---
title: Capture Rig
tile_id: capture_rig
status: active
---

# Capture Rig

## Purpose

The Capture Rig workbench configures, calibrates, and monitors multi-camera spatial video and optical sensor arrays. It coordinates camera extrinsic positioning, intrinsic lens calibration, frame synchronization, and coordinate transformation into the global laboratory frame.

## Inputs

| Input               | Units      | Description                                                 |
| ------------------- | ---------- | ----------------------------------------------------------- |
| Camera Stream Feeds | frames / s | Multi-view video streams from USB, GigE, or virtual cameras |
| Calibration Target  | mm         | Geometric dimensions of calibration wand or checkerboard    |
| Shutter & Exposure  | ms, EV     | Sensor timing and lighting compensation settings            |

## Outputs

| Output              | Units       | Description                                                     |
| ------------------- | ----------- | --------------------------------------------------------------- |
| Intrinsic Matrices  | pixels      | Focal length, principal point, and radial distortion parameters |
| Extrinsic Matrices  | m, rad      | 6-DoF transformation from camera frames to laboratory origin    |
| Reprojection Error  | pixels      | Mean Euclidean residual across calibration keypoints            |
| Calibration Quality | categorical | Pass/fail verdict based on geometric tolerance budgets          |

## Method

Multi-camera calibration uses bundle adjustment with Levenberg-Marquardt optimization to minimize 2D-to-3D reprojection errors across simultaneous views. Epipolar geometry constraints ensure rigorous 3D spatial reconstruction.

With `python -m src.motion_capture.rig record ... --wrist-imu`, the rig also starts a local wrist-IMU sidecar as a supervised child process on `127.0.0.1:8765` and opens its diagnostics page. It owns the session and swing IDs, prompts a wrist tap before and after the take, and writes an `imu` block into `session_manifest.json`. That block holds the wrist verdict (`complete`, `partial_imu` or `cameras_only`) and the ADR-0041 timing quality (`anchored_2tap`, `anchored_1tap_offset_only` or `unanchored`) with offsets, drift and uncertainty. Stop shows a one-screen summary.

## Background

Theory and notation for this surface are on [AffineDrift](https://affinedrift.com/articles/markerless-mocap-camera-selection.html): _Markerless Motion Capture Camera Selection_.

## Limitations

Requires adequate spatial coverage and non-coplanar views. Extreme wide-angle or fisheye lenses require specialized distortion modeling.

Wrist timestamps are host arrival times, not exposure times. Only taps inside a prompted window count, and a take stays `unanchored` until the wrist app reports tap events. If the wrist app stops mid-take, the cameras keep recording and the manifest keeps a `partial_imu` verdict. When the app names its sensors differently from `expected_wrists`, the rig does not guess a pairing: it stops before anything is recorded and names the configured wrist roles, not the app's names. `expected_wrists` is a closed, export-safe role vocabulary (`wrist_lead`, `wrist_trail`) because it is written into notices and the manifest; an operator's own display or hardware names belong in the local alias map. Declare the mapping explicitly in `wrist_aliases` in the settings file, or in the JSON object named by `UPSTREAMDRIFT_CAPTURE_RIG_WRIST_ALIASES` so the app's names stay out of this tree. Operator notices, exception text and the saved manifest carry only the configured roles. For the app's raw sensor names, point `UPSTREAMDRIFT_CAPTURE_RIG_LOCAL_DIAGNOSTICS` at a local file: that opt-in log is the only place they are written, so keep it on the operator's machine and never attach it to a report.

## See Also

- [Motion Capture](motion_capture.md)
- [Video Processor](video_processor.md)
