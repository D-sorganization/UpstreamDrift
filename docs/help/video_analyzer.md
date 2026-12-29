---
title: Video Analyzer
tile_id: video_analyzer
status: active
---

# Video Analyzer

## Purpose

The Video Analyzer extracts 2D biomechanical keypoints, swing planes, body angles, and club delivery paths from recorded high-speed video footage. It supports manual measurement annotations, automated pose estimation overlays, and side-by-side comparison of swings.

## Inspect a Grip or Clubhead

Choose a local clip and open **Controls → Detail Lens**. Tap or drag on
the full frame to position the window. The horizontal and vertical sliders
also move it by keyboard. **Recenter** returns to the middle at the same zoom.

At 3× the square spans one third of the shorter image side, rounded to a
whole source pixel. At an edge, the window stops and the target ring moves
inside the detail. The crop stays fixed as the golfer moves.

Use Play, Pause or the time slider to control the original player. The
time reading is the player clock. A clip may have been slowed or edited.
The lens magnifies decoded image pixels only. It cannot recover motion blur
or establish a distance, angle or joint load. Opening it does not run pose
analysis, upload the video or save frames. Close it or press Escape to
return to the player.

## Inputs

| Input              | Units           | Description                                               |
| ------------------ | --------------- | --------------------------------------------------------- |
| Video Footage      | mp4 / avi / mov | Recorded swing video (target 60-240 fps)                  |
| Spatial Scale      | pixels / m      | Known reference distance in the video plane               |
| Analysis Keyframes | frames / ms     | Selected address, top-of-swing, impact, and finish events |

## Outputs

| Output                   | Units  | Description                                                 |
| ------------------------ | ------ | ----------------------------------------------------------- |
| 2D Keypoint Trajectories | pixels | Frame-by-frame joint locations (shoulders, hips, hands)     |
| Swing Plane Angles       | deg    | Shaft lean, spine angle, and shoulder tilt                  |
| Temporal Sequencing      | ms     | Interval durations between address, top, impact, and finish |

## Method

Video frames are decoded via OpenCV / FFmpeg. Kinematic joint detection applies trained neural pose estimation with temporal filtering to reduce jitter. Geometric measurements project pixel coordinates into metric dimensions using calibrated planar scales.

## Background

Theory and notation for this surface are on [AffineDrift](https://affinedrift.com/articles/markerless-mocap-camera-selection.html): *Markerless Motion Capture Camera Selection*.

## Limitations

Single-camera video suffers from planar foreshortening and parallax errors when motion occurs out of plane. 3D spatial quantities should be evaluated with multi-camera motion capture.

## See Also

- [Video Processor](video_processor.md)
- [Pose Studio](pose_studio.md)
- [Motion Capture](motion_capture.md)
