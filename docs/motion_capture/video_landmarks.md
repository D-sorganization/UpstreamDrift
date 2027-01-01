# Video Landmark Scores

Analyze a video and enable **Show Pose Overlay**. The viewer places image
observations on the decoded video grid, inside the same letterbox as the
picture. The score floor affects the dots only. Joint estimates and the
frame confidence still come from the original analysis.

- At **All**, filled circles show scored points. Lower scores have lighter
  fill. Hollow amber rings show points without a reported score.
- Raise **Landmark score floor** to keep scores at or above the threshold.
  Unscored observations are hidden at positive thresholds. Zero is a reported
  score. Lowering the slider to All restores every usable point.
- The count describes retained detector points. Off-screen estimates can be
  present but clipped by the video boundary. Scores have different meanings
  across estimators and cannot establish clinical accuracy.

## Image Coordinates

The estimator registry describes the first two components of each keypoint.

| Estimator | XY | Score source |
| --- | --- | --- |
| MediaPipe | Normalized image | Reported landmark visibility |
| OpenPose | Image pixels | Explicit score or the third component |
| OpenPose DNN | Normalized image | Detector heat-map peak |
| RTMPose ONNX | Normalized image | Detector score |

Only available estimators are selectable. The video API preserves finite
keypoint vectors in their native convention. For normalized XY, multiply
the first two components by decoded width and height respectively. A point
at (0.25, 0.75) in a 1280 × 720 clip appears at (320, 540). MediaPipe depth
is never interpreted as confidence.

Each preview row adds `coordinate_system` and `keypoint_confidence`. Missing
scores are absent from the map. Invalid coordinate vectors and non-finite
joint values are omitted. Joint values retain radians. A legacy response
with no coordinate field keeps the original pixel interpretation. An
explicitly unknown convention suppresses projection.
