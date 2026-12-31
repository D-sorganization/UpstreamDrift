# Motion Pipeline — User Workflow Guide

> Part of epic #4558. Make the new pipeline immediately usable by anyone joining the project.

## Processing Motion Capture via REST API

The motion pipeline is exposed as a FastAPI REST service. You can run the server and send motion files (like C3D) directly to it.

### Step 1: Start the API Server

```bash
python -m uvicorn src.shared.python.motion_pipeline.api:create_app --factory --host 0.0.0.0 --port 8000
```

### Step 2: Run the Pipeline

You can process a file by sending a `POST` request to `/api/v1/motion-pipeline/run`:

```bash
curl -X POST http://localhost:8000/api/v1/motion-pipeline/run \
  -F "file=@your_motion_data.c3d" \
  -F "source_format=c3d" \
  -F "ik_backend=mujoco" \
  -F "matching_backend=pinocchio"
```

This will return a JSON response containing the solved kinematics and motion matching metrics.

The MuJoCo motion-matching backend is reserved for real-model integration work.
If selected without a real dynamics model, the API returns a 400-class
configuration error instead of reporting placeholder zero torques as a
successful solve.

The production motion-matching factory currently exposes only implemented
solver surfaces. OpenSim CMC, OpenSim RRA, and Drake trajectory optimization
remain experimental backend-development classes until they produce real solves;
they are not available through the default factory path.

### Uploading C3D From the Motion Capture Tool

The web Motion Capture page uploads C3D files through
`POST /api/v1/tools/motion-capture/upload-c3d`. That route parses the file
with the same `C3DAdapter` the pipeline uses (issue #8865), so both paths share
one reader and one set of format quirks. By default the upload registers a
playback-only recording; add `?run_pipeline=true` (optionally with
`ik_backend`, `matching_backend`, `matching_model_urdf`) to also hand the
parsed trajectory to the pipeline and receive the tracked-motion result in
the response's `pipeline` field alongside the recording.

### How the Pipeline Infers a Skeleton

A supplied rig takes precedence. Otherwise `metadata["source_schema"]` selects
COCO_17, BODY_25, OpenPose_25, MediaPipe_33 or a registered marker set.
Marker tags accept the case-insensitive aliases in
[`marker_maps.py`](../../src/shared/python/motion_pipeline/scaling/marker_maps.py).
An explicit unknown tag keeps the generic rig. Untagged captures use the first
complete pelvis in this order.

| Marker Set             | Pelvis Sites                                         | Limb Pivots                                                                |
| ---------------------- | ---------------------------------------------------- | -------------------------------------------------------------------------- |
| Plug-in-Gait           | LASI, RASI, LPSI, RPSI                               | Same-side pelvic midpoint and upper-arm site                               |
| OpenCap-LaiUhlrich2022 | LHJC_study, RHJC_study                               | Reported hips and paired sites as described below                          |
| Vicon-Full-Body        | L.ASIS, R.ASIS, L.PSIS, R.PSIS                       | Plug-in-Gait limb chains with Vicon pelvic midpoints                       |
| IOR                    | L_ASIAS, R_ASIAS, L_AISPS, R_AISPS                   | Same-side pelvic midpoint, knee and ankle sites                            |
| Theia                  | Pelvis_Front, Pelvis_Back, Pelvis_Left, Pelvis_Right | Hip_Prox and shoulder sites, paired elbow, wrist, knee and ankle midpoints |

Anonymous points require full frames for detector ordering.
The model rejects malformed schema tags, boolean
coordinates and non-numeric, boolean or out-of-range confidence. Zero omits a target.

The first complete, nondegenerate frame sets fixed offsets and pelvis. Unsupported
or incomplete captures retain the generic rig. Check `body_model_schema`,
`reference_frame` and `unmodelled_markers`. Geometric IK and `marker_fit` use
visible targets in source units. A moving pelvis can leave large residuals.
The synthetic 1 cm fit test in `tests/unit/motion_pipeline/scaling/test_body_models_17483.py`
requires MuJoCo and cannot validate anatomical angles or torques.

The pelvis centre is the arithmetic mean of its sites. The neutral offset of
each joint is its position minus its nearest located parent's position in
the capture frame. Geometric IK uses damped least squares to rotate these
fixed-length segments about local X, Y and Z axes. The reported maximum
error is the largest Euclidean distance between a visible target and its
fitted position. This measures kinematic fit only. A fit does not establish
feedback tracking or open-loop dynamics.

Run `python3 -m pytest tests/unit/motion_pipeline/scaling/test_body_models_17483.py`
with MuJoCo installed. The synthetic 13-frame elbow and knee swings rotate
1.2 rad in a Y-up frame at 60 Hz. The generic rig missed by 0.40 m for
Vicon, 0.60 m for IOR and 0.33 m for Theia. Each articulated fit must include
all fixture sites and keep the maximum error below 0.01 m.

### When Tracking Exceeds the Limit

Both `/api/v1/motion-pipeline/run` and `/api/v1/motion-pipeline/run-config`
return HTTP 400 when a completed MuJoCo rollout exceeds the joint tracking
limit. The `detail` string gives the measured tracking RMSE and the limit
(default 0.1 rad). This compares simulated joint angles with the IK trajectory.
Marker fit measures position error in the source units.

Inspect marker paths for sudden jumps and check the frame times against the
capture rate before retrying. Repeating the same upload can be slow and
will not correct the input. An internal solver runtime fault returns HTTP 500.

#### OpenCap Augmented TRC Files

Use `source_format=opencap_session` to normalize legacy names. A standalone
TRC needs a recognized augmented site regardless of filename. Auto-detection
uses `LHJC_study` and `RHJC_study`. An explicit schema wins, followed by a
complete Plug-in-Gait pelvis. Both readers reject duplicate labels and counts
that disagree with the declared number of markers.

Positions use metres in the capture frame. The thorax pivots at the fixed
pelvis centre midway between the hips. Elbow, knee and ankle pivots average
their medial and lateral sites. The shoulder anchors the upper arm. Neutral
offsets subtract the parent position from the child position. A missing pivot
uses the nearest observed ancestor. Inference needs both hips and all observed
model sites in one frame or falls back to the generic rig. Detector points
such as `RShoulder` stay separate from `r_shoulder_study` and outside the fit.

With MuJoCo installed, run
`python -m pytest tests/unit/motion_pipeline/scaling/test_opencap_rig.py`.
The synthetic arm swing and knee bend require maximum visible site error below
0.01 m. A 90-degree Y turn must carry both shoulders with the pelvis. The
original two-root rig left them stationary. These checks measure tracking
only and cannot establish anatomical joint angles or validate forces.

### Solving a Keypoint IK Seed

`POST /api/v1/tools/motion-capture/keypoint-ik` turns body-plus-club keypoints
into a WP-2 coaching IK seed (issue #16390). Send z-up 3-D metres, or 2-D
pixels with `camera_intrinsics_px` and world-to-camera `camera_extrinsics`;
use `null` for an unobserved coordinate. A request holds at most 120 frames and
never carries video. The result is badged `model_scenario` and is not
authoritative (ADR 0041). A contract violation, including a fit that does not
converge, returns 422 with the typed error name in `detail.code`.

### Estimating Swing Tempo From Club Keypoints

`POST /api/v1/tools/motion-capture/club-tempo` turns per-frame `grip_px` and
`head_px` pixels, detector `confidence` and `fps` into backswing and downswing
times and their ratio (issue #16390). Use `null` for an unobserved coordinate;
a request holds at most 2400 frames and never carries video. Unobserved frames
are masked, never bridged, so a swing without an observed backswing, top pause
and impact returns 422. The backswing is timed from the frame where shaft speed
passes 20 % of its peak, which is later than the true takeaway. The result is an image-plane `model_scenario`, not an
authoritative timing measurement (ADR 0041).

---

## When to Choose Each Engine

| Use Case                                                 | Recommended Engine | Why                                                                      |
| -------------------------------------------------------- | ------------------ | ------------------------------------------------------------------------ |
| **Contact-rich dynamics** (ground reaction, ball impact) | MuJoCo             | Best contact handling, day-to-day development                            |
| **Trajectory optimization** (finding optimal swing)      | Drake              | Engine capability; motion-matching trajopt is not production-exposed yet |
| **Fast IK solutions** (real-time retargeting)            | Pinocchio          | Optimized rigid-body algorithms                                          |
| **Biomechanics validation**                              | OpenSim            | Gold-standard musculoskeletal models                                     |
| **Muscle dynamics**                                      | MyoSuite           | Detailed muscle activation modeling                                      |

---

## Next Steps

- [Format Matrix](formats.md) — Auto-generated support matrix for each mocap source
- [Canonical Observations](canonical_observations.md) — Multi-camera markerless keypoints, calibration, and confidence schema
- [Pose2Sim Ingestion](pose2sim.md) — Local multi-camera Pose2Sim outputs to canonical CIR observations
- [Troubleshooting](troubleshooting.md) — Common failure modes and fixes
- [Forces and Torques for a New Best Match](kinetic_match.md) — Kinetic match: joint torques, ground and hand-on-club forces for any kinematic best match
- [Architecture ADR](../adr/0007-motion-pipeline-architecture.md) — Design decisions and alternatives
- [Biomech Workspace Setup](../architecture/biomech_workspace.md) — Wire up the five sibling biomechanics repos as the source of truth for models (ADR-0014)
