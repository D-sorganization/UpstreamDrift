# Motion Pipeline — Format Matrix

> Hand-maintained format support matrix for motion capture sources and source-specific quirks.

## Converting Motion Captures

Run `mocap-convert trial.rw3 trial.c3d --dry-run` to preview losses.
Python `convert` raises `ConversionBlocked` for missing capabilities or consent.
Review losses before passing `--allow-lossy`. For folders use
`ud mocap convert captures exports --to trc` with a separate output directory.
Each receipt tracks raw input SHA-256 and chain origin. JSON reports use exit
0 for success, 1 for failures, 2 for blocks alone and 64 for usage errors.

## Format Support Matrix

| Format              | Extension              | Adapter                            | 3D Support                  | Confidence | Temporal | Notes                                                                     |
| ------------------- | ---------------------- | ---------------------------------- | --------------------------- | ---------- | -------- | ------------------------------------------------------------------------- |
| **BVH**             | `.bvh`                 | `BVHAdapter`                       | ✅ Yes                      | ❌ No      | ✅ Yes   | Euler order varies (XYZ vs ZXY)                                           |
| **TRC**             | `.trc`                 | `TRCAdapter`                       | ✅ Yes                      | ❌ No      | ✅ Yes   | OpenSim / Vicon Nexus / Theia, Y-up                                       |
| **OpenCap Session** | directory              | `OpenCapSessionAdapter`            | ✅ Yes                      | ❌ No      | ✅ Yes   | Markers, scaled model and IK via `load_opencap_session`                   |
| **OpenSim STO/MOT** | `.sto`, `.mot`         | `STOMotAdapter`                    | n/a (joint angles)          | ❌ No      | ✅ Yes   | `inDegrees` flag honored                                                  |
| **OpenPose**        | `.json`                | `OpenPoseJSONAdapter`              | ❌ 2D only                  | ✅ Yes     | ✅ Yes   | BODY_25 or COCO_18 schema                                                 |
| **AlphaPose**       | `.json`                | `AlphaPoseJSONAdapter`             | ❌ 2D only                  | ✅ Yes     | ✅ Yes   | COCO-17 multi-frame                                                       |
| **HRNet**           | `.json`                | `HRNetJSONAdapter`                 | ❌ 2D only                  | ✅ Yes     | ✅ Yes   | COCO-17 single-person                                                     |
| **MediaPipe**       | `.json`                | `MediaPipeJSONAdapter`             | partial 3D (relative depth) | ✅ Yes     | ✅ Yes   | 33 landmarks, normalized coords                                           |
| **DeepLabCut**      | `.h5`, `.hdf5`, `.csv` | `DeepLabCutAdapter`                | ❌ 2D only                  | ✅ Yes     | ✅ Yes   | Custom bodyparts (`schema="custom"`), `fps` option (default 30)           |
| **4D-Humans/HMR2**  | `.csv` (sidecar)       | `HMR2Adapter`                      | ✅ Yes                      | ❌ No      | ✅ Yes   | 22 SMPL body joints in meters (`schema="custom"`), sidecar `joints3d.csv` |
| **CSV**             | `.csv`                 | `CSVAdapter`                       | ✅ Yes                      | ❌ No      | ✅ Yes   | columns: `frame, time, x_*/y_*/z_*`                                       |
| **C3D**             | `.c3d`                 | `C3DAdapter`                       | ✅ Yes                      | ✅ Yes     | ✅ Yes   | Binary, requires `ezc3d`                                                  |
| **FBX**             | `.fbx`                 | _planned_                          | ✅ Yes                      | ❌ No      | ✅ Yes   | Proprietary, Blender conversion                                           |
| **Qualisys**        | `.qtm`                 | `C3DAdapter`/`TRCAdapter` (export) | ✅ Yes                      | ✅ Yes     | ✅ Yes   | No native `.qtm` parser; export C3D or TRC from QTM                       |

> The full canonical list of shipped adapters lives in
> `src/shared/python/motion_pipeline/sources/` and is exercised by
> [`tests/integration/motion_pipeline/test_loader_golden_roundtrip.py`](../../tests/integration/motion_pipeline/test_loader_golden_roundtrip.py)
> against the golden fixtures in
> [`tests/data/motion_pipeline/golden/`](../../tests/data/motion_pipeline/README.md).

---

## Source-Specific Quirks

### RW3 Structural Inspection

See the [offline viewer quick start](rw3_quickstart.md) and [local agent guide](rw3_agent_guide.md).

Run `python3 -m src.shared.python.motion_pipeline.inspect_rw3 recording.rw3`
locally. Inspection is read-only.
Do not publish a source file or its identifying metadata. The manifest
includes a file digest and size. Treat those as potentially linkable.

For a sectioned text export, the inspector accepts numeric declarations
immediately below bracketed headings and a tab-separated table under
`[Data]`. Inspect the JSON before deciding whether two recordings can
be compared.

- `rate_hz_hint` and `units_hint` come from the declared sample rate and
  units. The centimetre spelling `cms` is recognized. Coordinate frames,
  handedness and contact events remain unverified.
- `column_count_delta` is the observed number of labelled columns minus
  items times subitems. A disagreement suppresses the channel count hint.
- `sample_count_delta` is the number of nonblank data rows minus the
  declared sample count. A value of +1 can indicate a count convention
  or an extra record. Keep the source intact until that is resolved.
- `malformed_rows` counts records with missing, extra or non-finite cells.
  A frame count hint requires a nonempty table with both deltas zero and
  no malformed rows. Missing or ambiguous fields remain null. Null does
  not mean zero.

The extra diagnostic fields appear only on sectioned manifests. No item
names, notes, dates or numeric trajectories are included. Passing these
checks establishes table shape only. It cannot validate a sensor mounting,
rotation convention or professional reference match.

### Sectioned RW3 Poses

`RW3Adapter.load(path)` reads ordered X, Y, Z, Xx, Xy, Xz, Yx, Yy, Yz blocks.
Segment origins use metres and timestamps use sample index divided by Hz.
The two direction vectors are local axes in capture coordinates. Their
cross product supplies the third column. The adapter retains a possible
extra final sample and reports the discrepancy in metadata. Larger
discrepancies, missing samples and binary layouts fail closed.

The optional neutral transform is a row-major homogeneous matrix. Each
sensor row stores nine basis entries in file order followed by XYZ.
A twelve-zero row means unavailable calibration. No mounting direction
or anatomical zero is inferred. Before polar decomposition, the maximum
absolute errors in both the Gram matrix and determinant must be within
0.0004 for four-decimal measured axes or 0.003 for three-decimal calibration
matrices. These bounds allow rounding and cross-product propagation.
These checks establish proper rotations, leaving wrist accuracy untested.

`RW3Adapter.export(stream, path)` checks the SI pose and calibration round
trip before writing. It omits unrelated sections, including notes and
digitized landmarks. Keep originals private. Reproduce the synthetic
static-neutral baseline (50 mm, π/2 rad) with
`python3 -m pytest tests/unit/motion_pipeline/test_rw3_poses.py`.

### Theia

- **World Axis**: Y-up, Z-forward (differs from MuJoCo's Z-up)
- **Unit**: Millimeters (convert to meters before IK)
- **Marker Names**: CamelCase (e.g., `RASI`, `LASI`)
- **Conversion**:
  ```python
  from src.shared.python.motion_pipeline.converters import TheiaConverter
  converter = TheiaConverter()
  motion = converter.load("theia_capture.trc")
  motion.to_meters()  # Convert from mm
  motion.reorient_axes(up="Z")  # Convert to Z-up
  ```

### OpenCap

- **Session Layout**: an OpenCap session directory as written by
  `opencap-core` and downloaded by `opencap-processing`:
  `sessionMetadata.yaml`, `MarkerData/<trial>.trc`,
  `OpenSimData/Model/<model>_scaled.osim` and
  `OpenSimData/Kinematics/<trial>.mot`. Hand-assembled sessions with TRC
  files elsewhere in the tree and JSON metadata still load.
- **Trials**: the `neutral` static trial is never chosen implicitly. A session
  with several motion trials must be loaded with an explicit trial
  (`load_opencap_session(session, trial="swing1")`, or the trial's TRC path).
- **Whole Session**: `load_opencap_session` in
  `motion_pipeline/sources/opencap_session.py` returns the trial's
  observations, the scaled model, IK kinematics and subject mass and height.
- **Marker Names**: real OpenCap augmented markers keep their LaiUhlrich2022
  names (`r.ASIS_study`, `RHJC_study`, ...; 43 markers defined once in
  `sources/opencap_markers.py`), so IK against the OpenCap scaled model needs
  no renaming. Legacy labels such as `R_ASIS` and `R.Acromium` map onto that
  vocabulary. Detector keypoints OpenCap keeps in the same file (`Neck`,
  `RShoulder`, ...) are reported separately and never merged into augmented
  markers; two labels that map to the same name are rejected.
- **Units**: TRC parsing is delegated to `TRCAdapter` (OpenCap writes metres).
  IK kinematics use the scaled model to tell rotations (degrees converted to
  radians) from translations (`pelvis_tx/ty/tz`, metres, unchanged). Without
  a scaled model the kinematics are skipped and the session's `notes` say so.
- **Evidence Level**: OpenCap kinematics are model-conditioned estimates
  (learned augmenter plus IK), not observed 3-D markers (ADR-0053).

### Detector JSON Values

AlphaPose, HRNet, OpenPose and MediaPipe require finite JSON numbers for point
coordinates and confidence. Scores range from 0 through 1. Zero preserves the
point's position in the detector sequence and marks it as undetected.
Booleans, numeric strings, non-finite numbers and out-of-range scores cause
the upload to fail with HTTP 400.

HRNet pairs and MediaPipe landmarks may omit confidence, which defaults to 1.
For MediaPipe objects the reader uses `visibility`, then `presence` if
`visibility` is absent. An explicit null score is invalid.

### OpenPose

- **Keypoint Order**: COCO (18 keypoints) or Body25 (25 keypoints)
- **2D Only**: Requires lifting to 3D via triangulation or learned methods
- **Example**:
  ```json
  {
    "people": [{
      "pose_keypoints_2d": [x1, y1, c1, x2, y2, c2, ...],
      "hand_right_keypoints_2d": [...],
      "hand_left_keypoints_2d": [...]
    }]
  }
  ```

### MediaPipe

- **Confidence**: Two values per keypoint:
  - `visibility`: 0.0-1.0 (how visible in frame)
  - `presence`: 0.0-1.0 (likelihood of being present)
- **3D Output**: MediaPipe Pose can output 3D coordinates (relative depth)
- **Coordinate System**: Normalized (0-1) image coordinates
- **Example**:
  ```python
  from src.shared.python.motion_pipeline.converters import MediaPipeConverter
  converter = MediaPipeConverter()
  motion = converter.load("mediapipe_output.json")
  motion.denormalize(image_width=1920, image_height=1080)
  ```

### DeepLabCut

- **Column Layout**: pandas DataFrame with a 3-level column MultiIndex
  `(scorer, bodyparts, coords)` where `coords` is `x` / `y` / `likelihood`.
  Stored as HDF5 (`DataFrame.to_hdf`, key usually `df_with_missing`, either
  pandas "fixed" or "table" layout) or as CSV with 3 header rows.
- **Custom Keypoints**: bodyparts are arbitrary user-defined names (e.g.
  `clubhead`, `hosel`, `ball`); the adapter emits `schema_name="custom"` with
  names preserved verbatim and `likelihood` mapped to keypoint confidence.
- **Timestamps**: DLC files are frame-indexed with no time column; timestamps
  are synthesized from the adapter's `fps` option (default 30.0).
- **Dependencies**: the HDF5 reader runs on `h5py` directly — neither
  PyTables nor the `deeplabcut` package is required.
- **Not Supported**: multi-animal DLC output (extra `individuals` column
  level) is rejected with a descriptive error.
- **Example**:
  ```python
  from src.shared.python.motion_pipeline.sources import DeepLabCutAdapter
  sequence = DeepLabCutAdapter(fps=120.0).load_checked("videoDLC_resnet50.h5")
  ```

### 4D-Humans / HMR 2.0 (monocular 3D)

- **Sidecar Output**: the adapter reads `joints3d.csv` written by the
  HMR2 sidecar (`src/tools/hmr2_sidecar/run_hmr2.py`) — columns
  `frame,time` then `<joint>_x,<joint>_y,<joint>_z` for the 22 SMPL body
  joints, positions in **meters**, timestamps from the `time` column.
- **Conservative Sniffing**: a CSV is claimed only when its header matches
  the sidecar column contract exactly, or when it has the joint-triplet
  shape _and_ a sibling `metadata.json` names the 4D-Humans tool; generic
  `frame,timestamp,x_*` trajectory CSVs stay with `CSVAdapter`.
- **Schema**: SMPL is not a `SchemaName` literal member, so the sequence
  uses `schema_name="custom"` with joint names preserved verbatim.
- **Shape Betas**: the sidecar also writes `betas.json` (10 SMPL shape
  coefficients + gender); `src.tools.hmr2_sidecar.betas_bridge` converts
  it into the character builder's `BodyParameters(smplx_betas=...)`.
- **Licensing**: 4D-Humans is CC-BY-NC and SMPL model files are
  research-restricted — the sidecar only ever invokes a user-installed
  external tool (`HMR2_COMMAND` env var) as a subprocess; no CC-BY-NC
  code is imported or vendored, and stub artifacts keep contract tests
  stable when the tool is absent.
- **Example**:
  ```python
  from src.shared.python.motion_pipeline.sources import load_any
  sequence = load_any("out/joints3d.csv")  # routed to HMR2Adapter
  ```

### BVH

- **Euler Order**: Read per joint from the file's `CHANNELS` lines; each joint's
  `axes` and `metadata["rotation_order_by_joint"]` keep the declared order
- **Offsets**: `OFFSET` values become `tpose_offset`, unscaled in the file's units
- **Root Motion**: Position channels never enter `q`; they are stored per frame in
  `metadata["root_translation"]` (other joints: `metadata["joint_translations"]`)
- **Units**: BVH declares no length unit; pass `BVHAdapter(length_unit="cm")` to
  label it (values are not rescaled), otherwise it is recorded as `"unknown"`
- **Malformed Files**: Unknown channels or rows of the wrong width raise `ValueError`
- **Frame Time**: Specified in header (e.g., `FRAME TIME: 0.0333` for 30fps)
- **Example**:
  ```python
  from src.shared.python.motion_pipeline.sources import load_any
  trajectory = load_any("motion.bvh")
  ```

### C3D

- **Binary Format**: Parsed by the Rust `upstream_mocap_io` wheel when it is
  built locally with maturin (see [CONTRIBUTING.md](../../CONTRIBUTING.md)), with
  an `ezc3d` fallback (the `c3d` extra).
  The unrelated `py-c3d` package is **not** used.
- **Contains**: Analog data (force plates) + point data (markers)
- **Confidence**: Stored as residuals (lower = better)
- **Example**:
  ```python
  from src.shared.python.motion_pipeline.sources import load_any
  sequence = load_any("capture.c3d")  # Rust parser first, ezc3d fallback
  ```
- **Writing**: `src.motion_capture.canonical_c3d_exporter` (ezc3d-backed) is
  the only supported C3D writer; C3D is an output format, never a lossy
  intermediate inside the pipeline.

---

## Auto-Generation Script

The format matrix is auto-generated by CI test #4571:

```bash
python3 tests/unit/motion_pipeline/test_format_matrix.py --generate
```

This produces `docs/motion_pipeline/formats.md` from the canonical format definitions in `src/shared/python/motion_pipeline/formats/`.

---

## Related Documents

- [User Workflow Guide](README.md) — How to run the pipeline
- [Troubleshooting](troubleshooting.md) — Common failure modes
- [ADR 0007](../adr/0007-motion-pipeline-architecture.md) — Architecture decisions

## MuJoCo Site Trajectories

Use `sinks.write_any(trajectory, "sites.npz")` or select `mujoco_sites`.
Open the resulting `mujoco-sites-v1` archive with
`numpy.load(path, allow_pickle=False)`. The writer needs no simulation engine.

- `sites` lists all labels in lexical order, including sites first seen after frame zero.
- `timestamps` preserves the strictly increasing sample times in seconds (`time_units = s`).
- `positions_m` stores float64 XYZ values in metres (`position_units = m`) with
  shape `(frames, sites, 3)`. Coordinates stay in the input frame. Align the
  capture with the target model before comparing world positions.
- `world_up_axis` records the up axis of that frame: the calibration's
  declaration, or the CIR default `+Y` when none is attached. MuJoCo's world is
  Z-up, so a `+Y` capture needs a reorientation before it is used as sites.
- `visible` is a boolean array with shape `(frames, sites)`. Absent and
  occluded sites have a false entry and three NaNs. A measured origin stays visible.

Coordinates and times must survive the float64 conversion. A value that
overflows to infinity, or a nonzero value that underflows to zero, is refused
instead of being written as a corrupted sample; two distinct source times that
round to the same float64 are also refused. A calibration that declares any
unit other than metres is refused, so convert the capture first.

Only positions are exported. Dropping rotations, mounts, the neutral frame,
calibration, subject identity or residuals requires `allow_lossy=True`.
This export does not infer joint coordinates.

The archive is written to a temporary file beside the destination and renamed
into place, so a failed write leaves any previous file intact. A destination
that is a symlink is refused rather than followed.

## Export Fidelity and Receipts

Call `sinks.inspect_conversion(payload, destination, source_path=source)` before
`sinks.write_any(payload, destination, source_path=source)`. Both use the same
field rules. New losses require `allow_lossy=True`. Inspection checks channel
compatibility and losses. Writers also check format constraints such as valid
XML characters and visible segments.

Each write adds `<destination>.receipt.json` (version 1). Pass the input file
as `source_path` at each step to hash its bytes and verify any prior receipt
against the intermediate file. Without a path the hash identifies the in-memory
trajectory. Receipts retain prior losses and the ordered list of output formats.
Writers report exact retention, encoded poses, reconstructed poses or field
loss. Reconstruction requires a separate transform. Hashes detect mismatched
files and receipts but cannot authenticate who produced them.

### C3D Pose Export

Call `sinks.write_any(trajectory, "capture.c3d")` with uniformly sampled marker
positions in metres. Without calibration the writer assumes Z up. For +Y up
it rotates positions and axis endpoints together to Z up. Other calibrated
up axes are rejected. The canonical exporter writes all C3D bytes.

For each segment with a measured rotation, `UD_TRIAD:SCHEMA = ud-triad-v1`
identifies triples in `UD_TRIAD:LABELS`. Each triple names the origin, its
`_X` point and its `_Y` point. For origin **o** and rotation columns **x**, **y**,
the points are **o**, **o** + L **x** and **o** + L **y**, with L = 0.1 m.
The right-handed third axis is **x** cross **y**. Missing orientations leave
both endpoints missing. Ordinary markers retain their own labels. Labels
must be unique ignoring case, printable ASCII and fit a single C3D parameter
(up to 255 points including virtual points).

Pose fidelity is `encoded`. The receipt records overall loss separately when
dropping sensor mounts, the neutral frame, camera calibration, a subject ID
or residuals. Such losses require `allow_lossy=True`. C3D decoding into poses
is a separate transform. The sink never reads an intermediate file as C3D.

### Rigid Marker Cluster Reconstruction

For an untagged capture, supply measured marker offsets in each segment's
local frame, in metres. The example uses synthetic offsets. Use
`decode_triads` instead when the file declares a UD triad schema.

```python
from src.shared.python.motion_pipeline import sinks
from src.shared.python.motion_pipeline.sources import C3DAdapter
from src.shared.python.motion_pipeline.transforms import reconstruct_clusters

raw = C3DAdapter().load_tagged(source)
templates = {"Hand": {"A": (0, 0, 0), "B": (0.1, 0, 0), "C": (0, 0.1, 0)}}
poses = reconstruct_clusters(raw, templates, allow_lossy=True)
receipt = sinks.write_any(poses, destination, source_path=source)
```

Each frame uses only visible, exactly named correspondences. For local
positions P and observed positions Q, the shared Kabsch solver minimizes
the sum of squared distances from R p + t to q with det(R) = +1.
The origin t equals mean(Q) − R mean(P). Rotation columns give local axes
in the capture frame. The transform preserves timing and returns segment
origins in place of raw markers. It never infers a sensor mount.

Read `poses.metadata["cluster_rms_m"][frame_index][segment]` for the root
mean squared Euclidean distance in metres, indexed from zero in sample order.
Review these errors before export. RW3 stores the poses, so retain the
returned trajectory for diagnostics. A small residual alone cannot verify
marker registration or anatomical alignment.

Every segment needs at least three noncollinear correspondences per frame.
The fit rejects a second singular value at or below the numerical error
threshold. A reflection correction also requires a gap above that threshold
between the two smallest singular values. For N visible pairs and centered
arrays A and B from P and Q, the threshold is
N × machine epsilon × (‖P‖F ‖B‖F + ‖A‖F ‖Q‖F), using Frobenius norms.
This accounts for rounding when subtracting a large origin from closely
spaced markers. Scaling by the covariance alone admitted translated lines.

Rounding checks alone admit clusters that marker noise makes unusable. Both
centered clouds must therefore have a second singular value above 0.05 times
the first (`MIN_CLUSTER_WIDTH_RATIO`). Roll error about the long axis scales
with marker noise divided by the spread across that axis. The ratio is a
conditioning limit chosen for this transform, not a validated accuracy bound.
The first failed fit stops the transform and names the segment and frame.
Writers retain `reconstructed` unless a field loss takes precedence.
Additional field losses still require explicit consent at export.

Run `python -m pytest tests/unit/motion_pipeline/test_cluster_poses.py` to
reproduce the noisy fit, ambiguity checks and C3D to RW3 round trip.
