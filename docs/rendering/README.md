# Showcase Rendering Guide

How showcase videos are made. Tracking epic: #18279.

## The Quality Rule

- High quality is the default: golfer frames come from the Blender pipeline
  (Cycles, full scene), with overlays drawn on top.
- Lightweight output (for example the plain MuJoCo viewer or a chart-only
  stand-in for golfer frames) is made only when the requester asks for it.
- Lightweight output is stamped `LIGHTWEIGHT PREVIEW` on every frame, has
  `LIGHTWEIGHT_PREVIEW` in its file name, and is named as such in the report.
- Never substitute silently. If Blender, the GPU, an asset or the frames are
  missing, stop and say so. Do not fall back to another renderer.

The rule binds people and agents now. No tracked tool enforces the stamp yet.

## The Standard Process

| Step             | Input                          | Output                                  |
| ---------------- | ------------------------------ | --------------------------------------- |
| 1. Fit data      | a fitted model and its motion  | events, camera timeline, posed meshes   |
| 2. Golfer frames | timeline and meshes            | one PNG per frame and camera (Blender)  |
| 3. Overlays      | frames and computed quantities | composited 1920x1080 frames             |
| 4. Encode        | composited frames              | H.264 MP4, 30 frames per second         |
| 5. Check         | the MP4                        | full decode report and key-frame stills |

### 1. Fit Data

Events (address, top, finish) come from
`src.shared.python.swing_comparison.detect_events`; the same method is used for
every swing that is compared. Impact is located between frames. The fit's force
and plausibility checks are recorded, and a failed check is shown on screen or
the quantity is left out. Limits are not loosened.

The timeline is a JSON file with `frames` (native frame number and ball
position for each output sample), `cam` and `pane` (per camera: `eye`, `at`,
vertical `fov` in degrees, and pixel size) and `keys` (sample numbers for the
quick check). Meshes are stored once per sample, so the renderer never
re-solves the motion.

Before the scene is built, the model spec goes through
`scripts.showcase_frames.dressing.showcase_spec`, which selects the slim
`showpiece` body profile. The shirt may add at most 20 mm to the width or depth
of the chest and shoulders
(`src/shared/python/model_appearance/torso_silhouette.py`, #18318).

### 2. Blender Golfer Frames

Two camera views are rendered: face-on (`fo`) and down-the-line (`dtl`).

#### Tracked Baked Scene and Strand Hair

The default `scripts.showcase_frames` consumer is now tracked in `scene.py`.
For this route, supply `scene_KEY.blend` and `tl_KEY.json` in `WORK`:

```bash
python3 -m scripts.showcase_frames --blender BLENDER --work WORK --key KEY --mode keys
```

The blend must contain the original Cycles course, baked animation and cameras.
Its scene custom property `showcase_parts` is a JSON object mapping exactly
`head`, `hair`, `eye_l`, `eye_r`, `brow_l`, `brow_r`, and `mouth` to distinct
mesh-object names. `hair` is the scalp shell. `showcase_cameras` maps `fo` and
`dtl` to distinct camera-object names. Each timeline `frames` entry has an
integer `frame` in the blend's native frame range; `keys` selects output sample
indices. These are baked native frames, not posed-NPZ indices. Parts must satisfy
the rigid-head contract of `golfer_hair.build` and share the baked head motion.
Embedded blend scripts are disabled.

The consumer calls `golfer_hair.build` before rendering, adds head-parented
strand hair, brows and face tint, and retains the asset's course and cameras.
It re-renders every requested sample, replacing each PNG atomically; old cap
frames cannot satisfy this route. Missing roles, cameras, baked frames or Cycles
fail before appearance mutation. `--scene` still selects the existing custom
posed-NPZ route; the baked route does not silently reinterpret those exports.
Creating/exporting the production baked scene remains an input dependency.

Reproduce the consumer with the wholly synthetic fixture (outputs outside Git):

```bash
blender -b --factory-startup --python-exit-code 1 -P tests/fixtures/showcase_hair/create_scene.py -- OUTPUT
python3 -m scripts.showcase_frames --blender BLENDER --work OUTPUT --key synthetic --mode keys --samples 1
python3 -m pytest tests/unit/scripts/test_showcase_hair_consumer.py
```

This is a consumer/API regression probe, not morning-package acceptance.
**Blocked:** #18390 point 5 still requires the actual defective render retained
privately as a failing fixture, followed by evaluated-mesh hinge, twist,
segment-length, grip-contact, penetration, gap and ROM gates after appearance
mutation. No production artifact or that gate runner/receipt is supplied here.
Synthetic geometry cannot establish those results. Keep package promotion
blocked pending a private receipt bound to the final code head and rendered
artifact digest, the gate invocation and outcomes, required address-view approval,
and measured render-time budget. Never publish private inputs, renders or values.

```bash
blender -b --factory-startup --python-exit-code 1 -P <scene script> -- <KEY> keys 36
blender -b --factory-startup --python-exit-code 1 -P <scene script> -- <KEY> full 36
```

`keys` renders only the key samples, `full` renders all, and `36` is the sample
count. Look at the `keys` stills before starting `full`. A rerun skips frames
that already exist, and each frame is written to a temporary name first, so an
interrupted run is safe to restart. Check free disk space and GPU use first;
run one heavy job at a time.

#### Continuous Chain Shaft

Use the tracked launcher for chain exports. The scene must read its timeline,
static JSON and posed NPZ from the directory in `SHOWCASE_WORK` and update
each skin from its `va` and `vn` slice of `V` at the selected sample.

```bash
python -m scripts.showcase_frames --scene scene.py --work WORK --key KEY --mode keys
```

The launcher stages a separate resumable copy under `.shaft-v1` and publishes
checked frames to the usual output folder. Direct Blender calls bypass this
conversion. Rigid clubs and existing skin-only exports pass through unchanged.

For each sample, `shaft.deform` transforms the two cap centres of each
`shaft_piece_meshes` frustum into course coordinates (metres) with `X + R p`.
One ring per station preserves the taper and the solver polyline. Shared
vertices and interpolated shading normals remove internal caps and seams.
Ring planes bisect adjacent directions. Transport uses the minimum rotation
between normals. A reversal or a span no longer than the sum of the two
rings' axial projections fails the local curvature check. This does not test
distant self-contact.

Adjacent caps, stored ring centroids, the hosel seat and the tip vector in
the head frame must agree within 2 �m (float32 export roundoff at course
scale). The seat is the head vertex coincident with the tip at the first
sample. These are numerical consistency checks. One-way replay leaves
the solver, mass, inertia and joint mapping unchanged. It supplies no
physical validation. Reproduce with synthetic fixtures using
`python -m pytest tests/unit/scripts/test_showcase_shaft.py`.

### 3. Overlays

Every overlay is a 3D point projected with the **same** `eye`, `at`, `fov` and
pane size that rendered the frame. Never place an overlay by eye. The camera is
a pinhole with a vertical field of view and world up `+z`. Each number on screen
says whether it is measured, fitted, simulated, assumed or model-derived. A
value held after its data ends is labelled as held.

### 4. Encode

Golfer videos use `libx264`, `yuv420p`, CRF 16 and `+faststart`, written to a
partial file and renamed only when every frame is in. The golfer command
requires ffmpeg with libx264 and stops on missing or failed encoding; it never
promotes an `mp4v` fallback. Composited RGB frames are spooled to temporary disk
before encoding, so reserve temporary space for width × height × 3 bytes per
frame. Tracked chart videos use
`src.shared.python.impact_parameters.flight_video.write_mp4`, the shared MP4
writer.

### 5. Decode Check and Visual QC

Both are required before a video is reported as done.

1. Decode every frame of the finished file, for example
   `ffmpeg -v error -xerror -i video.mp4 -map 0:v:0 -f null -`. The frame count
   and size must match the plan, with no errors and no frozen or repeated
   frames.
2. Look at stills from the finished MP4 at address, top, delivery, impact and
   finish, in both views. Check that overlays sit on the golfer and club, that
   text is not clipped, and that labels match the data.

An exit code or a file on disk is not acceptance evidence.

## What Is Tracked and What Is Not

| Part                                                                                                                                       | State                                                              |
| ------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------ |
| Kinetics chart videos (`scripts/kinetics_showcase/`)                                                                                       | tracked                                                            |
| Feature renderers (`scripts/showcase07.py`, `scripts/shaft_overlay.py`, `scripts/showcase_inertia_view.py`, `src/shared/python/showcase/`) | tracked; some need scene assets that are not                       |
| Baked Blender scene consumer, hair and camera selection (step 2)                                                                           | tracked; production baked asset/export remains an input dependency |
| Mesh export from a fitted model, event and timeline export (step 1)                                                                        | local only; event detection itself is tracked                      |
| Projection, overlay, layout and encode helpers (`scripts/showcase_videos/`, steps 3 and 4)                                                 | tracked; depth occlusion and plots are not                         |
| Per-feature golfer videos (`scripts/showcase_videos/videos.py`)                                                                            | two basic videos tracked; the rest local only                      |

Until the local parts are ported (#18279), golfer videos cannot be rebuilt from
a clean clone. Do not fill the gap with a lightweight renderer.

### Golfer Video Command

The run needs a clean, pushed checkout and an output folder outside it.

```bash
python3 -m scripts.showcase_videos --list
python3 -m scripts.showcase_videos --work DIR --key NAME --out OUTDIR --only ball-path
```

`DIR` holds `tl_<NAME>.json` and `fr_<NAME>/` (or `ks_<NAME>/` for `keys`).
`OUTDIR/videos.manifest.json` records the code commit and the SHA-256 of every
input and output. A missing frame stops the run before anything is written.

### Tracked Command

The chart videos need no Blender and are not golfer renders:

```bash
python3 -m scripts.kinetics_showcase --list
python3 -m scripts.kinetics_showcase --input dynamics.npz --out videos --only ztcf-zvcf
```

## Adding a Feature Video

1. State the question the video answers and the quantities it shows, with
   units, frames and provenance.
2. Write the calculation and its closure checks test-first, separate from
   drawing code. A failed check holds the video back.
3. Extend an existing package (for chart videos, register a `Video` in
   `scripts/kinetics_showcase/videos.py`) instead of copying a script.
4. Take every path as an argument. No machine-specific paths.
5. Reuse the rendered golfer frames and their cameras; render again only when
   the pose, scene or camera changes.
6. Run the decode check and the key-frame visual QC.
7. Add the video to the calculation reference (see `AGENTS.md`).

## Golfer Avatar Files

One `golfer-avatar-v1` JSON file describes a stylised golfer: a generic id
(`golfer_a`, `golfer_12`), the body build that compiles the physics spec, and
the clothing and general appearance that the renderers read. Start from
[`avatar_example.json`](../../src/shared/python/humanoid_character_builder/presets/avatar_example.json),
whose values are synthetic.

```bash
python3 -m src.shared.python.humanoid_character_builder.avatar_file FILE --out DIR
```

`DIR` receives `<id>.json` (current golfer model), `<id>.appearance.json` and
`<id>.avatar.lock.json` (SHA-256 of the input and both outputs). The same file
gives byte-identical outputs.

- A real golfer's file, outputs and renders are private. Keep them outside the
  repository; an output folder inside it is refused. Publishing a likeness
  needs permission.
- Face-shape fields and image textures are refused.
- To dress a matched swing, pass `<id>.appearance.json` as `--appearance` to
  `native_viewer_export`. The swing keeps its own fitted physics spec.
- Limits: right-handed only. `body_build` changes the drawn girth, not mass.

## Assets and Licences

The repository is public. Do not commit capture data, personal or golfer names,
private paths, rendered videos or stills, result values or large binaries.

| Asset                                | Licence or terms                                                                                       |
| ------------------------------------ | ------------------------------------------------------------------------------------------------------ |
| Blender (run as an external program) | GPL                                                                                                    |
| `ffmpeg`, through `imageio-ffmpeg`   | build-dependent (LGPL or GPL); the bundled `libx264` is GPL                                            |
| Fonts                                | system fonts are not redistributed; pass a font path                                                   |
| Body, hand and club meshes           | see [golfer model versions](../agents/golfer_model_versions.md) and the licence file beside each asset |
| Capture data                         | private; supplied by the user at run time                                                              |

## Impact Lighting Check

Use the original parkland Cycles scene saved at impact with its active camera,
warm shadow-casting object named `sun`, posed golfer, ball, club and packed
course textures. Keep the scene and all outputs outside Git. Check free RAM
and GPU memory first and run one background Blender process at a time.

```bash
blender -b impact.blend --python-exit-code 1 -P scripts/showcase_frames/impact.py -- new-output
```

The check requires OptiX and a new output directory. It warms the scene once,
then renders six before/after pairs in alternating order. The candidate uses
a neutral sun with a 2.5° angular diameter. The existing geometry casts the
shadows. The penumbra grows with distance from the turf, keeping the contact
edge narrow. Exposure, sun energy, camera, materials and pose stay fixed.

Inspect `timing.json` and compare the PNG pairs at native resolution. A median
render time increase above 10% fails the command. Separately check that the
clubhead is distinct from the ball and turf and that the feet meet their
shadows. Composite the same data overlays onto both images after rendering
and compare their colours. Timing alone cannot qualify appearance.
