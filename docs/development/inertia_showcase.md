# Reproducing the Paired Inertia Showcase

The example (#18153) uses the public 7-iron reference spec of the current
golfer model (`reference_spec("iron7")`, see
[Golfer Model Versions](../agents/golfer_model_versions.md)) and a scripted
three-second trunk rotation. The arms are refitted once with
`refit_arms_to_club` so both skinned hands close on the grip, then held. It
reads no scene file, owner footage, markers or capture. Use the project
development environment (including the pinned Tools submodule, MuJoCo,
Matplotlib, Pillow and ImageIO with FFmpeg). Rendering also needs Blender 5.1
with a Cycles OptiX GPU and an OpenGL driver. Pass `--blender`, set `BLENDER`
or put Blender on `PATH`. If Blender is missing the run stops; no other
renderer draws the golfer.

```bash
git submodule update --init vendor/ud-tools
export PYTHONPATH=".:vendor/ud-tools/src"
python3 -m scripts.inertia_showcase all /tmp/paired-iron
```

Choose a new directory for each run. The same operations can run separately.
This lets a machine without a display produce and check the numerical report.

```bash
python3 -m scripts.inertia_showcase build /tmp/paired-stages
python3 -m scripts.inertia_showcase verify /tmp/paired-stages
python3 -m scripts.inertia_showcase render /tmp/paired-stages
```

- **Build** generates `iron7.npz` and the `inertia/` JSON, CSV, NPZ and checksum
  files. The synthetic angles describe a periodic rotation at 24 Hz. The v2
  migration uses the Bruno regional prior and zero applied efforts. The
  reference pose is an unconstrained model demonstration. It need not balance
  or resemble a measured swing.
- **Verify** regenerates the public trajectory, replays every pose through
  MuJoCo, requires a byte-for-byte match for the four export files and writes
  `parity.md`. The existing parity check compares drawn and compiled segment
  properties and the generalized mass matrix at three separately seeded poses.
  A pass does not establish anatomical accuracy or validate joint power.
- **Render** repeats verification, refuses an absent or changed report and
  produces `clips/front.mp4` and `clips/oblique.mp4`. The golfer frames come
  from the tracked Blender pipeline (`scripts/golfer/poses.py` and
  `scripts/golfer/bl.py`, Cycles, 36 samples, full course scene). The export
  stops if a hand is not seated or a wrist pivot check fails. Working meshes
  and frames stay in `golfer/`, and a rerun keeps frames already written there,
  so use a new directory after any change. Each 72-frame H.264 file has an
  adjacent JSON manifest with the golfer model, spec, camera, sample IDs, time
  in seconds, engine, build settings, motion source and hashes of the report
  and video. The two clips are staged together.

Rebuild after changing the numerical environment. The MP4 bytes may differ
with GPU, Blender or encoder versions. Check a particular run against its own
manifest. The source spec digest and the derived spec digest identify
different documents.

## Reading the Plates

Both panels use the same pinhole camera (a 12 m long lens) and the same sample
for each frame. The left panel is the current golfer: the CC0 skinned body, the
skinned hands and the flexible shaft, posed by MuJoCo and rendered by Cycles.
The right panel transforms unit spheres using the principal axes and semi-axes
checked by the parity report. White dots show individual solid centres of
mass, including centres behind other solids. Gold crosses mark the combined
body and club centre. Sizes encode inertia per unit mass. The mass column adds
both sides where applicable and includes the club and placeholder masses.
Individual solid masses are in `inertia/inertia_solids.csv`. The 25 cm scale
bar holds at the golfer's depth.

The numeric labels are rounded independently. The system mass must agree
with the unrounded segment ledger. A positive parity result applies to
the displayed model only. Regional motion and any lumbar-thorax joint
power depend on an assumption. All model estimates remain unvalidated.

```bash
python3 -m pytest --timeout=60 tests/scripts/test_inertia_showcase*.py
```
