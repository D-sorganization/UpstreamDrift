# Reproducing the Paired Inertia Showcase

The example (#18153) uses only the public iron-7 model in
`tests/fixtures/club_face/spec_iron7.json` and a scripted three-second
trunk rotation. It reads no scene file, owner footage, markers or capture.
Use the project development environment (including the pinned Tools submodule,
MuJoCo, Matplotlib, Pillow and ImageIO with FFmpeg). From a clean checkout
with the project and `vendor/ud-tools/src` on the Python path, run the
following in the repository root. On a headless Linux host with EGL, set
`MUJOCO_GL=egl` before starting Python. A working OpenGL driver is required
only to render.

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
  reference pose is an unconstrained model demonstration. It need not balance,
  maintain grip contact or resemble a measured swing.
- **Verify** regenerates the public trajectory, replays every pose through
  MuJoCo, requires a byte-for-byte match for the four export files and writes
  `parity.md`. The existing parity check compares drawn and compiled segment
  properties and the generalized mass matrix at three separately seeded poses.
  A pass does not establish anatomical accuracy or validate joint power.
- **Render** repeats verification, refuses an absent or changed report and
  produces `clips/oblique_LIGHTWEIGHT_PREVIEW.mp4` and
  `clips/front_LIGHTWEIGHT_PREVIEW.mp4`. These plain MuJoCo previews are stamped
  `LIGHTWEIGHT PREVIEW` on every frame and are not Blender showcase output. Each 72-frame H.264
  file has an adjacent JSON manifest with the source and effective spec,
  camera, sample IDs, time in seconds, engine, build settings, motion source
  and hashes of the report and video. The two clips are staged together.
  A failed encoder leaves the checked inputs available for another attempt.

Rebuild from the fixture after changing the numerical environment. The MP4
bytes may differ with OpenGL or encoder versions. Check a particular run
against its own manifest. The source fixture digest and the derived spec
digest identify different documents.

## Reading the Plates

Both panels use the same orthographic camera and the same compiled body
frames for each time sample. The left panel uses the deprecated procedural
loft body as a stand-in, not the current skinned golfer model (#15648). The right panel transforms unit spheres using the principal
axes and semi-axes checked by the parity report. White dots show individual
solid centres of mass, including centres behind other solids. Gold crosses
mark the combined body and club centre. Sizes encode inertia per unit mass.
The mass column adds both sides where applicable and includes the club and
placeholder masses. Individual solid masses are in `inertia/inertia_solids.csv`.

The numeric labels are rounded independently. The system mass must agree
with the unrounded segment ledger. A positive parity result applies to
the displayed model only. Regional motion and any lumbar-thorax joint
power depend on an assumption. All model estimates remain unvalidated.

```bash
python3 -m pytest --timeout=60 tests/scripts/test_inertia_showcase*.py
```
