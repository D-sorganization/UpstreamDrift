# Grip-Hub Reference Frames

Start with the [maintained LaTeX reference](grip_hub_reference_frames.tex). It is
a separate, editable research record (see `AGENTS.md`, Modeling Reference
Documentation), not the engineering design manual.

It specifies the calculation level of `src/shared/python/biomechanics/frames.py`
(#16082 PR-B2, panel `th_f5086f9eb4f5`): the MacKenzie--Nesbit instantaneous
swing plane as the osculating plane of the clubhead path, the rigid club frame
with an orthogonalised lofted face normal, the exact wrench transport to the grip
hub `O_h`, the separation of the global FSP from the per-sample ISP, the SI units
and validity gates, and the limits of what the ten unit tests establish.

| Item | Status |
| --- | --- |
| Equations and gates | Held by `tests/unit/biomechanics/test_frames.py`; the two `reference` tests bind this document to the module constants |
| Scientific qualification | None; the only evidence is a synthetic tilted-circle fixture |
| External validation | Not performed; no capture, force-plate or model result is claimed |

## Published Caller Conventions

- `src/tools/native_viewer_export/side_panel_frames.py` (#16082 side panel): hub = `ClubPoseModel.grip_midpoint_world`, shaft = hub to face centre, normal = `face_world().normal`; `+toe_heel` is the model's `+toe` (tested against `FaceWorld.toe`).

## Build and Reproduce

```bash
python3 -m pytest tests/unit/biomechanics/test_frames.py -q
tectonic -X compile --outdir build \
  docs/research/grip_hub_reference_frames/grip_hub_reference_frames.tex
```

CI typesets this reference with the pinned Tectonic whenever a
`docs/research/**/*.tex` file changes. The PDF is not committed.
