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
| Equations and gates | Held by `tests/unit/biomechanics/test_frames.py`; the two `reference` tests bind this document to the module constants, and `tests/unit/tools/native_viewer_export/test_side_panel_frames_16082.py` binds the caller convention below to the drawn series |
| Scientific qualification | None; the only evidence is a synthetic tilted-circle fixture |
| External validation | Not performed; no capture, force-plate or model result is claimed |

## Published Caller Conventions

- `src/tools/native_viewer_export/side_panel_frames.py` (#16082 side panel): hub = `ClubPoseModel.grip_midpoint_world`, shaft = hub to face centre, normal = `face_world().normal`. The engine builds `e2 = e3 x e1` = `unit(face_normal x shaft)`; `club_pose` defines `grip = toe x normal` toward the crown and refuses the shaft as that line, so `shaft . grip < 0` for every club and `toe_heel > 0` is heel-ward while `toe_heel < 0` is toeward (`e2 . toe` is -0.794 on the anthropomorphic driver, -0.824 on its iron 7). `FaceWorld.toe` is therefore not the plotted axis. Pinned on a model-honest lofted fixture by `test_toe_heel_column_of_a_lofted_club_points_heel_ward`; this line by `test_published_toe_heel_convention_matches_the_drawn_series`.

## Build and Reproduce

```bash
python3 -m pytest tests/unit/biomechanics/test_frames.py -q
tectonic -X compile --outdir build \
  docs/research/grip_hub_reference_frames/grip_hub_reference_frames.tex
```

CI typesets this reference with the pinned Tectonic whenever a
`docs/research/**/*.tex` file changes. The PDF is not committed.

## Optional Grip Load Report

Run `python3 -m src.shared.python.reporting.swing_report capture --manifest capture.json --net-wrench samples.json --out new.html`.
This separate, offline analysis uses a validated flexible-shaft capture manifest.
Only supply paired, calibrated inputs for one player. The file embeds downswing
geometry and loads. Treat it as sensitive. It does not change engine publication policy.

Use a JSON object with exactly these fields, all arrays on the same sample clock.

- `frame` is `world_Zup`. `times_s` is increasing seconds since capture start.
  Cover Top through Impact with at least three downswing samples. Maximum gap
  must satisfy both the manifest frame interval and the 60 Hz engine floor.
- Supply one XYZ triple per sample for `grip_hub_m`, `clubhead_m` (face centre),
  `face_normal`, `clubhead_velocity_m_s`, `clubhead_acceleration_m_s2`,
  `force_n`, `torque_nm` and `point_m`. Supply the net grip wrench **on the club**
  with moment about that point. Never fill missing loads with zeros.
- `segments_m` contains one list of player links per sample. Each link has
  two XYZ endpoints. Keep link count fixed. The line from hub to head shows
  the instantaneous chord. Shaft deformation is not inferred.

The frame engine transports the couple by adding (point − hub) × force.
The lateral axis (face normal × shaft) points toward the heel for right-handed
geometry and toward the toe for its left-handed mirror. The manifest selects
the label for both loads. Neither frame is reflected to change a sign.
Only samples inside [Top, Impact] participate. A crossing in a partial frame
at either boundary can be missed. Find the first sign change of the moment along
the ISP normal. Reject tangencies, gaps and adjacent normals ≥90° apart.
Use the first exact zero between opposite signs or interpolate the bracket
with fraction M₀/(M₀ − M₁). Apply this fraction to both frames' components
and elapsed ms, then subtract Impact. Timing resolution remains ±one frame.
The synthetic circle in `python3 -m pytest tests/shared/reporting/swing_report/test_manifest.py`
requires a +1 N·m transport and a −119 ms crossing. A constant-step assumption
failed on irregular input. The report uses recorded times. No external force
validation, inverse dynamics, or equivalence to proprietary axes is claimed.

### Optional Whole-Swing Smoothing

Add `--smooth-loads` to the capture command or call
`hub_report(manifest, samples, smooth_loads=True)`. The default keeps the
original measurements and frame convention. Supply the whole recording on
a uniform clock with seven samples before Top and seven beyond Impact.
Include valid plane samples at or before −275 ms and between −160 ms and
Impact. Times here are relative to Impact. A short or uneven recording
raises an error. The program never pads it with invented measurements.

The [calculation reference](grip_hub_reference_frames.tex) describes the
centered fit and the oriented display frame. Filtered vectors, magnitudes,
both sets of projections and the reversal use the same transported loads.
Run `python3 -m pytest tests/unit/biomechanics/test_frames.py tests/shared/reporting/swing_report/test_manifest.py`
to reproduce the synthetic checks. Filtering can move a crossing on noisy
data. Compare with the raw report before interpreting a reversal.
