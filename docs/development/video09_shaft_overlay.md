# Video 09 Shaft Overlay Registration

The December 29 Video 09 compositor and Blender inputs live outside the
repository. The scene renders Senior (index 3). The ODE handle origin is
not the grip butt, and the ODE terminal site extends into the driver head.
At frame 114 (+0.0 ms) their errors against the visible endpoints were
62 mm and 91 mm respectively. A screen translation cannot correct both.

## Geometry and Limits

Use the same nearest exported pose (within 0.02 sample) and course transform
as Blender. For each local cap centroid v the position in metres is
Rz (X + R v − origin). Cap centres must join within 10 μm. At hinge j,
draw mesh[j] + ODE[flex,j] − ODE[Senior,j] after fractional time sampling.
The common handle is rigid. For the final segment, add the difference in
unit link directions to the visible Senior direction and intersect that ray
with the plane through the shaft end normal to the visible final link.
This preserves transverse differences between flexes. Only Senior should
coincide with the mesh at every station. The dashed line is the rigid
comparison. Face vectors and flight calculations are unchanged.

## Recoil Inset Placement

The bottom-left inset hid the clubhead and curve ends (frame 90, -23.7 ms).
`scripts/inset_placement.py` now picks one 430 x 268 pane rectangle for every
frame that draws the inset (`inset_alpha > 0`, both Dynamic and Slow-Mo), so it
never jumps. Obstacles are the projected clubhead mesh bounds and, while drawn,
the five registered curves, grown by 8 px for stroke width. The rectangle stays
in the pane and clear of the legend and slow-mo badge. Corners are tried
bottom-left, bottom-right, top-right, top-left; if none is clear the render
raises `ValueError` rather than hiding the inset. The December 29 inputs select
top-right, (856, 66, 1286, 334), over 81 frames (64 to 144).

## Reproduction

From the repository root with the original Video 09 workspace in
`$render`, apply the adapter once to the December 29 compositor.
Keep the original mesh, physics archives, timeline and rendered plates.

```powershell
Copy-Item scripts/shaft_overlay.py, scripts/inset_placement.py $render
$patch = Resolve-Path scripts/video09_compositor.patch
Push-Location $render
git apply --check --ignore-space-change --unidiff-zero $patch
git apply --ignore-space-change --unidiff-zero $patch
python compose_fitting_video.py full
python verify_fitting_mp4.py
Pop-Location
python -m pytest tests/scripts/test_shaft_overlay.py tests/scripts/test_inset_placement.py
```

The compositor and verifier write to fixed paths. Run them in a copy of the
workspace with `WORK_DIR`, `OUT_VIDEO` and `MP4_PATH` pointed at that copy, so
no existing MP4 or QC file is overwritten.

Check butt and head-plane errors below 1 μm. Inspect decoded frames
0, 90, 109, 114 and 359 for grip registration, recoil, contact and landing.
This checks visual registration only and does not validate the ODE.

## Record-Backed Comparison

The compositor patch consumes `shaft_fit_v2.json` in its working directory.
Provide an ordered JSON array of WP5 record objects, one per stored
`shaft_pts_cw` series in the same order. Make the checkout importable from the
compositor Python environment. Each record's `metrics.flex` identifies the
rating. The saved curves carry no names, so the records and curves must both be
in the legend order X-Stiff, Stiff, Regular, Senior; any other record order is an
error. The rigid series stays separate. Duplicate or missing ratings, mismatched
curve counts, and rows that differ in delivery model, face setup, strike or
torque/ROM limits are errors. Records carry no separate motion hash, so a
record-backed sheet does not claim a common hand motion.

`FlexComparison.from_records(records)` snapshots any number of v2 rows.
It accepts CPM in the parameters or the metrics and checks agreement.
`write_comparison(view, out_dir)` uses the stored metrics with the recorded
delivery, address and adjustment mode. Missing traces remain absent.
No solver is invoked to fill them in.

Run `python3 -m pytest tests/unit/club_fitting/test_record_comparison.py
tests/scripts/test_shaft_overlay.py` for synthetic ordering, exact coordinate
and public frame-114 registration checks. The external compositor and movie
are unavailable here, so this verifies projected geometry and table values
without claiming pixel parity.
