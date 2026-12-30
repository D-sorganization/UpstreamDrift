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
comparison. The inset, face vectors and flight calculations are unchanged.

## Reproduction

From the repository root with the original Video 09 workspace in
`$render`, apply the adapter once to the December 29 compositor.
Keep the original mesh, physics archives, timeline and rendered plates.

```powershell
Copy-Item scripts/shaft_overlay.py $render
$patch = Resolve-Path scripts/video09_compositor.patch
Push-Location $render
git apply --check --ignore-space-change --unidiff-zero $patch
git apply --ignore-space-change --unidiff-zero $patch
python compose_fitting_video.py full
python verify_fitting_mp4.py
Pop-Location
python -m pytest tests/scripts/test_shaft_overlay.py
```

Check butt and head-plane errors below 1 μm. Inspect decoded frames
0, 90, 109, 114 and 359 for grip registration, recoil, contact and landing.
This checks visual registration only and does not validate the ODE.
