# Synthetic Club Assembly

Use `assemble(build)` in `club_fitting.assembly` with the SI
[build schema](club_build.md). Results are recomputed on demand.
The installed butt is zero. Cut the blank at the specified butt and tip
offsets, interpolate the endpoints, preserve internal knots and subtract
the butt cut from all coordinates. EI, GJ and density remain piecewise linear.

## Mass and Inertia

Let u be the unit bore direction in head axes, L the cut length, d the
insertion depth and c and o the head CG and bore entrance. The head CG
from the butt is r = (L − d)u + c − o in metres. Model the grip as a point
at its specified centroid and the shaft as a line. Neither has radial inertia.

For a zone starting at a with length h and endpoint densities p and q,
the local zeroth, first and second moments are h(p+q)/2, h²(p+2q)/6
and h³(p+3q)/12. Translate by a using the binomial expansion. Sum masses
and divide the total first moment along u by total mass for balance in m.
For MOI about the head-frame x direction through the butt, multiply the
shaft and grip second moments by uy² + uz² and add head Ixx and
head mass times (ry² + rz²). Units are kg·m².

## Swingweight and Verification

Subtract 0.3556 m times total mass from the first moment. Convert kg·m
to oz·in using 0.028349523125 kg/oz and 0.0254 m/in. Use the
[Tutelman scale convention](https://tutelman.com/golf/measure/digitalSwingweightScale4.php)
with D0 at 213.5 oz·in and 1.75 oz·in per point. Report signed points
relative to D0 without rounding. This assumes the scale measures along u.

Run `python -m pytest tests/unit/club_fitting/test_assembly.py`.
The synthetic bench uses a 1 m uniform 100 g shaft, a 50 g grip at
0.1 m and a 200 g head at 1 m. Require agreement with analytical
moments within pytest approximate equality across trims and a linear taper.
This fixture verifies arithmetic only. No measured bench data or adaptive
delivery validation is available.
