# Driver Head 460 cc Visual QC

The owner lifted the visual hold on #16387 after approving the v4 baseline.
Revision 5 uses that swept section design with a new face, crown, skirt,
sole and heel transition. The earlier candidates remain staged. Individual
images in this directory predate revision 5.

## Native Views

![Nine views of the canonical scene](driver-head-460cc-v5-native.png)

The offscreen renderer loaded the three visual STLs from the canonical XML.
The sheet uses orthographic cameras, studio lighting, hidden sites and hidden
collision geometry. The address, face, toe, heel and sole views check the
outline. Oblique views show the crown step, heel junction, recessed lines
and skirt. An early pass bent the lines around the heel and pinched the
trailing edge near the toe. Constant-height grooves and skirt stations
that follow the local sole height corrected both.

## Web Views

![Six views of the binary scene with shaft fit](driver-head-460cc-v5-web.png)

The web sheet uses the exported GLB with its embedded normals and three
neutral finishes. The fitted shaft is shown in the face, three-quarter
and heel views. The bore remains visible in the address view.

## Geometry and Mount

- Both files use metres, the bore origin, +X toward the target, +Y toward
  the toe and +Z toward the grip. Rotate +32° about X for a 58° address lie.
  The web scene exchanges Y and Z to put the shaft on +Y and the toe on
  +Z, reversing screen handedness between the sheets. Its origin is the
  intersection of the shaft axis with the sole plane. The bore floor is
  19 mm above the asset origin and the rim is at 36 mm.
- Circular sections of radius 275 mm give the face its bulge and roll.
  The face tangent at the fixed impact site has 10.5° loft. Each of six
  pairs of slots is 0.40 mm deep along X. The leading edge reaches
  +10.95 mm and the hosel tangent reaches +7.20 mm.
- The heel transition uses the quintic weight 10t³ − 15t⁴ + 6t⁵, with
  zero first and second derivatives at both ends. The blind bore and
  both stepped sole recesses share their rims with the shell.
- The closed surface has 13,560 triangles and Euler characteristic 2.
  Summing signed tetrahedral volumes gives 458.80 cm³, within the
  455–460 cm³ range. The GLB splits normals at 30° and finish boundaries.
  STL stores facet normals. Shading therefore depends on the importer.
- The 64-point convex proxy starts at axis extrema and adds support
  points at the greatest plane error. It bridges recesses and the neck,
  measures 479.55 cm³ and leaves up to 1.61 mm of the surface outside.
  It is an approximation for contact. The XML fixes mass, centre of mass,
  inertia and both reference sites independently of this hull.
- The mount test adds the visual shells to the generated golfer in memory
  and checks the rim against its shaft axis. The generated golfer's
  primitive collision shapes and the separate millimetre library stay
  unchanged. The checks do not establish impact or aerodynamic performance.

## Reproduction

Run from the repository root with the project environment active.

```sh
python scripts/build_driver_head_460cc.py
python -m pytest tests/unit/model_appearance/test_driver_head_16388.py tests/unit/engines/mujoco/test_scene_compile_smoke_16546.py tests/unit/showcase/test_contact_guard.py
cd ui
npm run test:run -- driverUrl clubHeadGeometry GolferSurfaces
```

The generator reads finishes from the XML and records file digests under
`cad_pipeline_assets` in `assets/club_heads/provenance.json`.
