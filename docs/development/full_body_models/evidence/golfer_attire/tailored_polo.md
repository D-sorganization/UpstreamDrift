# Tailored Polo Geometry and Clearance

![MuJoCo Polo at Address, Top and Finish](tailored_polo.png)

Columns show address, top and finish. Rows show the front, three-quarter and
side views. The side camera switches shoulders at finish to keep the fold in
view. The front stays open. The two buttons remain seated below the neck,
though the arm obscures part of the placket at the top. A hairline gap can
still be seen between the stand and the facing from some side angles.

## Geometry

In fitted coordinates, x points forward, y left and z up. The stand and
returning leaf meet over four chords of a semicircle of radius `fold_m / 2`.
One more cloth thickness of clearance on the free edge lets the shoulder
rise. Thickness follows a cosine from 90% to 100% of nominal, with a whole
number of repeats around the cuffs. This changes surface normals on the
exported mesh without requiring texture coordinates. Two placket seams have
32 raised stitches each, 0.2 mm high on the default 1 mm cloth.

Skin weights interpolate between the base and crown by projected height.
The front blends in up to 50% upper neck weight. This extra share tapers
to zero at the sides. Equal heights on the stand and leaf share anchors. Independent
weights produced 40 self-intersections at the top. A uniform section cleared
itself but entered the shirt by 3.76 mm. Lowering the whole stand collided
with the shoulder. A facing now connects the shirt rim to within 2 mm of
the stand at every sampled pose, down from a 15.73 mm gap at address.
Dividing the facing into two rows and changing the rim diagonal reduced
the share of reversed faces at the top from 1.27% to 0.73% on the shirt
and from 0.804% to 0.70% on the collar. The limit is 0.8%.

## Reproduction and Limits

Run `MUJOCO_GL=egl python3 -m pytest tests/unit/motion_matching/test_tailored_polo.py tests/unit/model_appearance/test_body_skin_placket.py`.
The tests use the synthetic driver export and five poses from
`scripts/config/golfer_placket_stills.json`. Check for a closed collar,
zero intersecting nonadjacent triangles, positive signed vertex clearance
and unchanged joint mappings, body frames, masses and inertias.

For the sheet, render the same default export in MuJoCo 3.8.0 with EGL.
Use 400 × 400 pixels per view and a camera distance of 0.46 m. Aim at
55% collar centroid plus 45% placket centroid. Up follows the placket's
principal axis toward the collar. Front points from collar to placket
perpendicular to up. Orbit by 0°, 45° and 90° (−90° at finish) and elevate
by 0.36 rad. Use a directional key with diffuse 0.9 and ambient 0.2.

These are synthetic keyframe checks. They do not cover every intermediate
pose, body proportion or fabric response. This sheet does not establish
Blender 5.1 showcase rendering.
