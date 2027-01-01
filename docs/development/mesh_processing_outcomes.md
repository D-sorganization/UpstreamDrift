# Mesh Processing and Model Export Checks

## Scene Geometry and Face Counts

Mesh loading bakes every scene node into world coordinates before concatenation.
Positions retain the file's length units. A shared geometry counts once per
instance. For example, two 2 × 4 × 6 boxes centered at (4, −2, 7) and (8, −2, 7)
have combined volume 96 and uniform-density center of mass (6, −2, 7).
Intersecting solids still contribute independently. This calculation assumes
watertight, consistently oriented triangles.

Visual and collision decimation use Trimesh's explicit integer face count.
A fractional request uses the floor of the original count times the fraction.
A nonempty mesh within budget is copied. Otherwise the quadric backend must
produce between one and the requested number of faces. With Trimesh 4.12.2
the old positional call treated 20 as a fraction. Voxel reconstruction then
produced 1,644 visual and 2,224 collision faces from a 320-face icosphere.
An unavailable backend or unmet budget now raises a visual processing error
before export and gives an unsuccessful collision result.

Primitive selection minimizes |1 − Vinput / Vprimitive|. The unit cube scores
zero for a box and about 0.273 for the inscribed cylinder. The former signed
score favored the cylinder. Equal volume alone cannot establish containment
or dynamics accuracy.

## Reproduction

Install the URDF extra, fast-simplification and Rtree. Run these synthetic
checks from the repository root.

```sh
python3 -m pytest tests/unit/humanoid_character_builder/test_mesh_outcomes.py tests/unit/model_generation/test_model_outcomes.py
```

The second file checks rejected edits and redo, MJCF and URDF index reload,
and in-memory and on-disk MDL conversion. It does not run a Simscape model.
