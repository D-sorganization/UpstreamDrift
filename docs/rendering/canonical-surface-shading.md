# Canonical Golfer Surface Shading

Appearance follow-up for #18346. The unavailable appearance panel remains
unverified; the accepted priorities here come from the issue and the owner's
current instructions.

## Accepted Scope

- Neutral main light and soft contact shadow: retain the experiment merged in
  #18351. This change does not duplicate or modify its lighting paths.
- Shirt fit: retain the `showpiece` profile and the existing 20 mm chest and
  shoulder silhouette gate from #18318. Export smooth garment normals so
  triangle boundaries do not become extra shading creases.
- Hands and grip: smooth the exported grip-hand surfaces while preserving
  every vertex, triangle, body attachment and glove or skin colour.
- Head and hair: export smooth skin normals and support both existing hair
  backends. Keep the CC0 head and short-crop defaults.
- Club visibility: dressed exports already honor the appearance document's
  selected finish via `resolve_appearance`. In the native club adapter API,
  an omitted `finish` defaults to `doc.club_finish` (adapter-API default only;
  current plain exporters pass no `appearance`, so they keep the contract
  default `satin_steel`). Keep clubhead and face-marking edges crisp.

## Export Contract

The native MeshCat and OpenSim OBJ adapters share the existing area-weighted
vertex-normal writer. Body skin, garment, blend and ankle-cuff meshes, and both
grip hands, use one unit normal per vertex. Head skin and hair use the same rule
after placement into the spec body frame. Plain MeshCat exports also apply
this rule to the grip hands.

Face indices and vertex positions remain in their original order and frame.
Colours still come from the resolved appearance materials. The exporter
rejects non-finite or zero smooth normals before writing the OBJ. Clubhead,
face marking and visor meshes keep their existing face shading. The default
low-level OBJ writer retains its existing plain-face behavior.

This changes surface shading (plus an adapter-API default for omitted
`finish`). Shirt dimensions, hand placement, head shape, hair shape, joints,
mass and inertia are unchanged.

## Reproduction and Acceptance Limits

Run the synthetic adapter regressions and the existing head-frame checks:

```bash
python3 -m pytest tests/unit/tools/native_viewer_export/test_canonical_surface_normals.py tests/unit/tools/native_viewer_export/test_head_obj_normals.py
```

The synthetic octahedron checks radial normals, vertex and face preservation,
material selection and crisp clubhead edges. The head tests check normals
after rotation into the body frame. These checks qualify the export contract.

Issue #18346 remains open for local before/after review at address, top,
early downswing, impact and follow-through, further appearance refinement,
and the paired render-time limit. GPU rendering is deferred while the render
package lane occupies the host. Rendered media, capture data, fits and result
values stay outside the public repository. Independent exact-head review and
protected CI are required before merging this source slice.
