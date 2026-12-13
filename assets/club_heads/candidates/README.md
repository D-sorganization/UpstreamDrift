# Staged Golf Clubhead Candidates (UD #16387)

Two candidate 460 cc right-handed driver heads from the Gemini Tasks drop
`16387/rev1`, staged for owner visual review only. **Strict hold:** do not wire
either head into the canonical MuJoCo golfer assembly until the owner approves
the multi-view preview sheets.

| Candidate | Preview sheet | Triangles | Collision hull | Volume |
|---|---|---|---|---|
| `driver_460cc_v2` | `docs/.../driver_460cc_candidates_16387/driver_460cc_v2_6views.png` | 12,732 | 60 verts | 458.99 cm³ |
| `driver_460cc_v3` | `docs/.../driver_460cc_candidates_16387/driver_460cc_v3_6views.png` | 11,484 | 60 verts | 458.87 cm³ |
| `sand_wedge_56` (rev2) | `wedge_putter_rev2/preview_iter2.png` | 1,420 | none staged | staging only |
| `blade_putter` (rev2) | `wedge_putter_rev2/preview_iter2.png` | 636 | none staged | staging only |

Rev2 wedge and putter meshes are per-material binary STL in metres,
converted losslessly from the drop OBJ (millimetres). No MJCF or inertial
values are staged for them, and the canonical driver head
`driver-head-460cc.xml` is strictly untouched by the rev2 drop. Their frames
are the as-staged drop frames recorded per asset in `STAGING.json` →
`wedge_putter_rev2.assets.*.frame` (wedge face normal along `-Y` with a
realized 24° loft off a flat 0°-bounce sole; putter face normal along `+Y` at
3.5°) — they do **not** follow the driver contract below. The manifest
records the geometry the meshes realize, not the drop's 56°/10° loft/bounce
intent (see `spec_basis`). Contract tests:
`tests/unit/assets/test_wedge_putter_rev2_16387.py`.

## Contract (Driver Candidates)

- Metres, `hosel_origin (0, 0, 0)`; `+X` target-ward face normal, `+Y` heel,
  `-Y` toe, `+Z` up, right-handed (`+Z x +X = +Y`).
- Watertight genus-0 visual mesh with ~30° split feature normals.
- Convex, groove-free collision hull with at most 64 vertices.
- Three neutral, texture-free PBR materials; zero brand marks or logos.
- Inertial block and `sweet_spot_site` / `club_sole_site` values locked in the
  MJCF, never auto-computed from mesh volume.

## Provenance

`STAGING.json` records the SHA-256 of every committed asset, the source drop
manifest, and the source READMEs and generators. The 1,100-line generators are
reference-only: they run in the Gemini sandbox, are not committed here, and
are never imported or executed by this repository.

## Promotion Gate

Owner approves both preview sheets, then a follow-up change promotes one head
into `assets/club_heads/` and the canonical assembly. Contract tests:
`tests/unit/assets/test_driver_460cc_candidates_16387.py`.

## WP-2 Fairway Wood and Hybrid Candidates

Two further right-handed heads — a modern pro-line 3-wood (15°) and 3-hybrid
(19°) — staged under `fairway_3_wood/` and `hybrid_3/` the same way, pending
owner visual approval of the shared 5-angle QC sheet. **Strict hold:** the
canonical `driver-head-460cc.xml` stays on hold and untouched by this slice.

| Candidate | Triangles | Collision hull | Volume |
|---|---|---|---|
| `fairway_3_wood` | 8,736 | 61 verts | 195.35 cm³ |
| `hybrid_3` | 8,736 | 61 verts | 131.28 cm³ |

Their frame is `hosel_origin (0, 0, 0)` with `+Y` toe-ward (not the driver
candidates' heel-ward `+Y`), so `X x Y = Z`. Provenance lives in
`STAGING_WP2.json`; contract tests:
`tests/unit/assets/test_wp2_clubheads_16387.py`.
