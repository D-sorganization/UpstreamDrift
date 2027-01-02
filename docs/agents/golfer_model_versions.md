# Golfer Model Versions

`src/config/golfer_model_versions.json` names the current golfer model and the
parts it deprecates. Read it through
`src/shared/python/model_appearance/golfer_model_versions.py`
(`current_golfer_model()`, `deprecated_parts(spec)`), never by memory or by
copying an older spec.

## Current Model: `full_body_skinned_flex_v2`

| Part  | Spec Field                             | Current           | Deprecated                       |
| ----- | -------------------------------------- | ----------------- | -------------------------------- |
| Hands | `subject.hand_visual_backend`          | `skinned_human`   | `capsule`                        |
| Body  | `subject.body_visual_backend`          | `skinned_cc0`     | `loft`                           |
| Shaft | `club.shaft.model` (`club.shaft.flex`) | `chain` (`Stiff`) | `rigid` (ballpark fallback only) |

The skinned hands carry the owner-approved grip: trail palm over the lead
thumb, ring finger beside the lead forefinger and a 30° trail trigger spread.

Golf shafts bend, so the current model carries the flexible chain shaft
(`club_shaft_chain.build_shaft_chain`, Stiff by default, #15684). A rigid
club is only a ballpark fallback: pass `shaft_model="rigid"` (or
`--shaft-model rigid`) to get a quick first match when the flexible model
will not solve, then reintroduce the flexible shaft. The fallback logs a
warning and is recorded in the spec (`club.shaft.fallback` is `ballpark_rigid`,
and `club.shaft.replaces` names the flexible shaft to reintroduce), and
`require_canonical_golfer` refuses a rigid spec.

## Putting a Spec on the Current Model

`build_anthropometric_spec` does steps 1, 2 and 4 for every spec it writes
(`motion_matching/execution/spec_revisions.py`, `with_current_golfer_model`).
Do them by hand only for an older spec. A left-handed golfer
(`handedness="left"`, or `--handedness left`) is composed right-handed, put on
the current model, then mirrored through the sagittal plane
(`motion_matching/mirrored_spec.py`), so the left-handed spec is the exact
reflection of the right-handed one. A spec labelled left-handed but not
mirrored is refused.

1. Apply `apply_skinned_hand_wrists(spec)`
   (`motion_matching/execution/skinned_hand_wrists.py`). It moves the wrist
   joints to the skinned hands' wrists, sets `hand_visual_backend` and records
   a `spec_revision`. It takes the lead and trail joints from the spec's
   handedness, so a left-handed spec is revised as the mirror of the
   right-handed one.
2. Set `subject.body_visual_backend` to `skinned_cc0`.
3. Refit any pose fitted before the revision with `refit_arms_to_club`
   (`engines/physics_engines/mujoco/python/skinned_arm_refit.py`). It holds the
   club where the old pose had it and closes the trail hand on the grip, and
   holds each shoulder's axial coordinate near the fit (`twist_weight`, #15297).
   For a whole swing use `refit_arms_over_swing` (`skinned_swing_refit.py`);
   `evidence/hands_on_club/render_swing_refit.py` under
   `docs/development/full_body_models/` draws the driver swing that way (#15251).
   New `swing_refit_report.json` exports include the spec handedness and
   `trail_margin_audit` (#15329). This checks the smaller wrist-axis margin,
   elbow margin and elbow flexion in degrees at address, top, impact and finish,
   before rounding. The floors come from `blended_wrist_gate_15329` in
   `scripts/config/hand_visual_quality.json`. A failed margin stays visible in
   the report. A pass covers only these four kinematic samples. Cuff shape,
   grip contact and visual scoring still need independent checks.

   The refit solves each frame from a bent trail elbow as well and keeps the lower-cost
   solution, because a nearly straight one can flip to overextended.
   The revision keeps the old grip's wrist turn, so wrist zero is 46 to 73 deg
   from the skinned forearm cuff on the driver spec.
   `align_wrist_zero_to_forearm_cuffs(spec)` turns it onto the cuff; it is not
   part of the current model, because a pose fitted before it must be refitted.
4. Give the club the current shaft with `with_current_shaft(spec)`
   (`motion_matching/execution/spec_revisions.py`); a chain spec is kept.

A later grip change (`grip_rotation.apply_grip_config`) on a spec with
skinned hands keeps its wrists at the skinned pair posed from the new grip;
a left-handed one is the mirror of the right-handed change (#15682).

Drawing an unrevised spec with skinned hands misplaces them. That is why a spec
without the selectors still falls back to the deprecated capsule hands and loft
body at draw time. Each fallback logs a deprecation warning once per process,
naming the registry.

## What Is Still Migrating (#15648)

- **Left-handed hands:** done. The builder writes a left-handed spec as the
  mirror of the right-handed current-model spec (#15652).
- **Physical grip picks:** done. The skinned pair is posed from
  `subject.grip_config` (#15654), so the builder moves grip-picked specs to
  the current model and keeps their picks.
- **Builders:** the spec builder writes right- and left-handed specs on the
  current model. The character builder and API still emit unrevised specs.
- **Committed specs:** every committed full-body spec file, including
  `full_body_spec_anthro_driver.json` and `full_body_spec_anthro_iron7.json`,
  is legacy. The current-model driver and 7-iron reference specs are
  `reference_spec("driver")` and `reference_spec("iron7")` in
  `src/shared/python/motion_matching/execution/golfer_reference_specs.py`;
  `write_reference_spec(club, path)` writes one for tools that take a path.
  They are a hash-pinned overlay on the legacy files
  (`src/config/golfer_reference_specs.json`, the registry's
  `reference_specs`); regenerate with
  `python3 scripts/generate_golfer_reference_specs.py`. Moving consumers off
  the legacy files is what shrinks the ratchet baseline.
- **Model Explorer demo:** the demo bundle is legacy and is being replaced.

Until a part has migrated, prefer a current-model source, such as a matched
swing on the skinned model, for renders and screenshots. When only legacy
sources exist, say so in the PR.

## Ratchet

`src/config/golfer_model_legacy_assets.json` lists every committed spec and
bundle still on a deprecated part. `tests/config/golfer_model_ratchet` fails
when a new spec or bundle uses a deprecated part, and when a listed file was
migrated or removed without deleting its entry. The list only shrinks.
