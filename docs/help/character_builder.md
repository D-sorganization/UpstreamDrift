---
title: Character Builder
tile_id: character_builder
status: complete
---

# Character Builder

## Purpose

Character Builder creates and edits humanoid URDF models with anthropometric
scaling, so a subject-specific model can be produced from a small number of
scalars and then used in MuJoCo, Drake, Pinocchio or any other supported
engine. It also converts between model formats, validates and compares URDF
files, composes models from parts, computes inertia tensors, and manages a
local model library.

The tile opens a native PyQt6 builder (`src/tools/character_builder`) that
compiles a golfer to the `full-body-v1` specification used by every physics
engine and exports it as spec JSON, URDF, MJCF or OpenSim XML; the same
operations are served by `/api/character-builder/*`. The original URDF
command-line workflow (`model-gen`,
`src/shared/python/model_generation/cli/main.py`) remains available. Declared
capabilities: `urdf_generation`, `anthropometry`, `mesh_generation`,
`collision_geometry`.

## Inputs

CLI subcommands and their arguments, from the parser in
`model_generation/cli/main.py`:

| Subcommand         | Arguments                                                                         | Unit                                |
| ------------------ | --------------------------------------------------------------------------------- | ----------------------------------- |
| `generate`         | `name`, `-o/--output`, `--height`, `--mass`, `--proportions` (JSON), `--humanoid` | -, path, m, kg, JSON object, flag   |
| `convert`          | `input`, `-o/--output`, `--from-format`, `--to-format`, `-n/--name`               | path, path, format id, format id, - |
| `validate`         | `input`, `--json`                                                                 | path, flag                          |
| `diff`             | `file_a`, `file_b`, `--json`                                                      | path, path, flag                    |
| `info`             | `input`, `--json`                                                                 | path, flag                          |
| `library list`     | `-c/--category`, `-s/--source`, `--search`, `--json`                              | -                                   |
| `library add`      | `input`, `-n/--name`, `-c/--category`, `--tags` (comma separated)                 | path, -, -, -                       |
| `library download` | `model_id`, `-o/--output`                                                         | -, path                             |
| `library import`   | `--query`, `--url`, `--min-stars` (default 10), `--limit` (default 10), `--json`  | -, URL, count, count, flag          |
| `compose`          | parts, `-o/--output` (required), `-n/--name`                                      | path, path, -                       |
| `inertia`          | shape, `mass`, shape dimensions, `--json`                                         | -, kg, m, flag                      |

Global flags include `--verbose`, `--quiet` and `--version` (reported as
`model-gen 1.0.0`).

The Python surface documented in the quickstart takes body parameters directly:

| Parameter       | Meaning        | Unit or range            |
| --------------- | -------------- | ------------------------ |
| `height_m`      | subject height | m                        |
| `mass_kg`       | subject mass   | kg                       |
| `muscularity`   | build          | 0.0 slim to 1.0 muscular |
| `gender_factor` | build          | 0.0 female to 1.0 male   |

Presets supply these values instead. `character_presets.md` lists them,
including `average` (1.75 m, 75.0 kg), `athletic` (1.80 m, 80.0 kg),
`male_average` (1.78 m, 80.0 kg), `female_average` (1.65 m, 62.0 kg),
`tall_male` (1.93 m, 88.0 kg, described as 95th percentile height per CDC),
`petite_female` (1.55 m, 52.0 kg, 5th percentile per CDC), `child_8yo`
(1.28 m, 26.0 kg, CDC growth charts 50th percentile) and `senior_70yo`
(1.70 m, 72.0 kg, NHANES average).

### Spec-Native Builder (Desktop Tool and API)

| Input                                        | Unit / type                                                                                               | Notes                                                                                                                                       |
| -------------------------------------------- | --------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| Preset                                       | `tour_average_male`, `tour_average_female`, `junior`, `senior`, `anthro_driver`, `anthro_iron7` or Custom | JSON files in `humanoid_character_builder/presets/data`, validated by `character_preset.schema.json`. Editing any value switches to Custom. |
| `stature_m`                                  | m, 1.20 to 2.30                                                                                           | Scales De Leva segment lengths.                                                                                                             |
| `mass_kg`                                    | kg, 30 to 200                                                                                             | Body mass without the club. De Leva fractions set the upper body; the Rajagopal legs, scaled uniformly, carry the rest (#12199).            |
| `trunk_scale`, `arm_scale`, `shoulder_scale` | dimensionless, 0.7 to 1.4                                                                                 | Trunk length, arm lengths, biacromial breadth.                                                                                              |
| `grip_roll_deg`                              | deg, -180 to 180                                                                                          | Hand roll about the shaft.                                                                                                                  |
| `club`                                       | `driver` or `iron7`                                                                                       | Copied into the spec with its mass properties.                                                                                              |

From Python, `SpecCharacterParameters(handedness="left")` builds the
left-handed golfer: the exact sagittal mirror of the right-handed spec
(#15682). `params_from_spec` recovers the side, and the grip-binding manifest
makes the right hand the lead hand. The desktop form, the web panel and the
API do not offer the side yet; they build right-handed characters.

Outputs: the specification (sorted-key JSON, byte-identical for equal inputs,
SHA-256 shown in the summary), a URDF, an MJCF, an OpenSim model and a glTF
skinned mesh (see below). API: `GET /character-builder/presets`,
`POST /character-builder/build`, `/preview` and
`/export/{spec|urdf|mjcf|osim|gltf}`.

### Web Character Builder

The React page `ui/src/pages/CharacterBuilder.tsx` embeds
`CharacterSpecPanel` (`ui/src/components/character/CharacterSpecPanel.tsx`),
the same spec-native builder as a web panel: a preset select, sliders for
`stature_m`, `mass_kg`, `trunk_scale`, `arm_scale` and `shoulder_scale` (same
ranges as the table above) and a club select (`driver`, `7 Iron`). Preview
calls `/api/character-builder/preview` then `/api/character-builder/build`
and shows total mass, body and joint counts, and a per-body mass table.
Export buttons (Spec JSON, URDF, MJCF, OpenSim, glTF) download through
`/api/character-builder/export/{fmt}`.

`AppearancePanel` (`ui/src/components/character/AppearancePanel.tsx`) sits
alongside it: selects for skin tone, clothing, club finish, headwear and
ground, plus an Export Appearance download. The appearance export is bound
to the current spec character: it sends the spec request body as
`character` in the export request, and the server compiles that character,
stamps the compiled spec's hash onto the appearance document as
`spec_sha256`, and names the download `<preset>_<sha8>.appearance.json`.

### Appearance (`appearance-v1`)

An appearance document (schema version `appearance-v1`,
`src/shared/python/model_appearance/schema.py`,
`appearance_v1.schema.json`) is the purely visual counterpart to a physics
spec: skin tone (the swatches `skin_1` to `skin_8`, light to dark; default `skin_2`.
The older names `skin_light`, `skin_medium`, `skin_tan` and `skin_dark` remain
as aliases of `skin_2`, `skin_4`, `skin_6` and `skin_8`),
a clothing preset (`none`, `golf_polo_shorts`, `golf_polo_trousers` —
each maps an anatomical part such as `torso` or `thigh` to a material; an
unmapped part shows skin), a club finish (`satin_steel`, `chrome`,
`graphite`, `black_pvd`, `wood_hickory`, `persimmon_mahogany`,
`titanium_975d`, `modern_carbon`), headwear (`none`, `hair`, `cap`, defaulting to
`hair_brown` (mid brown) or `cap_navy`; the hair palette is `hair_black`,
`hair_dark_brown`, `hair_brown`, `hair_light_brown`, `hair_auburn`,
`hair_blond` and `hair_grey`) and a ground material (`turf`, `studio_floor`).
The default golfer (light skin, mid brown hair, polo and charcoal trousers)
and both palettes live in one contract, `src/config/appearance_defaults.json`,
read by `model_appearance/defaults.py`; the web UI reads a generated module
(`python3 -m scripts.generate_appearance_defaults_ts`, kept fresh by a test).

**Colour space.** Every colour is authored as non-linear sRGB (0 to 1). MuJoCo
`rgba` takes the values directly; three.js converts sRGB to linear through its
own colour management, and the UI passes hex strings unchanged. No global
linearisation is applied anywhere.

Named materials (`library.py`) are metallic-roughness PBR definitions
(base colour, roughness, metallic, optional texture); an unknown name
fails closed with `ValueError`.

The sidecar lives beside its spec file, named by `appearance_path_for`
(`<spec-stem>.appearance.json`), and appearance never changes the physics
spec hash: `physics_spec_sha256` hashes the spec with `visual_hints` and
`appearance` keys removed, so editing appearance alone cannot perturb a
hash a simulation depends on. API: `GET
/character-builder/appearance/library` lists every pickable choice and
material; `POST /character-builder/appearance` builds and validates a
document; `POST /character-builder/appearance/export` returns it as a
downloadable JSON sidecar (route `src/api/routes/character_appearance.py`,
service `src/api/services/character_appearance_service.py`).

### Custom Skin, Hair and Clothing Colours

Beyond the palette ids, the golfer's skin, hair, shirt and trousers/shorts can
take any `#rrggbb` colour (HRG-B2, #13167). A custom colour is written as an
entry of the document's `materials` map, authored in non-linear sRGB
(`byte / 255`):

| Control               | Document field written                                                                                          |
| --------------------- | --------------------------------------------------------------------------------------------------------------- |
| Custom Skin Color     | `materials.custom_skin`; `skin_tone` is set to `custom_skin`                                                    |
| Hair Color            | `materials.custom_hair`; `head.headwear_material` is set to `custom_hair` (needs headwear `hair`)               |
| Shirt Color           | the library material the clothing preset gives the torso (`polo_white`, `polo_navy`) is overridden by that name |
| Trousers/Shorts Color | the preset's pants material (`trousers_charcoal`, `shorts_khaki`) is overridden by that name                    |

Roughness, metallic and texture of the overridden material are kept, so only the
colour changes; shoes and gloves keep their library materials. Every surface
writes the same values: the desktop group box (a **Pick...** button that opens
the Qt colour dialog, and a **Reset** button that clears the custom colour), the
web panel (`<input type="color">` with Reset) and the export CLI. The single
writer is `model_appearance/appearance_selection.py` (`apply_overrides`); the web
serializer `appearanceDocument.ts` mirrors it and both are held to
`tests/fixtures/appearance/colour_roundtrip.json`.

**Precedence for an export** (`resolve_appearance`): an explicit override, then
the selected appearance document or `<spec>.appearance.json` sidecar, then the
contract defaults. A remembered GUI selection may pre-fill a picker but never
feeds an export implicitly, so an export is reproducible from its arguments.

**Legacy `simulation_config.json`.** Its `colors` block (the MuJoCo Docker
simulation and the Tk dm_control GUI) is deprecated and now emits a
`DeprecationWarning`; the readers still honour it. Convert a config once with
`overrides_from_legacy_config(config)` (skin, shirt and pants become hex
overrides) and keep the result as an appearance document.

### Desktop Appearance Picker

The desktop builder's Appearance group box picks a skin tone, clothing
preset, club finish, headwear and ground material from the shared
`model_appearance` library (`src/tools/character_builder/core.py`), reusing
`src/api/services/character_appearance_service.py` so the picked names and
materials are the same ones the web appearance/material picker offers
(CMB-7e, #11658). Export Appearance writes an `appearance-v1` sidecar bound
to the current spec hash, named to match the desktop spec export's own stem
(`custom_<sha8>.appearance.json`), so it sits beside that spec file.

### glTF Skinned Body Export

`export_character(character, "gltf")` (and `/character-builder/export/gltf`,
plus the desktop "Export glTF" button) returns a glTF 2.0 document built by
`src/shared/python/model_appearance/skinned_body.py`: one bone per spec body,
and a triangle mesh lofted from the same capsules `visual_skeleton.py` draws,
rigidly skinned so every vertex is weighted 1.0 to the single bone whose
capsule produced it (smooth blending across a joint is a follow-up). The mesh
is procedurally generated from the spec skeleton alone — it contains no
third-party assets; MakeHuman (CC0) and SMPL-X are not used in this slice,
since SMPL-X's licence restricts commercial use and would need owner
approval. The export is visual only: it never feeds back into mass, inertia
or contact, and carries the compiled spec's SHA-256 in `extras.spec_sha256`
so a viewed mesh can always be tied back to its physics spec. The scene is
Y-up as glTF requires: the spec's up axis (opposite gravity, `+Z` for the
shipped presets) is rotated onto `+Y`, and each bone node's local translation
and rotation are the spec joint offset, so setting a bone's global transform
to that rotation times its `spec_body_poses` pose reproduces the posed skin.
Passing a spec-coordinate trajectory (`spec_motion_bone_poses`) to
`skinned_body_gltf(body, motion, fps=...)` adds one glTF animation with a
translation and a rotation channel per bone, so any glTF viewer (three.js
included) plays spec motion on the skin without a physics engine.

## Outputs

| Output                      | Description                                                                 | Unit                          |
| --------------------------- | --------------------------------------------------------------------------- | ----------------------------- |
| URDF XML                    | written to `--output` (parent directories created) or logged to the console | -                             |
| Converted model             | URDF, MJCF or Simscape output per `--to-format`                             | -                             |
| Validation report           | pass or fail with per-error messages; `--json` for machine reading          | -                             |
| Diff report                 | differences between two URDF files; `--json` available                      | -                             |
| Model info                  | model summary for one URDF; `--json` available                              | -                             |
| Library listing and entries | model id, name, category, source, tags                                      | -                             |
| Inertia tensor              | for a named shape and mass                                                  | kg m^2                        |
| Exit status                 | 0 on success, 1 on a build failure, missing input or invalid JSON           | -                             |
| Subject record              | schema-versioned JSON via `save_subject` in the anthropometrics pipeline    | -                             |
| URDF `<inertial>` blocks    | one per segment, via `write_urdf_inertial`                                  | mass in kg, inertia in kg m^2 |

## Method

The spec-native path compiles through `compose_anthropometric_document`
(`motion_matching/execution/spec_builder.py`): the De Leva 1996 male table
sets segment masses, centres of mass and inertias, the native upper body is
rebuilt for the subject and the Rajagopal lower limbs are attached at the
subject hip width. The character builder then scales the legs so that the
body mass without the club equals `mass_kg` (#12199). Every leg body's mass
and inertia take one factor, so the Rajagopal mass distribution and centres
of mass are kept, and the legs carry whatever the upper body does not: the
De Leva upper-body segments plus the fixed native hands and L5/S1 joint
solid (1.42 kg). That leg share is 0.35 of body mass at 30 kg, 0.38 at
84 kg and 0.39 at 200 kg, against De Leva's 0.40. The reference capture builds
(`build_anthropometric_spec`) keep the unscaled Rajagopal legs. The desktop
tool and the API share `humanoid_character_builder/spec_export.py`.

The URDF command-line path works as follows.

`cmd_generate` constructs a `ParametricBuilder` with the requested robot name,
applies `set_height` and `set_mass` when given, parses `--proportions` as JSON
into `set_proportions(**proportions)`, optionally calls
`add_humanoid_segments()`, then calls `build()`. A build result that is not
successful is reported error by error and returns exit code 1; otherwise
`result.to_urdf()` is written or printed. `cmd_convert` infers the source
format when `--from-format` is `auto`, using the file suffix: `.slx` and `.mdl`
mean Simscape, `.xml` targeting URDF means MJCF, `.urdf` means URDF.

Anthropometric scaling is the separate `anthropometrics` package documented in
[anthropometrics.md](../user_guide/anthropometrics.md): a `DeLevaEstimator`
turns `subject_id`, `height_m`, `mass_kg` and `sex` into a full subject with
per-segment inertial properties, which are persisted as schema-versioned JSON
and emitted as URDF `<inertial>` elements. The design rationale is
ADR-0009 (`docs/adr/0009-anthropometrics-pipeline.md`).

Optional external model sources are described in the quickstart: SMPL-X for
mesh generation from body scans (`pip install smplx`), and MakeHuman via FBX or
OBJ export followed by the converter tools.

Defining modules: `src/shared/python/model_generation/` (CLI, builders,
converters, library) and `src/shared/python/humanoid_character_builder`
(`quick_urdf`, `BodyParameters`, `CharacterBuilder`).

## Background

Theory and notation for this surface are on [AffineDrift](https://affinedrift.com/articles/degrees-of-freedom-and-dimensionality.html): _Degrees of Freedom and Dimensionality_.

## Limitations

- The spec-native output is unqualified geometry: validated for structure and
  loadability in MuJoCo, Drake, Pinocchio and OpenSim, not against measured
  subjects. The De Leva male table and Rajagopal legs are always used, so the
  female, junior and senior presets only change stature, mass and proportion
  scales, and their values are nominal. The web page still drives only
  `/character-builder/generate`.
- Presets are parameter tables, not validated subjects. The percentile and
  survey attributions in `character_presets.md` describe where the height and
  mass came from; they do not make a generated model a validated
  representation of that population.
- `muscularity` and `gender_factor` are unitless build dials. They are not
  measured quantities and carry no anthropometric guarantee.
- Mesh generation needs optional third-party packages. SMPL-X support requires
  a separate install, and MakeHuman requires exporting from an external
  application first.
- Format conversion is inferred from suffixes. `--from-format auto` decides
  from the file extension, so an unusually named file must be told its format
  explicitly.
- CLI errors are logged and returned as exit code 1. Failures are not raised as
  exceptions, so a script must check the status code.
- The library importer reaches out to GitHub. `library import` filters by
  `--min-stars` and `--limit`; nothing about a third-party model's licensing,
  scale convention or inertial correctness is checked by this tool.
- No simulation happens here. Character Builder produces model files; loading,
  running and validating them is the physics engines' job.

## See Also

- [Build, Dress and Export a Golfer tutorial](../user_guide/character_builder_tutorial.md)
- [Character Builder quickstart](../user_guide/character_builder_quickstart.md)
- [Anthropometrics user guide](../user_guide/anthropometrics.md)
- [Character presets reference](../user_guide/character_presets.md)
- [Engine Selection](engine_selection.md)
- [Project Map](../architecture/PROJECT_MAP.md)

### Hands and Golf Glove

The grip hands are bare and take the skin colour by default (HRG-G1, #13186), so
a custom skin colour colours the hands too. The **Glove** control (desktop combo,
web select, `--glove` on the export CLI) puts the white golf glove on `none`,
`lead`, `trail` or `both` grip hands. The choice is by golf role: the lead hand is
the left hand of a right-handed golfer. The document's `handedness` field
(`right` by default) maps role to side; the compiled spec has no handedness. A
document saved before this option existed has no `glove` field and shows bare
hands.
