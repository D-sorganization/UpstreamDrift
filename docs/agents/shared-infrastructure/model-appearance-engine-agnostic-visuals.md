### Model Appearance (Engine-Agnostic Visuals)

`src/shared/python/model_appearance/` — purely visual, never read by physics.

- `schema` — `appearance-v1` document (`document_from_dict`, `load_appearance`,
  `appearance_path_for`), JSON Schema `appearance_v1.schema.json`, and
  `physics_spec_sha256` (spec hash that ignores visual-only keys).
- `library` — named PBR materials, skin tones, clothing presets, club finishes,
  `classify_body` (body name to anatomical part).
- `geometry` — `lofted_segment` / `ellipsoid_mesh` smooth meshes.
- `body_meshes` — **Body meshes** (R8, #12685): the one shared appearance and
  anthropometry spec. `resolve_appearance(spec, doc, club=None, head_mesh=None)`
  returns a `ResolvedAppearance` (`meshes`: one `BodyMesh` per mesh with
  `body`, `label`, `mesh_in_body_frame` in the SPEC body frame and
  `material_name`; `materials`;
  `head_mesh` slot for R7 #12687); `body_meshes(...)` is the list alone and
  `section_size(spec, body)` the trunk sizing (spec `visual_hints` ML/AP
  semi-axes; `library_default` only without hints). Emitters translate it and
  never read `PART_RULES`/`PART_RADIUS_M`/coverage tables; an engine whose body
  frame differs (MuJoCo follower frame) transforms explicitly. OBJ export for
  MeshCat/OpenSim: `native_viewer_export.backends._body.body_mesh_files`.
  Default outfit `golf_polo_trousers` (`library.TROUSERS_MATERIAL` on pelvis
  and legs, hip to ankle via `garment_coverage`); grey plain palette:
  `library.PLAIN_PALETTE` / `plain_rgba`. Reference:
  `docs/development/full_body_models/appearance_reference/shared_appearance_spec.tex`.
- `club_face_marking` (#15150) — opt-in score lines and face colour for the drawn
  head (`club_face_marking_settings.json`, default off). Reuses `club_head_mesh`
  for the face normal and centre; adds `head_face` / `face_lines` parts that
  follow the head on a chain shaft. OpenSim STL assets keep three parts.
- `grip_pose` — the one two-hand grip definition (`DEFAULT_GRIP_POSE`, lead above trail, positions mirroring the spec `GripInterface`, spacing, V angles, overlap/interlock/ten-finger, `HAND_GRIP_ANCHOR_IN_HAND_M`). Engines import it; never keep per-engine hand offsets. Residual series: `grip_contact.closure_series` (`GripClosureSeries`, unavailable is `None`, never zero); report: `python3 -m scripts.grip_closure_report`.
- `grip_hand_mesh` / `grip_hands` — **deprecated capsule hands** (#15648; the current
  model is the skinned human pair, `skinned_club_hands`, see
  [Golfer Model Versions](../golfer_model_versions.md)) — curled-finger hand meshes wrapped on the grip
  (`build_grip_hand_mesh`, hand-grip frame) and their placement on a `ClubAssembly`
  grip in the club-body frame (`grip_hand_frame`, `grip_hand_meshes`,
  `assembly_meshes_with_hands`). Draw the hands on the club body with the club;
  MuJoCo (`appearance_layer`), MyoSuite and the Drake/Pinocchio MeshCat
  backends (`native_viewer_export.backends._club`) already do.
- `head` — parametric visible head (skull, eyes, brows, nose, mouth, ears, neck,
  optional hair or cap), `build_head_parts`, `resolve_head_anchor` (the spec
  `Head` body on the neck at the cervicale; head length from de Leva), and
  `head_override_rotation`. Licence: procedural geometry, CC0-1.0, no third-party mesh.
- `face_basis_transfer` (#16719) — `bind_to_surface` (closest surface point as
  barycentric weights) and `transfer_face_basis` (aligned source shape targets
  to a masked `face_fit.FaceBasis` on the canonical head landmarks).
- `face_embedding` (#16719) — `open_sface_embedder` (hash-pinned OpenCV Zoo SFace
  on the CPU); its `embed` feeds `face_qc.score_likeness` and its `pin` feeds
  `face_determinism`.
- `face_match_pipeline` (#16719) — the Phase 1 AC1 composition: `match_face_photos`
  poses the fit and held-out photos into the canonical frame, fits one shared dense
  identity (`face_fit.fit_face_identity` over `FaceBasis.dense_identity`), then
  returns a `FaceMatchReceipt` carrying the matched mesh, the `face_rig_qc` probe and
  one fail-closed verdict per name in `GATE_NAMES` (boundary zeroing, face-box
  normalised held-out landmark RMS, rig, SFace cosine, cross-host determinism via
  `face_determinism.compare_host_runs`). A held-out photo that is also a fitted photo,
  or whose yaw is past the pose-match bound, is refused rather than scored.
- `head_mesh` (R7 #12687) — the realistic head behind the same slot: document field
  `head.model` (default `cc0_mesh` since #12949, owner ruling; `parametric` stays selectable, and a document with `headwear: cap` and no `model` keeps the parametric cap) makes `build_head_parts` return
  `skin_mesh` and (`headwear: hair`) `hair_mesh` from `assets/head_cc0/head_cc0.npz`,
  a MakeHuman-derived CC0 asset with `PROVENANCE.json` (source URL, author, licence
  text, sha256). `load_head_asset` fails closed on a hash, licence or geometry
  mismatch; `headwear: cap` is refused. Engines need no code: MuJoCo `head_visual`,
  the OBJ export `_head` and the `ResolvedAppearance.head_mesh` reference all
  follow the slot. Reference: `appearance_reference/cc0_head.tex`.
- Document fields `head` (`enabled`, `headwear` none/hair/cap, `scale`,
  `forward_axis`/`up_axis`, `orientation_override`) and `body_model`
  (`ellipsoid`; `meshes` is rejected until CMB-6 #11657 lands).
- Gaze channel: `head.orientation_override` (`frame` parent/world, `yaw_rad`,
  `pitch_rad`, `roll_rad`, `channel` name) detaches the visual head onto a massless
  mocap body; `head_visual.drive_visual_head(model, data, yaw, pitch, roll, frame)`
  places it per frame. Axes: x forward, y left, z up; yaw left-positive, pitch
  up-positive, roll toward the right shoulder. OSV-3 #11729 drives it for engines
  without a neck.
- `body_skin_*` — **Skinned CC0 body** (#15299, opt-in with
  `subject.body_visual_backend: "skinned_cc0"`; the loft stays the default): one
  MakeHuman CC0 surface in `assets/body_skin_cc0/body_skin_cc0.npz` (rebuilt and
  checked by `build_body_skin.py`, sources in `PROVENANCE.json`), drawn over the
  model instead of the per-body loft meshes. Hands, head, feet and club keep their
  own models. Appearance only: masses, inertias and coordinates are unchanged.
  - `body_skin_fit` — `load_body_skin`, `fit_body_skin` (each limb to its own
    model joints, per side), `match_wrists` (forearm ends under the skinned
    hand's wrist section), `slim_share` mix of the stored slim build.
  - `body_skin_dress` — `dress_skin` cuts skin, shirt and trousers layers;
    `shaped_body` is the evened chest the clothes hang on.
  - `body_skin_attire` — the attire worn (`subject.body_attire`): plain garment
    colours, trim and belt settings, all in `attire_settings.json` (#17211).
  - `body_skin_trim` — closed rings on the garments' open edges with the
    garments' weights: `shirt_trims` (collar, tipping, cuffs) and `waist_belt`
    (belt, buckle). Measured at rest and, for the belt, at the synthetic swing
    poses only; a trim is drawn, with no cloth or contact model behind it.
  - `body_skin_placket` — `shirt_placket` builds the polo's placket strip and
    two buttons on the shirt's front from `PlacketSettings`, as thin closed
    solids carrying the shirt's weights (#17211); geometry only until the
    export draws it.
  - `body_skin_crest` — `shirt_crest` binds the shield and mark to the left chest (#17211).
  - `body_skin_period` — `shirt_tie` and `leg_socks` build the period attires' tie and
    knee-high socks with cuffs; `dress_for` applies an attire's garment lengths (#16432).
  - `body_skin_pose` — shoulder and neck weight smoothing, `pose_skin`.
  - `body_skin_export` — body roles, bind pose and bones per layer.
  - `body_skin_mesh` — normals, areas, relaxation, level-set cut, and the
    surface checks `folded_faces` and `area_ratio`.
  - Every number is a setting with its source in `assets/body_skin_cc0/*.json`;
    `subject.body_skin_profile` (for example `showpiece`) selects overrides.
  - MuJoCo: `body_skin_layer.attach_body_skin` writes one `<skin>` per layer;
    `posed_skin_layers(model, data)` returns the drawn surface at a pose
    without a renderer.
- MuJoCo translation: `src/engines/physics_engines/mujoco/python/appearance_layer.py`
  via `attach_visual_layer(..., appearance=doc)`; the head is `head_visual.py`
  (`with_head=True` adds only the head to the legacy capsule layer, used by MyoSuite).
  Drake, Pinocchio and OpenSim native viewers use
  `src/tools/native_viewer_export/backends/_head.py` (OBJ per part).
