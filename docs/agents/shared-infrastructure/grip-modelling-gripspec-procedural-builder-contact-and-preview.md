## Grip Modelling (GripSpec, Procedural Builder, Contact and Preview)

Epic #15122 (HRG-GB) is spread over several packages. Find the layer you need here before adding a module. Physics attachment status per engine is in `docs/development/full_body_models/HANDS_AUDIT.md`; the decision record is `docs/adr/0057-hrg-hx5-articulated-hand-option.md`.

Authoring contract, `src/shared/python/grip_spec/` (GB-1 #15123, engine-free):

- `types.GripSpec` / `HandGripSpec` / `HandSize` are the versioned per-hand spec. `GripSpec.to_grip_pose()` (`projection`) projects onto the legacy `model_appearance.grip_pose.GripPose`, which existing consumers still read.
- `defaults` holds the named geometry defaults. Force and contact numbers never sit on the spec: they come from `providers` (`GripForceProvider`, `ContactParameterProvider` and their registries). `tests/unit/grip_spec/test_grip_spec_literals_guard.py` blocks literal force values.
- `shaft_roll` (GB-1b #15138), `landmarks`, `overlap` presets and `wrist_set` (#16113) cover roll about the shaft, stature-normalised landmarks and the wrist-set prior. `serialization` gives canonical JSON plus a SHA-256; `config` loads CLI and config overrides.

Procedural build, `src/shared/python/grip_build/` (GB-2 #15124 and GB-3 #15125, engine-free and deterministic):

- `builder.FlatHandCurlBuilder` / `build_grip` curl the lead fingers to contact in `finger_order`. `full_builder` and `stages_gb3` add the palm wrap, the thumbs (`thumb`) and the trail-hand link.
- `hand_chain`, `club_sdf` (tapered grip SDF), `geometry` and `contact_protocol` are the kinematics and distance models. `registry` makes builders and contact models swappable by name.
- `receipt` holds the versioned `BuildReceipt` and `BuildStatus`. `goldens` checks against `docs/development/full_body_models/evidence/grip_builder/grip_builder_goldens.json`.
- `src/shared/python/grip_contact/hand_chain.py` (#16296) is a second, standalone lead-hand curl-to-contact chain with its own `hc-0.1.0` receipt. See the 2026-12-06 entry in `docs/operations/cartographer-suggestions.md` before extending either chain.

Preview: `src/tools/grip_build_preview/` (GB-4 #15126) is a headless CLI (`python3 -m src.tools.grip_build_preview`, not a launcher tile). It turns builder output into frames (`stage_timeline`, `frame_plan`, `render`) and writes GIF, MP4 or stills (`export`). For static mesh previews use `model_appearance.grip_preview_matplotlib`.

Contact, margin and grip loss, `src/shared/python/grip_contact/`:

- `contact_topology` holds the one canonical `GripStyle` (overlap, interlock, ten-finger) and its sites and pairs. `pad_layout`, `pad_contact`, `pair_contact` and `palm_thumb_pad` are the pad laws. `bushing_law` is the engine-agnostic bushing used by MuJoCo and Pinocchio. `interface` and `parameters` describe the hand–club interface.
- `grip_geometry` is the one source of club grip sizes. `grip_force_limit` holds the per-hand `grip_force_limit_n` (HX4), and `friction_band` the cited friction regimes.
- `grip_margin` and `grip_margin_swing` give the Coulomb margin over a swing. GB-5b (#15128) is the offline slip and release predictor: `grip_loss_loads` → `grip_loss_state` (hysteretic breakaway) → `grip_loss_evaluator`, configured by `grip_loss_config`.
- `capability_inventory` (data in `src/config/grip_capability_inventory.json`) and `binding` connect each engine's hand-bearing models to the topology.
- `src/shared/python/grip_control/` (GB-7 #15131) is the pluggable per-finger clamp controller: `FingerClampController` protocol, name registry (`constant_squeeze`, `pd_closure`, `impedance`, `mujoco_pd`), and provider-resolved per-segment force limits (default `"unlimited"`). See `docs/development/grip_clamp_controller.md`.

Visual hands, `src/shared/python/model_appearance/`: `grip_pose` (legacy pose), `grip_hand_mesh` and `grip_hands` (the analytic curled capsule hand), and `hand_backends/` (registry of capsule, skinned human, Shadow and MyoHand backends, with their own contact and finger solvers such as `contact_solver` and `procedural_finger_solve`). Grip roll convention: `motion_matching.grip_roll`, enforced by `grip_roll_guard` (`src/config/grip_roll_guard.json`). Fitted grip from capture: `motion_matching.grip_fit`, `grip_fit_modes` and `grip_contract`.

Engine side, MuJoCo first (`src/engines/physics_engines/mujoco/python/`): `grip_efc` (weld wrench), `grip_bushing`, `grip_contact_sim`, `grip_hold_calibration` (μ_crit), and the `grip_lab_adapter` Shadow and Allegro fixture (not a qualified golfer). No non-weld swing clamp (GB-6 #15129) exists on `main` yet; the per-finger clamp controller (GB-7 #15131) ships in `grip_control/` with a MuJoCo reference implementation, and the weld stays the default everywhere.
