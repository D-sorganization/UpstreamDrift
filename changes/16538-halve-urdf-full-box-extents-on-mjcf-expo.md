---
issue: 16538
summary: "Halve URDF full box extents on MJCF export so golfer.xml carries true MJCF half-extents"
dl_state: "in_review"
next_step: "Independent exact-head review by a non-Qwen provider; the author lane must not arm."
branch: "qwen-ud16538-tdd"
paths: "src/tools/model_converter/mjcf_exporter.py,src/engines/physics_engines/pinocchio/models/spec/golfer_canonical.yaml,src/engines/physics_engines/mujoco/models/generated/golfer.xml,src/config/engine_model_inventory.json,src/config/grip_bindings/mujoco_golfer.json,tests/unit/tools/model_converter"
---

`export_mjcf` copied the canonical box sizes straight into the MJCF `size`
attribute, but those are URDF full extents (the same numbers the URDF exporter
writes) while an MJCF box takes half-extents: golfer.xml shipped a 0.52 m foot,
a 0.20 m-wide foot and a 0.24 m club head. Boxes are now divided by two on
export, matching `model_generation.converters.mjcf_converter`. The exported weld
also pinned `relpose="0 0 0 1 0 0 0"`, demanding club_shaft coincide with
hand_right 0.46 m away, and `integrator="RK4"` holds contact forces constant
across a step; both left the zero-control rollout unstable (2.0e3 rad/s^2 at
qpos0, 2.1e5 rad/s peak). The weld now compiles at the captured relative pose,
the integrator is `implicit`, and the canonical pelvis drops 0.98 -> 0.945 m so
the corrected soles still rest on the floor. One-second zero-control rollout:
peak 7.0 rad/s, pelvis holds (-0.011, 0.000, 0.940) m. Regenerated golfer.xml,
InitModelParameters.m and the model-converter goldens, and re-pinned both
generated-model hashes. Panels th_de13fbba393c / th_c2302e12ade2.
