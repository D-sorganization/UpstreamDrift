# Cross-Engine Parity Specification

> [!WARNING] > **SUPERSEDED (2026-09-17)**: The claims and engine readiness statuses in this document are superseded by the Matched Swing Program single source of truth. See [`docs/development/matched_swing_program/README.md`](../../docs/development/matched_swing_program/README.md) for authoritative physical gates, engine qualification status, and run evidence.

The 3D Golf Model project simulates and motion-matches a golf swing on five
physics engines. Today only the **Simscape Multibody** implementation is at
production grade (see [Simscape_Multibody_Models/3D_Golf_Model/PROJECT_SPEC.md](Simscape_Multibody_Models/3D_Golf_Model/PROJECT_SPEC.md)).
This document defines the **contracts every engine must implement** so that
all five produce comparable results on the same measured swing, share the
same loaders + cost function + visualisation, and are interchangeable behind
a single `fit_swing(target, engine, options)` call.

> **Audience:** every contributor (human or agent) implementing or modifying
> a physics-engine wrapper under `src/engines/physics_engines/`.
>
> **Status:** spec landed; per-engine implementations tracked in the issues
> linked at the bottom of each section (SUPERSEDED by matched_swing_program).

---

## 1. The five engines and their roles

| Engine                 | Path                                                   | License     | Strengths                                                                                             | Why we have it                                                       |
| ---------------------- | ------------------------------------------------------ | ----------- | ----------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------- |
| **Simscape Multibody** | `src/engines/Simscape_Multibody_Models/3D_Golf_Model/` | MATLAB Home | Primary path. Full Stateflow torque polynomial, integrated Simulink toolchain                         | Reference implementation; ground-truth oracle for every other engine |
| **MuJoCo**             | `src/engines/physics_engines/mujoco/`                  | Apache-2.0  | Speed (orders of magnitude faster than Simscape), MJCF model authoring, GPU-friendly contact dynamics | Production training datasets + real-time inference                   |
| **Drake**              | `src/engines/physics_engines/drake/`                   | BSD-3       | Rigorous multibody dynamics, automatic-differentiation gradients, mathematical-program optimization   | Gradient-based fitting; verifiable optimization                      |
| **Pinocchio**          | `src/engines/physics_engines/pinocchio/`               | BSD-2       | Fastest articulated-body algorithms in robotics; analytical Jacobians and Hessians                    | Online inference, embedded deployment, real-time analysis            |
| **OpenSim**            | `src/engines/physics_engines/opensim/`                 | Apache-2.0  | Biomechanics-grade muscle models, peer-reviewed model library, clinical credibility                   | Muscle-level analysis (post-MVP); body-marker IK                     |

Each engine consumes the **same** target struct + cost function + visualisation
contracts. The differences are in the forward simulator and (eventually) the
optimizer.

---

## 2. Parity contracts (the things every engine must implement)

### 2.1 Target schema (immutable across engines)

Every engine reads a `ClubTarget` struct (Python) / `target` struct (MATLAB)
**unchanged** from the canonical schema in
[3D_Golf_Model/matlab/motion_matching/shared/CLUB_IK_SPEC.md](Simscape_Multibody_Models/3D_Golf_Model/matlab/motion_matching/shared/CLUB_IK_SPEC.md):

```python
@dataclass(frozen=True)
class ClubTarget:
    time:       np.ndarray   # (N,)   simulation timegrid in seconds
    grip:       np.ndarray   # (N,3)  PRIMARY anchor — mid-hands position (m)
    grip_quat:  np.ndarray   # (N,4)  PRIMARY anchor — mid-hands orientation [w,x,y,z]
    clubhead:   np.ndarray   # (N,3)  secondary
    club_quat:  np.ndarray   # (N,4)  secondary
    impact_idx: int
    events:     dict | None  # A/T/I/F samples + CHS_mph
    source:     SourceProvenance
```

**Engine-specific loaders are forbidden.** Use the canonical Python
loader in `shared/python/motion_matching/load_club_target.py` (which mirrors
the MATLAB `load_club_target_excel.m`). Issue #PARITY-LOADERS tracks the
promotion of this code to a shared package every engine imports from.

### 2.2 Forward-sim wrapper

Every engine ships a function with this signature:

```python
def simulate_with_coefficients(
    theta: np.ndarray,            # (n_joints * 7,) polynomial torque coefficients
    options: SimOptions = ...,    # engine-agnostic options struct
    initial_pose: dict | None = None,   # *StartPosition* / *StartVelocity* overrides
) -> SimOut:
    ...
```

The flattened `theta` layout is canonical across all engines: each joint owns
one contiguous seven-coefficient block `[A, B, C, D, E, F, G]`, and column `k`
is the coefficient on `t^k`. In other words, each engine must evaluate
`tau_j(t) = A_j + B_j*t + C_j*t^2 + ... + G_j*t^6` for the same flat `theta`.

Returning the canonical `SimOut`:

```python
@dataclass(frozen=True)
class SimOut:
    time:       np.ndarray   # (N,)
    q:          np.ndarray   # (N, n_joints)   joint angles (rad)
    qd:         np.ndarray   # (N, n_joints)   angular velocities (rad/s)
    qdd:        np.ndarray   # (N, n_joints)   angular accelerations
    tau:        np.ndarray   # (N, n_joints)   joint torques (N·m)
    grip:       np.ndarray   # (N,3)  PRIMARY world position
    grip_quat:  np.ndarray   # (N,4)  PRIMARY world orientation
    clubhead:   np.ndarray   # (N,3)  secondary world position
    club_quat:  np.ndarray   # (N,4)  secondary world orientation
    solver_status: str       # "success" | "warning" | "failed"
    duration_s: float        # wall-clock for instrumentation
```

Equivalence test: every engine must round-trip a fixed `theta` to within
**5 mm grip-position RMSE vs the Simscape reference** at three test poses
(impact, top-of-backswing, address). Tracked by issue
#PARITY-EQUIVALENCE-TEST.

Engine-specific target-synthesis adapters that wrap `simulate_with_coefficients`
must preserve this pose control. MuJoCo exposes `initial_pose` as a keyword-only
argument on `synthesize_target_from_coefficients` and passes it through unchanged
to the forward-sim wrapper.

### 2.3 Cost function (already shared)

The Python cost function at `shared/python/motion_matching/cost.py` mirrors
the MATLAB `compute_cost.m` numerically. It is engine-agnostic — every
engine's fit driver imports it directly. The cost is grip-primary; see
[3D_Golf_Model/matlab/motion_matching/shared/COST_FUNCTION_SPEC.md](Simscape_Multibody_Models/3D_Golf_Model/matlab/motion_matching/shared/COST_FUNCTION_SPEC.md).
**No engine writes its own cost function.**

### 2.4 Fit driver

Every engine ships at least one of:

```python
def fit_swing_<engine>(
    target: ClubTarget,
    options: FitOptions = ...,
) -> FitResult:
    ...
```

Where `FitResult` matches the canonical schema in
[3D_Golf_Model/matlab/motion_matching/shared/CODING_STANDARDS.md](Simscape_Multibody_Models/3D_Golf_Model/matlab/motion_matching/shared/CODING_STANDARDS.md). The optimizer is
engine-specific (scipy.optimize.minimize, Drake MathematicalProgram,
Pinocchio + nlopt, OpenSim StaticOptimization, etc.) but the inputs and
outputs are identical.

### 2.5 Visualisation

Three views per [VISUALIZATION_SPEC.md](Simscape_Multibody_Models/3D_Golf_Model/matlab/motion_matching/shared/VISUALIZATION_SPEC.md):

1. **Trajectory overlay** — measured vs simulated club skeleton + grip path
2. **Error timecourse** — grip position/orientation error, clubhead speed, joint torques
3. **Fit quality card** — single-figure summary for PRs

Engines provide a thin renderer that consumes the canonical `FitResult` +
`ClubTarget` and emits these three figures. Renderers should reuse the
shared Python plotters (`shared/python/motion_matching/plot_*.py`); only
engine-specific 3D viewers (Drake Visualizer, MuJoCo Viewer, OpenSim's GUI,
Meshcat for Pinocchio) need engine-bespoke code.

### 2.5.0 Force-Overlay Channels (ADR-0052, #11285)

Engines expose force/torque overlays through the `ForceTorqueProvider` and
`AxialLoadProvider` capabilities. Wrenches are world-frame (Z-up), SI, and are
the wrench applied to the named body.

| Engine        | Channel                                                                                                   | Source                                                  | Status                                      |
| ------------- | --------------------------------------------------------------------------------------------------------- | ------------------------------------------------------- | ------------------------------------------- |
| **Pinocchio** | `JOINT_REACTION` (`data.f` via RNEA with actual `a`), `JOINT_ACTUATOR` (`tau`), `CONTACT`, axial load (N) | `pinocchio_force_torque.py::PinocchioForceTorqueSource` | FTO-13 (#11298); `force_visualization=FULL` |

### 2.5.1 Ball-flight physical benchmark gate

Ball-flight engines and UI/API adapters must preserve the same measured-shot
calibration envelope. `tests/unit/physics/test_trackman_benchmarks.py` is the
canonical gate:

- Enhanced/Rust-backed simulators must reproduce TrackMan-style driver and
  7-iron carry/apex/time windows.
- Every public `FlightModelRegistry` model must land driver and 7-iron carry in
  the documented measured-shot bands and stay within 10% carry of the registry
  mean for each shot.
- The REST `/tools/ball-flight/simulate` route must return the same benchmark
  family through the shared registry path.
- Vacuum behavior is expressed with `air_density=0` or disabled aerodynamics;
  `drag_coefficient=0` is an explicit zero-drag coefficient and must never be
  silently clamped to a nonzero golf-ball Cd.
- A 5 m/s headwind must reduce driver carry and a 5 m/s tailwind must increase
  driver carry within the benchmark bands.
- Humid-air density uses the two-gas dry-air/water-vapor formula; saturated air
  at 30 C must be less dense than dry air at the same pressure.

### 2.5.2 Force Overlay Channels

Engines that implement `ForceTorqueProvider` (ADR-0052) emit world-frame wrenches by kind. Unavailable channels are omitted, never zero-filled.

| Engine | `joint_reaction`                                 | `joint_actuator`                   | `contact`                           | `gravity` | Axial loads                               |
| :----- | :----------------------------------------------- | :--------------------------------- | :---------------------------------- | :-------- | :---------------------------------------- |
| Drake  | reaction-forces port, rotated from `Jc` to world | net-actuation port (revolute only) | point-pair and hydroelastic results | opt-in    | from joint reactions, single-child bodies |

### 2.5.3 Force Overlay Parity

`tests/integration/cross_engine/test_force_overlay_parity.py` proves every
engine's overlay shows the same physics with the same sign conventions (#11306,
FTO-21). One shared parameter set (`force_overlay_fixtures.py`) feeds one small
model builder per engine, and every case asserts on the provider frame
(`get_force_torque_frame()`) only, through one `assert_wrench` helper with
tolerances set once at the top of the file.

| Fixture                           | Expected (world, Z-up, applied to the body)                                                        | Drake            | Pinocchio                | OpenSim              | MuJoCo                     | Simscape                                |
| :-------------------------------- | :------------------------------------------------------------------------------------------------- | :--------------- | :----------------------- | :------------------- | :------------------------- | :-------------------------------------- |
| Static hanging pendulum           | reaction `(0, 0, +m*g)` at the pivot; axial load `+m*g` (tension)                                  | live             | live                     | live                 | skips until FTO-9 (#11294) | CSV via FTO-18 loader keeps world frame |
| Inverted pendulum held at `theta` | actuator torque `+m*g*(l/2)*sin(theta)` about the axis; axial load `-m*g*cos(theta)` (compression) | live             | live                     | live                 | skips until FTO-9          | not applicable (file-based)             |
| Body resting on ground            | contact forces sum to `(0, 0, +m*g)`; points on the ground plane                                   | hydroelastic box | skips (no contact model) | sphere on half-space | skips until FTO-9          | skips (file-based)                      |

A sign-convention guard flips each expected sign and requires the row to fail,
so the suite cannot pass by accident. Rows skip only for an absent engine or an
absent provider, with the reason in the skip message, and become live without
edits when the provider lands.

CI status: the file is marked `integration` and `requires_<engine>`, and lives
under `tests/integration/cross_engine/`. The `cross-engine-equivalence` workflow
does not yet run the engine rows: its forward-sim step lists three explicit paths,
and the `adapter-core` conformance job collects the directory but its marker
expression excludes `requires_pinocchio`, `requires_drake` and `requires_mujoco`,
so only the unmarked checks and (where installed) OpenSim rows run there. Per-engine
lanes are tracked in #11346.

### 2.6 Body model (humanoid + club)

Every engine has **a single canonical full-body humanoid model** with the
club rigidly attached at the grip via a 6-DOF locked joint (or the
engine-native equivalent). Anatomical conventions:

- Skeleton parity with the Simscape model: **25 generalized velocities
  (6 floating-base + 19 actuated rotational DOFs)** distributed across the
  Hip(6) → Spine(2) → Torso(1) → Scapula(2)+(2) → Shoulder(3)+(3) →
  Elbow(1)+(1) → Wrist(2)+(2) → Hand(rigid) + Club(rigid) chain.
  - **q vs v note:** for floating-base systems the configuration vector `q`
    has **7 elements per floating base** (3 position + 4 quaternion) while
    the velocity vector `v` has **6** (3 linear + 3 angular). Therefore the
    canonical totals are **26 q-positions and 25 v-velocities**
    (= 7 + 19 vs 6 + 19). Engines that flatten the quaternion to a 3-DOF
    Euler triple (e.g. Drake's `RollPitchYawFloatingJoint`) report 25 for
    both `q` and `v`.
  - **Source of truth:** `shared/models/golf_humanoid_topology.yaml`
    (PR #4150 — PARITY-DIMENSIONS). All five engine spec docs derive their
    DOF counts from this file; any discrepancy is a bug in the engine
    spec, not in the topology YAML.
- Segment lengths come from the **same model-workspace constants** the
  Simscape model uses, exposed via a shared YAML at
  `shared/models/golf_humanoid_dimensions.yaml` (issue #PARITY-DIMENSIONS).
- Historical Simscape inertia parameters are quarantined at
  `shared/models/legacy_simscape_parity/golf_humanoid_inertia.yaml`.
  These cylinder/strut constants are not published de Leva anthropometry;
  [ADR-0064](../../docs/adr/0064-de-leva-inertia-migration.md) governs migration
  to the whole-row Table 4 JSON provider and physical re-baselining.

Engine-native files (URDF/MJCF/.osim) are **generated** from the shared YAMLs
by `scripts/build_humanoid_models.py` so they stay in sync. Hand-edited
engine files are forbidden.

### 2.7 Test suite (TDD enforced)

Per [CODING_STANDARDS.md](Simscape_Multibody_Models/3D_Golf_Model/matlab/motion_matching/shared/CODING_STANDARDS.md):

- **TDD**: every public function has a test in the same PR, written first.
  No "tests in a follow-up" PRs.
- **DbC**: preconditions on the `arguments` block (or pydantic / dataclass
  validators in Python); postconditions as `assert` at the end of every
  function.
- **DRY**: no duplicated logic blocks > 5 lines across engines. Promote to
  `shared/python/motion_matching/`.
- **LOD**: no method chains deeper than 2 levels.
- **TDD oracle**: every engine implements
  `synthesize_target_from_coefficients(theta) -> ClubTarget` so that the
  recovery test "synthesize → fit → check theta_recovered ≈ theta_truth"
  is the first test you can write.

### 2.8 Cross-engine leaderboard

Every engine's fit driver writes its `FitResult` to
`results/<trial>/<engine>.json` and the leaderboard helper at
`shared/python/motion_matching/leaderboard.py` aggregates them into a
comparison table. Issue #PARITY-LEADERBOARD wires this up.

### 2.9 Adapter conformance merge gate

Every adapter that touches engine I/O must pass the CC-7 conformance harness
before merge:

```bash
python -m pytest tests/integration/cross_engine -q
```

The harness extends
`src/shared/python/engine_core/cross_engine_validator.py` and runs five
canonical-v2 checks against each registered adapter or stub:

1. `round_trip_state_remap` verifies
   `from_canonical(to_canonical(q)) == q` to `1e-9` across rigid and
   quaternion DOFs.
2. `forward_kinematics_reference_pose` compares FK against known address,
   top-of-backswing, and impact reference poses using the 5 mm end-effector
   tolerance.
3. `inverse_forward_dynamics_consistency` checks that inverse-dynamics torques
   reproduce the requested acceleration through forward dynamics.
4. `post_export_mass_properties` checks post-export mass, CoM, and inertia
   against canonical CC-3 properties.
5. `differential_cross_engine_reference` compares perturbed outputs against the
   selected reference engine within tolerance.

Capability-aware skips are allowed only when the adapter's declared capability
set does not include the tested surface, for example a rigid-only engine
skipping muscle-specific checks. Numerical differences caused by legitimate
solver or contact-model behavior must be recorded in
`tests/integration/cross_engine/divergence_registry.yaml` with engine pair,
check, metric, tolerance, and rationale. An unregistered divergence is a hard
failure.

### 2.10 Address Grip Roll Convention (SHOW-A7 #14731, SHOW-A13 #14738)

All models and bindings share the face-on address grip roll convention
in `src/shared/python/motion_matching/grip_roll.py`: 0° = back of wrist on top
of the shaft (12 o'clock), + counterclockwise toward target. Default address
grip is 15° ± 1°, guarded by `motion_matching.grip_roll_guard`.

---

## 3. Per-engine target architecture (summary)

Detailed implementation plans live in the per-engine spec docs:

- [`physics_engines/mujoco/MUJOCO_PARITY_SPEC.md`](physics_engines/mujoco/MUJOCO_PARITY_SPEC.md)
- [`physics_engines/drake/DRAKE_PARITY_SPEC.md`](physics_engines/drake/DRAKE_PARITY_SPEC.md)
- [`physics_engines/pinocchio/PINOCCHIO_PARITY_SPEC.md`](physics_engines/pinocchio/PINOCCHIO_PARITY_SPEC.md)
- [`physics_engines/opensim/OPENSIM_PARITY_SPEC.md`](physics_engines/opensim/OPENSIM_PARITY_SPEC.md)

<!-- BEGIN GENERATED PARITY MATRIX (MS-70 #10350 / MS-71 #10351) -->

Authoritative cross-engine evaluation is generated by `src/shared/python/motion_matching/parity_report.py` and validated against candidate evidence in `evidence/matched/driver_g1/parity_report.md`.

| Engine        | Comparison Class        | Plant Architecture       | Kinematic Verification | Dynamics Replay                 | Status              |
| :------------ | :---------------------- | :----------------------- | :--------------------- | :------------------------------ | :------------------ |
| **MuJoCo**    | Same-Model Numerical    | `MujocoMatchingPlant`    | ✅ Full-body MJCF      | 🟡 G1 reevaluation              | **In Verification** |
| **Drake**     | Same-Model Numerical    | `DrakeMatchingPlant`     | ✅ MultibodyPlant      | 🟡 Trajectory optimization      | **In Verification** |
| **Pinocchio** | Same-Model Numerical    | `PinocchioMatchingPlant` | ✅ URDF / Pink IK      | 🟡 Crocoddyl / G1 rollout       | **In Verification** |
| **OpenSim**   | Native-Model Observable | `OpensimMatchingPlant`   | ✅ IK / MocoTrack      | 🟡 Anatomical sub-epic (#10394) | **In Verification** |
| **MyoSuite**  | Native-Model Observable | `MyoSuiteMatchingPlant`  | 🟡 `myo_sim` scene     | 🟡 Muscle excitation            | **Development**     |
| **Simscape**  | Native-Model Observable | Reference `.slx`         | ✅ MATLAB Home         | 🟡 R2025b runner qualification  | **Reference**       |

<!-- END GENERATED PARITY MATRIX -->

### 3.1 Simscape Logged Force/Torque Channels (#11303, FTO-18)

`src/engines/simscape/force_channels.py::load_simscape_force_series(csv_path)`
turns the exported dataset columns (`<Group>Logs_<Signal>_<1|2|3>`) into a
world-frame `ForceTorqueSeries` with no MATLAB. The declarative table
`SIMSCAPE_FORCE_CHANNELS` is the single source; `SimscapeAdapter.load_force_series`
delegates to it. A missing column makes that half `None` (never zero) and is
listed in the returned `missing` tuple (`"<label>:force"` / `"<label>:torque"`).

| Label                         | Kind             | Body     | Columns                                                                                                                                 | Frame                | Point                                                     |
| ----------------------------- | ---------------- | -------- | --------------------------------------------------------------------------------------------------------------------------------------- | -------------------- | --------------------------------------------------------- |
| `joint_reaction:<J>`          | `JOINT_REACTION` | `<J>`    | `<J>Logs_ConstraintForceLocal_*`, `..._ConstraintTorqueLocal_*`                                                                         | joint-local, `R @ v` | `<J>Logs_GlobalPosition_*`                                |
| `joint_total:<J>`             | `EXTERNAL`       | `<J>`    | `<J>Logs_ForceLocal_*`, `..._TorqueLocal_*`                                                                                             | joint-local, `R @ v` | same                                                      |
| `joint_actuator:<J>`          | `JOINT_ACTUATOR` | `<J>`    | `<J>Logs_ActuatorTorque{X,Y,Z}` per joint (LScap/RScap/Spine X,Y; LS/RS X,Y,Z; LF/RF Z; Torso none; undriven axes exact 0; torque only) | joint-local, `R @ v` | same                                                      |
| `external:base_on_hip`        | `EXTERNAL`       | `pelvis` | `HipLogs_BaseonHipForceGlobal_*`, `..._TorqueGlobal_*`                                                                                  | world                | `HipLogs_HipGlobalPosition_dim*`                          |
| `grip:total_hand`             | `GRIP`           | `club`   | `CalculatedSignalsLogs_TotalHandForceGlobal_*`, `..._TorqueGlobal_*`                                                                    | world                | `MidpointCalcsLogs_MPGlobalPosition_*`                    |
| `grip:lh_mof` / `grip:rh_mof` | `GRIP`           | `club`   | `MomentandCoupleLogs_LHMOFonClubGlobal_*` / `RHMOF...` (torque only)                                                                    | world                | `LWLogs_LHGlobalPosition_*` / `RWLogs_RHGlobalPosition_*` |
| `grip:midpoint_couple`        | `GRIP`           | `club`   | `MomentandCoupleLogs_EquivalentMidpointCoupleGlobal_*` (torque only)                                                                    | world                | MP position                                               |

`<J>` is one of `LScap, RScap, LS, RS, LF, RF, Spine, Torso`. Rotation:
`R = [[I11, I12, I13], [I21, I22, I23], [I31, I32, I33]]` from
`<J>Logs_Rotation_Transform_I..`, `v_world = R @ v_local`, as in
`calculateForceMoments.m`. A joint-local channel without its rotation is
unavailable, not drawn unrotated. Every R is validated orthonormal (default
tolerance 1e-6, keyword `rotation_tol`); a violation raises `ValueError` naming
the joint and row. The hip uses the Global columns only (`BaseonHipForceHipBase`
is a different frame). The committed trial CSVs log R only to about 6e-3
orthonormality, so loading them needs an explicit `rotation_tol`; the default is
not loosened.

#### Simulation-Output Path (#11304, FTO-19)

`SimscapeOutput` carries an optional `force_columns` mapping (dataset column
name to a finite `(N,)` array, rotations flattened to `_I11.._I33`). The
default `None` is unchanged behaviour. `logsout_to_simscape_output` fills it
from an optional `forces` key of the MATLAB struct, and
`SimscapeOutput.to_force_series()` delegates to
`force_channels.force_series_from_columns`, the same core the CSV loader uses,
so there is one channel table and one rotation convention. A run without
`force_columns` raises `ValueError` rather than returning zeros. The MATLAB
exporter (`extract_sim_out.m` emitting `forces`) and the R2025b channel audit
need a live host and are not part of this Python slice.

---

## 4. Cross-cutting milestones

| ID                     | Title                               | Description                                                                                                                                                                                          |
| ---------------------- | ----------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **PARITY-DIMENSIONS**  | Shared anthropometric YAML          | Pull segment lengths + masses + inertias from the Simscape model workspace into `shared/models/golf_humanoid_dimensions.yaml` and `…_inertia.yaml`. Single source of truth.                          |
| **PARITY-MODEL-BUILD** | `build_humanoid_models.py`          | Generate engine-native URDF/MJCF/.osim from the shared YAML. Run as a CI step so model files never drift.                                                                                            |
| **PARITY-LOADERS**     | Promote shared loaders to top level | Move/refactor `shared/python/motion_matching/cost.py` and add `load_club_target.py`, `align_to_simulation_grid.py`, `synthesize_target_from_coefficients.py` so every engine imports from one place. |
| **PARITY-EQUIVALENCE** | Cross-engine equivalence test       | Fixed `theta` → 5 engines → grip RMSE vs Simscape ≤ 5 mm at three poses. CI gate.                                                                                                                    |
| **PARITY-LEADERBOARD** | Cross-engine leaderboard            | Run all 5 engines on every test trial; emit `LEADERBOARD.md`.                                                                                                                                        |
| **PARITY-DOCS**        | Cross-engine docs currency          | Extend the docs-currency lint to every engine subtree.                                                                                                                                               |

---

## 5. Why this matters

> "We want full humanoid models implemented and we need club traces and
> comparisons to the desired trajectories in here as well." — project owner

Specifically:

1. **MuJoCo** gives us 100–1000× faster simulations than Simscape. Critical
   for population-scale optimization (multistart, evolutionary, RL) and
   real-time inference.
2. **Drake** gives us auto-differentiation through the dynamics, which
   enables gradient-based fitting that converges in seconds rather than
   minutes.
3. **Pinocchio** gives us analytical Jacobians/Hessians that make
   second-order optimizers (Newton, Levenberg-Marquardt) tractable. Useful
   for high-precision fits at the end of the pipeline.
4. **OpenSim** gives us muscle-level forward dynamics. Once body-marker
   data is available, we can solve for muscle activations rather than just
   joint torques — the next research frontier for this project.
5. **Five-way agreement** is the strongest evidence we have the right
   answer. If all five engines, with independent solvers and (semi-)
   independent body model implementations, converge to the same `theta`
   for a given target, the result is robust.

---

## 6. Working agreements

Same as PROJECT_SPEC.md plus:

- **No engine-specific cost or loader code.** If you find yourself needing
  it, you've found a missing abstraction in `shared/python/motion_matching/`
  — file an issue and lift the abstraction first.
- **Engine assets are generated**, not hand-edited. If you need to
  customize an engine model, edit the shared YAML and regenerate.
- **Every engine PR includes the equivalence test result** in its body.
- **Cross-engine PRs come in stages**: model first, simulator second, fit
  driver third, visualisation last. Don't conflate them.

---

_Last updated 2026-05-06 alongside the cross-engine parity issue wave._
