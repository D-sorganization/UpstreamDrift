# UD-D-01: Drake Drift and ZTCF Omit Joint Damping and Spring Force Elements

| Field                    | Value                                                                                                        |
| ------------------------ | ------------------------------------------------------------------------------------------------------------ |
| Audit ID                 | `UD-D-01`                                                                                                    |
| Severity                 | High                                                                                                         |
| Category                 | scientific-accuracy                                                                                          |
| Auditor Confidence       | Confirmed-Reproduced                                                                                         |
| Independent Verification | Confirmed by independent verifier                                                                            |
| Domain                   | [UD-D](../domains/UD-D.md) — Pinocchio and Drake Engine Layers, Engine Protocol and Cross-Engine Consistency |
| Suggested Issue Template | Physics                                                                                                      |
| Suggested Labels         | `physics`, `needs-triage`                                                                                    |
| Size                     | S                                                                                                            |
| Suggested Assignee       | Low-level agent                                                                                              |
| Wave                     | 1                                                                                                            |
| Depends On               | None                                                                                                         |
| Related                  | `UD-D-04`                                                                                                    |
| Shares Files With        | `UD-D-02`, `UD-D-05`                                                                                         |
| Owner Decision Needed    | No                                                                                                           |
| Prior Coverage           | ADR-0062 line 174 flags it as "unverified ... A P2 oracle must settle it". Not in the                        |
| Baseline Commit          | `06eb3654b6e3`                                                                                               |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

I built a separate two-link model and compared the adapter with Drake 1.60's own zero-actuation acceleration. Undamped, they agree. With damping 1.2/0.6, the adapter's drift and ZTCF are [-22.49, 69.43] rad/s² and the plant gives [-42.56, 120.87]; the gap equals −M⁻¹Dv. A one-step run at a 0.5 ms time step shows the same gap. I also ran the spring case, which the finding only inferred: [-22.5, 69.4] against [-122.1, 389.4]. SPEC §4 and ADR-0062 both put damping and springs in ZTCF, so the adapter is wrong. The proposed `CalcForceElementsContribution` fix reproduced the plant value.

On the shipped golfer at random joint speeds (3 rad/s standard deviation), the omitted torque reached 24 N·m.

**Correction:** the 43 golfer joints do not all have damping 2; values run from 0.5 to 5, with ten at 2.

## Locations

- `src/engines/physics_engines/drake/models/generated/golfer.urdf`
- `src/engines/physics_engines/drake/python/drake_forces.py`
- `src/engines/physics_engines/drake/python/drake_physics_engine.py` (lines 623-649)
- `tests/engines/drake/test_drake_real_api_parity.py`
- `tests/fixtures/models/double_pendulum.urdf` (lines 95)

## Problem

The Drake adapter computes drift / ZTCF as `-M⁻¹ · CalcInverseDynamics(ctx, 0, gravity_only_forces)`. Drake keeps
joint viscous damping and spring elements out of `CalcInverseDynamics` and out of `CalcGravityGeneralizedForces`;
they enter only through `CalcForceElementsContribution`. The adapter therefore returns the drift of a plant with
all passive joint forces deleted, while its own `step()` integrates the plant with them.

## Evidence

```python
# drake_physics_engine.py
637:     def _passive_acceleration(self) -> np.ndarray:
638:         """Return -M(q)^-1 (C(q,v)v + g(q)) at the current plant context.
...
643:         M = self.plant.CalcMassMatrixViaInverseDynamics(self.plant_context)
644:         bias = self.plant.CalcInverseDynamics(
645:             self.plant_context,
646:             np.zeros(self.plant.num_velocities()),
647:             self._gravity_external_forces(),
648:         )
649:         return cast(np.ndarray, -np.linalg.solve(M, bias))
```

```python
# drake_forces.py
42:     forces = MultibodyForces(plant)
43:     forces.mutable_generalized_forces()[:] = np.asarray(
44:         plant.CalcGravityGeneralizedForces(context)
45:     )
```

`../evidence/UD-D/t01_damping_split.py.txt` on `dp_damped.urdf` (continuous plant, `time_step=0.0`):

```
PIN drift           [-14.653202  39.122608]
PIN ztcf            [-14.653202  39.122608]
DRAKE drift            [-10.217033  22.631081]
DRAKE ztcf             [-10.217033  22.631081]
DRAKE plant vdot(u=0)  [-14.653202  39.122608]    <-- what the plant actually does with zero actuation
DRAKE drift+control    [-7.507284 13.389264]
DRAKE plant vdot(u=tau) [-11.943454  29.880791]
DRAKE zvcf_v2          [ 2.709749 -9.241817] capability AdapterCapability.DIRECT_OPERATOR
PIN - DRAKE drift      [-4.436169 16.491527]
```

Shipped model: `src/engines/physics_engines/drake/models/generated/golfer.urdf` contains 43 `<dynamics damping="2"/>`
joints (and is byte-identical to the Pinocchio copy). The committed parity fixture
`tests/fixtures/models/double_pendulum.urdf:95,130` has `damping="0.0"`, so
`tests/engines/drake/test_drake_real_api_parity.py` (atol 1e-8) cannot see this.

Scope of the reproduction: joint damping was run; the spring-element omission follows from the same gravity-only
`MultibodyForces` path (and from `compute_zvbl`, lines 779–781, which has to add force elements explicitly) and was
not separately executed.

Refutation attempts: (1) checked that Pinocchio's damped drift equals Drake's own `EvalTimeDerivatives` — it does,
so the plant itself is not at fault; (2) checked whether `counterfactual_capability()` blocks the path — it reports
`DIRECT_OPERATOR` here, and `compute_drift_acceleration` / `compute_ztcf` never consult it.

## Why It Is Wrong

- SPEC.md §4 (lines 69–76): ZTCF is the drift component — set the input to zero and "retain ... velocity-dependent,
  gravity and other autonomous terms of the declared plant".
- ADR-0062 (lines 88–90): "viscous damping, preload ... belong **only** to ZTCF".
- Engine protocol `src/shared/python/engine_core/_dynamics_interface.py:163`: "CRITICAL CONTRACT: a_drift + a_control
  = a_full". Here `drift + control = [-7.51, 13.39]` while the plant gives `[-11.94, 29.88]`.

## Impact

Every Drake drift / ZTCF number for a damped or sprung model is wrong by `M⁻¹(D v − k(q))`. With the shipped
golfer (damping 2 N·m·s/rad on every joint) the omitted torque is 2 N·m per rad/s of joint speed — tens of N·m at
swing speeds. The dashboard recorder (`dashboard/_recorder_recording.py:76-152`) and dataset generator
(`data_io/dataset_generator/sim_recording.py:178-184`) record these values per frame; a Drake-vs-Pinocchio
drift/control comparison of the same swing reports an engine disagreement that is purely this bug. The adapter
advertises `drift_acceleration=FULL`.

## Fix Specification

1. In `drake_forces.py` add `passive_external_forces(plant, context)`: create `MultibodyForces(plant)`, call
   `plant.CalcForceElementsContribution(context, forces)`, return `forces`. Validate `plant`/`context` not `None`
   exactly as `gravity_external_forces` does. (Verified in `../evidence/UD-D/t08_fix_validation.py.txt`: this contribution contains
   gravity, spring elements and joint damping; the resulting drift matches `EvalTimeDerivatives` to 1.4e-14.)
2. In `DrakePhysicsEngine._passive_acceleration` replace `self._gravity_external_forces()` with the new helper.
   Leave `compute_bias_forces`, `compute_gravity_forces` and `compute_inverse_dynamics` unchanged in this change
   (their semantics are UD-D-03).
3. Rewrite the `_passive_acceleration` and `compute_drift_acceleration` docstrings: drift is `a(q, v, τ=0)` of the
   declared plant including force elements and joint damping (SPEC §4, ADR-0062 D1); state that contact and
   constraint forces are **not** included.
4. In `compute_drift_acceleration` and `compute_ztcf`, raise the adapter's existing unsupported-capability error
   (`zc.require_supported`-style) when `plant.num_constraints()`, `plant.num_loop_constraints()` or
   `plant.num_collision_geometries()` is non-zero, instead of returning an acceleration that silently ignores those
   forces. If that is judged too breaking, log once at WARNING and set the capability to `PARTIAL` for such plants.
5. Update ADR-0062's `drake` row: replace "presence in `_passive_acceleration` is unverified" with the verified
   statement and the test name from below.
6. Update the calculation reference in `manuals/upstreamdrift` (QMD) for the Drake drift path and run
   `python3 -m scripts.check_design_manual_governance`.

## Tests to Add

- `tests/fixtures/models/double_pendulum_damped.urdf`: the fixture above (damping 0.8 / 0.5, two transmissions).
- `tests/engines/drake/test_drake_drift_passive_forces.py` (`unit`, `requires_drake`):
  - `test_drift_matches_plant_time_derivatives`: `DrakePhysicsEngine(time_step=0.0)`, state above, fix actuation to
    zero, assert `compute_drift_acceleration()` equals the velocity part of `plant.EvalTimeDerivatives` at
    `atol=1e-10`. Expected value `[-14.653202, 39.122608]`.
  - `test_ztcf_equals_drift_at_current_state` at `atol=1e-12`.
  - `test_drift_plus_zvcf_v2_equals_plant_acceleration` with `tau = [1.5, -0.7]` mapped through
    `MakeActuationMatrix()`.
  - `test_spring_element_enters_drift`: add a `RevoluteSpring` before `Finalize` and repeat the first assertion.
  - `test_drift_matches_pinocchio_on_damped_model` (`requires_pinocchio`), `atol=1e-8`.
- Extend `tests/engines/drake/test_drake_real_api_parity.py` to parametrize over the damped fixture.

## Acceptance Criteria

- [ ] On the damped fixture, Drake `compute_drift_acceleration()` and `compute_ztcf(q, v)` equal the plant's
      zero-actuation acceleration to 1e-10.
- [ ] Drake and Pinocchio drift agree to 1e-8 on the damped fixture.
- [ ] `drift + zvcf_v2(q, v, u)` equals plant `v̇` with actuation `u` to 1e-10.
- [ ] ADR-0062 `drake` row no longer says "unverified"; design-manual governance check passes.
- [ ] Existing undamped parity tests still pass unchanged (no tolerance edits).

## Size and Dependencies

S (≈30 lines of source, one fixture, one test module). Independent. Land before UD-D-04 so the corrected helper has
a correct Drake adapter to pass.

## Reproduction Scripts

- [`t01_damping_split.py.txt`](../evidence/UD-D/t01_damping_split.py.txt)
- [`t08_fix_validation.py.txt`](../evidence/UD-D/t08_fix_validation.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
