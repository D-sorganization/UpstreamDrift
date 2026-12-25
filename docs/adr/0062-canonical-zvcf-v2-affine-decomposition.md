# ADR-0062: Canonical ZVCF Version 2 and the Affine Counterfactual Contract

- Status: Accepted
- Date: 2026-12-02
- Decision Makers: Repository owner (ruling of 2026-12-02); unanimous 3/3 Expert
  Panel `th_60dc939864a9` (Opus-Physics, Fable-Architecture, Astra-Systems)
- Related Issues/PRs: #16152 (epic, phase P0); SPEC.md §4; #14943, #15007,
  #12570, #11553; ADR-0054

## Context

SPEC.md §4 already names **ZTCF the drift component** and **ZVCF the control
component** at a fixed state. The code has not caught up, and the unconstrained
reading of §4 is wrong for closed chains:

1. **The ZVCF symbol has carried three meanings.** The legacy
   `compute_zvcf(q)` returned `a(q, 0, 0)`: velocity and control zeroed. #14943
   turned it into a deprecated shim for a narrower gravity-only diagnostic,
   `M^{-1}(-g)`, and added `compute_control_acceleration_at_state(q, tau)`
   returning `M^{-1} tau`. Persisted arrays carry no tag saying which one they
   hold.
2. **`M^{-1} tau` is not the control component once a constraint is active.**
   With a closure, weld or frozen contact set, the reaction redistributes the
   applied load. The control component is then `M^{-1} P_c B tau`. Returning
   `M^{-1} tau` breaks `a_ZTCF + a_ZVCF = a_full`. The MuJoCo golfer welds the
   right hand to the shaft (`right_hand_grip_weld`), so the identity fails today.
3. **Passive terms have been booked inconsistently.** Some adapters put only
   gravity in their zero-velocity quantity and drop joint springs, shaft recoil
   `k q` and preload. Others solve with a soft-constraint solver whose output
   is not affine in the applied input.

The epic needs one normative, versioned definition before any primitive (P1)
or adapter (P2) changes, so that each later PR is checked against a fixed
contract and not against whatever the previous PR did.

## Decision

### D1. Equations of Motion and Projector Convention

For the declared plant at state `(q, v)` with actuator input `tau`:

```text
M(q) a + C(q, v) v + g(q) + k(q) + D(q) v - p = B(q) tau + J(q)^T lambda
J(q) a = -\dot J v - beta(q, v)            (beta: Baumgarte, input-independent)
```

`k(q)` is the elastic and shaft-recoil force (`k q` for a linear shaft), `D v`
is viscous damping, `p` is preload, and `B` is the actuation map. The locked
operators are:

```text
W = J M^{-1} J^T
P_c = I - J^T W^+ J M^{-1}
H = M^{-1} - M^{-1} J^T W^+ J M^{-1}        (equivalently H = M^{-1} P_c)
```

`W^+` is the Moore-Penrose pseudo-inverse, so a rank-deficient `J` is admitted.
The acceleration is unique, while `lambda` is unique only up to the null space
of `J^T`. With no active constraint, `J` is empty and `H = M^{-1}`. `H` depends
only on `q` and the active constraint set, never on `v` or `tau`. Eliminating
`lambda` gives the closed form every identifier below is read from:

```text
a(q, v, tau) = H (f_0(q, v) + B tau) - M^{-1} J^T W^+ (\dot J v + beta)
f_0(q, v)    = -C v - g - k(q) - D v + p
```

### D2. Versioned Counterfactual Identifiers

Every persisted or published counterfactual array carries exactly one of these
identifiers:

| Identifier | Definition                     | Closed form                                      |
| ---------- | ------------------------------ | ------------------------------------------------ |
| `ztcf/1`   | `a(q, v, 0)`                   | `H f_0(q, v) - M^{-1} J^T W^+ (\dot J v + beta)` |
| `zvcf/2`   | `a(q, v, tau) - a(q, v, 0)`    | `H B tau = M^{-1} P_c B tau`                     |
| `zvbl/1`   | `a(q, 0, 0)` (static baseline) | `H f_0(q, 0) - M^{-1} J^T W^+ beta(q, 0)`        |
| `zvcp/1`   | `a(q, 0, tau)`                 | `ZVBL + ZVCF`                                    |
| `zvcf/1`   | legacy alias of `zvbl/1`       | read-only; never written by new code             |

**Canonical ZVCF is `zvcf/2`.** The exact affine identity holds to machine
precision at a fixed state:

```text
a_ZTCF + a_ZVCF = a_full
```

Gravity, Coriolis and centrifugal terms, shaft recoil `k q`, passive elastic and
passive muscle loads, viscous damping, preload, Baumgarte stabilization and
constraint curvature belong **only** to ZTCF. ZVCF contains none of them, so
nothing is counted twice. Because `H` is independent of `v`, the `zvcf/2`
value at `(q, v)` equals its value at `(q, 0)` on the same constraint branch,
and `zvcp/1 = zvbl/1 + zvcf/2` holds exactly.

**Legacy reads.** An untagged legacy array is read as `zvcf/1`, an alias of
`zvbl/1`. Readers must never interpret an untagged array as `zvcf/2`. The
gravity-only diagnostic from #14943 equals `zvbl/1` only when the plant has no
elastic, preload or constraint terms. It is published under its own diagnostic
name, never as a ZVCF.

The decomposition is pointwise. It is **not additive over integrated
trajectories** (SPEC.md §4).

### D3. Strictly Affine Drift Sub-Components

`ztcf/1` is reported as a sum of sub-components. Each is mapped through the
same `H`, and the sum reproduces `ztcf/1` exactly:

| Sub-component            | Contribution               |
| ------------------------ | -------------------------- |
| Gravity                  | `H (-g)`                   |
| Coriolis and centrifugal | `H (-C v)`                 |
| Elastic and shaft recoil | `H (-k(q))`                |
| Damping                  | `H (-D v)`                 |
| Preload                  | `H p`                      |
| Baumgarte stabilization  | `-M^{-1} J^T W^+ beta`     |
| Constraint curvature     | `-M^{-1} J^T W^+ \dot J v` |

Baumgarte is input-independent and is always booked separately from constraint
curvature. Neither may be folded into gravity or Coriolis. A plant that lacks a
term reports a zero array for it, not a missing key.

### D4. Strictly Affine Control Sub-Components

`zvcf/2` is split the same way. Let `b_i = B e_i` be the column for actuator
`i` (with `B = I` this is `H e_i tau_i`):

- **Per actuator:** `a_i = H b_i tau_i`, and `sum_i a_i = a_ZVCF`.
- **Proximal and distal:** a declared partition of actuator indices into
  proximal and distal sets. Each part is the sum of its `a_i`.
- **Task and null space:** for a task Jacobian `J_t` and a declared metric
  `G`, `N_G = G^{-1} J_t^T (J_t G^{-1} J_t^T)^+ J_t`. The task part is
  `N_G a_ZVCF`; the null-space part is `(I - N_G) a_ZVCF`. The split depends on
  `G`, so every output records its metric label (`M` for the dynamically
  consistent split, `I` for the kinematic split). An unlabeled task split is
  invalid.
- **Redundant constraint reactions:** with redundant closure actuation,
  per-actuator `tau_i`, and with them each `a_i` and any per-actuator `lambda`
  split, depend on the chosen allocation. Those values are reported separately
  as allocation-dependent (`FAMILY_DEPENDENT` in
  `constrained_ztcf_zvcf.py`). Only the totals `a_ZTCF` and `a_ZVCF` are
  allocation-invariant.

### D5. Engine Adapter Capability Contract

Each engine adapter declares exactly one capability per model configuration.
Callers read the capability before asking for a counterfactual:

- capability `direct_operator`: the adapter exposes `M`, `B`, `J`, `\dot J v`
  and `beta` (or `H` itself) and evaluates `H B tau` in closed form. Only
  direct-operator adapters may publish the D3 and D4 sub-components beyond the
  ZTCF and ZVCF totals.
- capability `same_branch`: the adapter can only evaluate `a(q, v, tau)` as a
  black box. It computes `zvcf/2` as `a(q, v, tau) - a(q, v, 0)` with the
  active contact and constraint set, actuator saturation and solver branch
  frozen. It must verify that both evaluations ran on the same branch and fail
  closed otherwise. Per-actuator splits additionally require a superposition
  probe, `Delta(tau_1 + tau_2) = Delta(tau_1) + Delta(tau_2)` within declared
  tolerance, at the evaluated state.
- capability `unsupported`: the adapter raises a typed error. It never returns
  a `zvcf/1` value, an `M^{-1} tau` value or zeros as a fallback.

## Engine Capability Matrix

This audit was taken against `origin/main` at `874c01c2e0f`. It records what
each adapter can honestly certify **today** in its default configuration, not
its eventual P2 target.

| Engine      | Adapter                                                                      | Current control path                                                      | Current static path                                                           | Capability        | Notes for P2                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| ----------- | ---------------------------------------------------------------------------- | ------------------------------------------------------------------------- | ----------------------------------------------------------------------------- | ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `pendulum`  | `pendulum/python/pendulum_physics_engine.py`, `golf_swing_physics_engine.py` | `M^{-1} tau` at `q` (analytic 2x2)                                        | Gravity-only `M^{-1}(-g)`; `compute_zvcf` is the deprecated shim              | `direct_operator` | Unconstrained, so `H = M^{-1}` and `zvcf/2` is already correct. The static path equals `zvbl/1` because the model has no elastic or preload terms. Damping, if declared, must enter ZTCF only.                                                                                                                                                                                                                                                                                                                                                                                                                |
| `pinocchio` | `pinocchio/python/pinocchio_physics_engine.py`                               | `M^{-1} tau` via ABA at `q`, `v = 0`                                      | `pin.aba(q, 0, 0)`                                                            | `direct_operator` | Tree models: `H = M^{-1}` from CRBA. Closed loops must route through `ConstrainedEquationsOfMotionProvider` and the KKT projector in `constrained_ztcf_zvcf.py`. ABA ignores joint springs unless passed in `tau`.                                                                                                                                                                                                                                                                                                                                                                                            |
| `mujoco`    | `mujoco/python/mujoco_humanoid_golf/physics_engine.py`                       | `solve(M, tau)`: **omits `P_c`** although `golfer.xml` has an active weld | `mj_forward` with `qvel = ctrl = 0`, which includes the soft-constraint solve | `same_branch`     | Equality constraints and contacts are soft (`solref`/`solimp`) and solved by a convex solver, so no exact `H` is available. Freeze and compare `efc` rows across both evaluations; also require affine actuators (no `ctrlrange` clamp, `dyntype` none). Until then the current `M^{-1} tau` must not be labeled `zvcf/2`.                                                                                                                                                                                                                                                                                    |
| `drake`     | `drake/python/drake_physics_engine.py`                                       | Inherited default: `M^{-1} tau` (`CalcMassMatrixViaInverseDynamics`)      | `compute_zvcf` is the deprecated shim delegating to `compute_zvbl`            | `direct_operator` | Certified only for contact-free plants without coupler or loop constraints (`B` from `MakeActuationMatrix`). `_passive_acceleration` applies every passive force element (gravity, joint damping, springs) via `CalcForceElementsContribution` and matches `MultibodyPlant.EvalTimeDerivatives` at zero actuation to 1e-10 (`tests/engines/drake/test_drake_drift_passive_forces.py`); the static `compute_zvcf` path delegates to `compute_zvbl`, which also applies `CalcForceElementsContribution` at `v = 0`. Contact (SAP or TAMSI) configurations are `unsupported` until a same-branch adapter exists. |
| `opensim`   | `opensim/python/opensim_physics_engine.py`                                   | Inherited default: `M^{-1} tau`, ignoring the SimTK constraints           | `realizeAcceleration` with controls zeroed at `v = 0`                         | `unsupported`     | Zeroing controls does not zero muscle force: tension follows activation and fiber states, so neither `ztcf/1` nor `zvbl/1` is the zero-input quantity. Models driven only by `CoordinateActuator`s may be promoted to `same_branch` once constraint-branch checks exist.                                                                                                                                                                                                                                                                                                                                      |
| `myosuite`  | `myosuite/python/_drift_control.py`                                          | `solve(M, tau)` in `compute_control_acceleration`                         | `sim.forward()` with `qvel = ctrl = 0`                                        | `unsupported`     | MuJoCo muscle actuators carry activation state and force-length-velocity gain, so `ctrl = 0` does not zero the applied force. A declared muscle-force channel adapter is required before any certification.                                                                                                                                                                                                                                                                                                                                                                                                   |

The pendulum-family `putting_green` engine (`putting_green/python/shared_engine.py`)
is unactuated. It joins P2 with the pendulum as `same_branch`, with the
rolling-friction regime frozen. The Simscape adapter (`src/engines/simscape/adapter.py`)
still defers ZTCF and ZVCF to #4006 and is `unsupported`.

## Alternatives Considered

1. **Keep the unconstrained `M^{-1} tau` from #14943 as canonical.** It is
   correct for trees. It silently breaks the affine identity under welds,
   closures and contacts, which are exactly the golfer configurations. Rejected.
2. **Redefine `zvcf/1` in place.** Persisted arrays have no tag, so a reader
   could not tell the old static baseline from the new control component.
   Rejected in favor of new versioned identifiers with a read-only legacy
   alias.
3. **Put Baumgarte and constraint curvature in ZVCF or split them across the
   two components.** Both terms are input-independent, so either choice
   double-counts or misattributes them. Rejected; they live in ZTCF as
   separate sub-components.
4. **Fall back to `M^{-1} tau` when an engine cannot form `H`.** This would
   publish a wrong number under a canonical name. Rejected for fail-closed
   `unsupported`.

## Consequences

- Positive: one definition that every engine either meets exactly or refuses.
  The ZTCF and ZVCF totals stay allocation-invariant and sum to `a_full`, and
  every sub-component sums back to its parent.
- Negative: MuJoCo, OpenSim and MyoSuite lose their current control output
  until P2 adapts them. Persisted analyses need a version tag, and old files
  read as `zvcf/1`.
- Follow-ups:
  - P1: shared primitives in `ztcf_zvcf.py` and `constrained_ztcf_zvcf.py`,
    the versioned-identifier type, and three analytic red-test oracles: a rigid
    pendulum, a flexible shaft with preload `p`, and a constrained four-bar
    with unequal inertias and `\dot J v != 0`.
  - P2: adapters two at a time in the order pendulum and putting green,
    Pinocchio, MuJoCo and Drake per solver configuration, then OpenSim and
    MyoSuite. Old v1 call sites are renamed to ZVBL in the same PR, with no
    silent aliases.
  - P3 and P4: AffineDrift notation alignment and cross-repository golden
    fixtures.

## Validation

- `tests/unit/docs/test_adr_0062_zvcf_v2_contract.py` pins this ADR's versioned
  identifiers, projector convention, the exact set of three capability values,
  and a valid capability row for every engine named in #16152.
- P1 oracles must show `a_ZTCF + a_ZVCF = a_full`, `ZVCP = ZVBL + ZVCF`, and
  that each sub-component sum equals its parent, within machine-precision
  tolerances stated in the oracle tests. Tolerances are never widened to pass.
- P2 adapters must reproduce the P1 oracles on matching models, or declare
  `unsupported` and fail closed. A capability upgrade in the matrix requires
  the oracle test in the same PR.
