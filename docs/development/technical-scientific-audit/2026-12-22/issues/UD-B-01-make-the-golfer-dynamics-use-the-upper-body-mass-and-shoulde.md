# UD-B-01: Make the Golfer Dynamics Use the Upper-Body Mass and Shoulder Offset That Its Kinematics, Energy and GUI Presets Use

| Field                    | Value                                                                                                    |
| ------------------------ | -------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-B-01`                                                                                                |
| Severity                 | High                                                                                                     |
| Category                 | scientific-accuracy                                                                                      |
| Auditor Confidence       | Confirmed-Reproduced                                                                                     |
| Independent Verification | Confirmed by independent verifier                                                                        |
| Domain                   | [UD-B](../domains/UD-B.md) — Dynamics Kernels: Spatial Algebra, Screw Theory, ZTCF/ZVCF, Pendulum Models |
| Suggested Issue Template | Physics                                                                                                  |
| Suggested Labels         | `physics`, `needs-triage`                                                                                |
| Size                     | M                                                                                                        |
| Suggested Assignee       | Low-level agent                                                                                          |
| Wave                     | 1                                                                                                        |
| Depends On               | None                                                                                                     |
| Related                  | `UD-B-02`                                                                                                |
| Shares Files With        | `UD-B-02`, `UD-B-10`                                                                                     |
| Owner Decision Needed    | No                                                                                                       |
| Prior Coverage           | none                                                                                                     |
| Baseline Commit          | `06eb3654b6e3`                                                                                           |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Independent sympy derivation of M, G and V for the golfer linkage. With no upper-body segments the repo agrees to 1e-15. With the GUI preset (0.18 m offset, 7 kg per side) the kinematics include the offset, but the hub inertia stays at 2.329 kg·m² instead of 4.527, and hub gravity torque at 14.84 instead of 22.16 N·m. In a 0.5 s zero-torque run, reported total energy drifts by 33 J with the preset and by 9e-5 J without; the motion is unchanged by the segments. **Correction on reach:** the launcher tile `pendulum_simulator` runs the Tools copy, which has the same omission in the sibling Tools checkout. The Tools change must therefore be the primary fix, not a follow-up; an UpstreamDrift-only fix reaches just `python -m src.shared.python.pendulum_simulator`, tests and scripts. The motion-matching golfer leaves these parameters at 0 and is unaffected.

## Locations

- `src/shared/python/pendulum_simulator/golfer_dynamics.py` (lines 148-153, 336-344)
- `src/shared/python/pendulum_simulator/golfer_kinematics.py`
- `src/shared/python/pendulum_simulator/gui/controls_widget_golfer.py` (lines 80-83)
- `src/shared/python/pendulum_simulator/gui/panel_builders.py` (lines 585-588)
- `src/shared/python/pendulum_simulator/native_backend.py` (lines 191-216)
- `src/shared/python/pendulum_simulator/physics_golfer.py` (lines 10-12)
- `src/shared/python/pendulum_simulator/simulation_golfer.py`

## Problem

The 8-DOF closed-loop golfer model has optional "upper body / scapula" segments (`L_rscap`, `L_lscap`, `m_rscap`, `m_lscap`). The model documentation says they "represent the torso and carry significant mass", and both GUI presets enable them at 0.18 m and 7 kg each. The forward kinematics move both shoulders by `L_*scap` along the hub direction, and the potential energy is evaluated on those moved points. The dynamics do neither: the mass matrix and gravity vector never use `m_rscap`/`m_lscap`, and the shoulder Jacobians have no `L_*scap` term. The simulated motion is therefore that of a model with no upper-body segments, while the picture, the reported potential energy and the reported total energy belong to a different geometry.

## Evidence

Mass list used for both M and G — no scapula entry (`golfer_dynamics.py:336-344`, repeated at `:436-444`):

```python
    mass_contributions = [
        (p.m_hub, "hub"),
        (p.m_r_upper, "re"),
        (p.m_r_fore, "rh"),
        (p.m_l_upper, "le"),
        (p.m_l_fore, "lh"),
        (p.m_club, "club_com"),
        (p.m_clubhead, "club_tip"),
    ]
```

Shoulder Jacobians — no `L_rscap`/`L_lscap` term (`golfer_dynamics.py:148-153`):

```python
    J_rs[0, 0] = -p.L_hub * tc.cos_hub - p.d_rs * tc.sin_hub
    J_rs[1, 0] = -p.L_hub * tc.sin_hub + p.d_rs * tc.cos_hub

    J_ls = np.zeros((2, N_DOF))
    J_ls[0, 0] = -p.L_hub * tc.cos_hub + p.d_ls * tc.sin_hub
    J_ls[1, 0] = -p.L_hub * tc.sin_hub - p.d_ls * tc.cos_hub
```

Forward kinematics (delegated to Tools, `double_pendulum_golf/golfer_kinematics.py`, Tools HEAD lines 145-151) do apply the offset:

```python
    if p.L_rscap > 0:
        rscap = rs_bar  # scapula joint sits at bar endpoint
        # Shoulder extends from scapula along hub angle (downward)
        rs = (
            rscap[0] + p.L_rscap * np.sin(th_hub),
            rscap[1] - p.L_rscap * np.cos(th_hub),
        )
```

GUI preset (`gui/controls_widget_golfer.py:80-83`, same values at `:118-121`; input widgets default to "0.18"/"7.0" at `:327-352`):

```python
            "L_rscap": 0.18,
            "L_lscap": 0.18,
            "m_rscap": 7.0,  # Upper body segment (~2× arm mass)
            "m_lscap": 7.0,  # Upper body segment (~2× arm mass)
```

Reproduction 1 (`../evidence/UD-B/repro_golfer_scapula.py.txt`; `_golfer_env` is the bootstrap that puts the Tools checkout on the path):

```python
import _golfer_env  # noqa
import numpy as np
from src.shared.python.pendulum_simulator.physics_golfer import GolferParams
from src.shared.python.pendulum_simulator import golfer_dynamics as gd, golfer_kinematics as gk, physics_golfer as pg
common = dict(m_hub=0.001, m_r_upper=3.5, m_r_fore=2.0, m_l_upper=3.5, m_l_fore=2.0, m_club=0.5,
              L_hub=0.15, L_r_upper=0.35, L_r_fore=0.30, L_l_upper=0.35, L_l_fore=0.30, L_club=1.1,
              d_rs=0.20, d_ls=0.20, grip_right=0.05, grip_left=0.25, m_clubhead=0.2)
base = GolferParams(**common)                                                       # scapula disabled
gui = GolferParams(**common, L_rscap=0.18, L_lscap=0.18, m_rscap=7.0, m_lscap=7.0)  # GUI preset
q = np.array([0.3, 0.4, -0.5, 0.2, -0.3, 0.6, 0.1, 0.25])
# compares M, G, analytical FK Jacobians vs central differences of forward_kinematics,
# and G vs central differences of potential_energy (full script in the work directory)
```

Output:

```text
rs (no scap): [0.14674 0.2024 ] | rs (GUI scap): [0.19993 0.03044]
max|M(gui)-M(base)| = 0.0   (14 kg of scapula mass + 0.18 m offset)
max|G(gui)-G(base)| = 0.0
  max|J_dyn[rs] - dFK[rs]/dq|  GUI-scap: 1.7196e-01   no-scap: 1.08e-11
  max|J_dyn[rh] - dFK[rh]/dq|  GUI-scap: 1.7196e-01   no-scap: 3.50e-11
  max|J_dyn[club_tip] - dFK[club_tip]/dq|  GUI-scap: 1.7196e-01   no-scap: 5.36e-11
no-scap : G     = [14.83476 15.28734  1.57811  0.       3.32235  3.32235  0.       1.11605]
          dV/dq = [14.83476 15.28734  1.57811  0.       3.32235  3.32235  0.       1.11605]
GUI-scap: G     = [14.83476 15.28734  1.57811  0.       3.32235  3.32235  0.       1.11605]
          dV/dq = [20.93808 15.28734  1.57811  0.       3.32235  3.32235  0.       1.11605]
V(gui)-V(base) = -19.730378123762108 J
```

Reproduction 2 (`../evidence/UD-B/repro_golfer_energy.py.txt`: zero torque, "Backswing Start" preset angles, 0.6 s, `run_simulation` from `simulation_golfer.py`):

```text
scapula disabled (L=0,m=0): n=61  E0=-38.9176 J  max|E-E0|=6.7450e-05 J  (KE max 12.252 J)  max constraint viol=2.36e-06
GUI preset (L=0.18 m, m=7 kg each): n=61  E0=-50.5512 J  max|E-E0|=3.2285e+01 J  (KE max 12.252 J)  max constraint viol=2.36e-06
```

The two runs have the same kinetic-energy history (the trajectories are identical) although one declares 14 kg more mass, and the GUI-preset run reports a 32 J change in a conserved quantity whose kinetic part never exceeds 12 J.

Refutation attempts: (a) with the segments disabled the Jacobians match finite differences to 1e-11 and energy is conserved to 7e-5 J, so the mismatch is caused by the scapula parameters, not by the test; (b) `../evidence/UD-B/check_golfer_constraints.py.txt` shows the closure Jacobian is unaffected when the two lengths are equal (8.9e-11) — both shoulders shift by the same vector — but is wrong by 0.076 when they differ (0.18 m / 0.10 m), because the delegated constraint Jacobian has no scapula term either; (c) a search of the Tools HEAD package shows scapula parameters only in `golfer_kinematics.py` and `physics_golfer.py`, and the Rust parameter bridge (`native_backend.py:191-216`) passes none, so no alternate code path supplies the missing terms.

## Why It Is Wrong

For a system of point masses the Lagrangian terms must all come from one kinematic map `r_k(q)`: `M = sum_k m_k J_k^T J_k`, `G = dV/dq = sum_k m_k g J_k[y]^T`, with `J_k = d r_k / dq`. Here `r_k(q)` (forward kinematics) includes `L_scap * (sin th_hub, -cos th_hub)` for every point distal to a shoulder, so each of those Jacobians needs the extra hub column `L_scap * (cos th_hub, sin th_hub)`; its magnitude at the test pose is `0.18 * cos(0.3) = 0.172`, which is exactly the 1.7196e-01 discrepancy measured. The hub gravity torque is consequently 14.83 N·m in the dynamics against 20.94 N·m from the potential the code reports (a 29 % shortfall relative to the consistent value), before any upper-body mass is considered. The upper-body mass itself (14 kg, more than the 11 kg of both arms combined) contributes to neither M, G nor V.

## Impact

Every golfer simulation started from the GUI presets, or with any non-zero upper-body length or mass, integrates a different mechanical system from the one drawn and parameterised: hub inertia and gravity loading are too small, shoulder and elbow coupling terms use the wrong lever arms, and the mass the user is told to set "to represent torso" does nothing. Energy plots show a spurious drift of tens of joules. Any conclusion about how torso mass or shoulder width affects the swing drawn from this model is unsupported.

## Fix Specification

1. Decide and document where the upper-body point mass sits. Recommended, to match the model's existing convention (upper-arm mass at the elbow, forearm mass at the hand): lump `m_rscap` at `rs` and `m_lscap` at `ls`.
2. In `golfer_dynamics._hub_and_shoulder_jacobians` add the missing terms: `J_rs[0, 0] += p.L_rscap * tc.cos_hub`, `J_rs[1, 0] += p.L_rscap * tc.sin_hub`, and the same with `L_lscap` for `J_ls`. Confirm that `_right_arm_chain_jacobian`, `_left_arm_chain_jacobian` and `_club_jacobians` build on the shoulder Jacobians; if they recompute the hub column independently, add the same terms there.
3. Add `(p.m_rscap, "rs")` and `(p.m_lscap, "ls")` to both `mass_contributions` lists (`analytical_mass_matrix` and `analytical_gravity_vector`) and the matching `(p.m_rscap, rs_pos)`, `(p.m_lscap, ls_pos)` entries to `_mass_point_positions` so that V uses the same masses. Extract the list into one module-level helper so the three copies cannot diverge again.
4. The closure constraint functions and the canonical FK live in Tools. Open the coordinated Tools change so that `analytical_constraint_jacobian` includes the `(L_rscap - L_lscap)` hub term (needed when the two lengths differ) and so that the Rust `golfer.rs` parameter struct either gains the scapula fields or the native path is refused when any scapula parameter is non-zero. Do not edit `vendor/ud-tools/` in this repository.
5. Until step 4 lands, make `native_backend.golfer_native_constraint_dynamics_supported` (and the native mass/gravity/FK entry points) return "unsupported" when any of `L_rscap`, `L_lscap`, `m_rscap`, `m_lscap`, `b_rscap`, `b_lscap` is non-zero.
6. `b_rscap`/`b_lscap` are accepted but there is no scapula degree of freedom for them to act on; either remove them or document that they are unused.
7. Do not "fix" this by zeroing the GUI presets, and do not widen any energy-conservation tolerance.

## Tests to Add

- `tests/unit/pendulum_simulator/test_golfer_scapula_consistency.py::test_fk_jacobians_match_finite_differences_with_scapula` — parameters as in the reproduction with `L_rscap=0.18, L_lscap=0.10`; for every key in `analytical_fk_jacobians`, `max|J - central_difference(forward_kinematics)| < 1e-7` (h = 1e-6).
- `::test_gravity_vector_is_gradient_of_potential_energy_with_scapula` — `max|G - central_difference(potential_energy)| < 1e-5`.
- `::test_upper_body_mass_changes_mass_matrix` — `M[0, 0]` with `m_rscap = m_lscap = 7` exceeds the value with 0 by `7*|r_rs|^2 + 7*|r_ls|^2` (positions from FK) within 1e-9.
- `::test_energy_conserved_with_gui_preset` — zero torque, zero damping, "Backswing Start" angles, 0.6 s: `max|E - E0| < 1e-3 J` (the scapula-free model achieves 6.7e-5 J).
- `::test_kinetic_energy_equals_half_qdot_M_qdot_from_fk` — `0.5*qdot^T M qdot` equals `sum 0.5 m_k |J_k qdot|^2` evaluated with finite-difference Jacobians, relative 1e-6.

## Acceptance Criteria

- [ ] With the GUI preset, analytical FK Jacobians equal finite differences of the forward kinematics to 1e-7 for all mass points.
- [ ] `G` equals the numerical gradient of `potential_energy` with and without scapula parameters.
- [ ] Changing `m_rscap`/`m_lscap` changes `M`, `G` and `V`.
- [ ] Zero-torque, zero-damping golfer runs with the GUI preset conserve total energy to 1e-3 J over 0.6 s.
- [ ] Native (Rust) golfer paths are refused, with a log line, when scapula parameters are non-zero, until the Rust model supports them.
- [ ] A Tools issue is linked for the constraint-Jacobian and Rust parity work.

## Size and Dependencies

M (100–400 lines including tests). The UpstreamDrift part (steps 1–3, 5–6) is independent; step 4 needs a coordinated Tools PR. Do UD-B-02 in the same area afterwards, not in the same PR.

## Reproduction Scripts

- [`check_golfer_constraints.py.txt`](../evidence/UD-B/check_golfer_constraints.py.txt)
- [`repro_golfer_energy.py.txt`](../evidence/UD-B/repro_golfer_energy.py.txt)
- [`repro_golfer_scapula.py.txt`](../evidence/UD-B/repro_golfer_scapula.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
