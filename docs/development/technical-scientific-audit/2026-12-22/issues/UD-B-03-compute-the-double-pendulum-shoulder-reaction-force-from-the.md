# UD-B-03: Compute the Double-Pendulum Shoulder Reaction Force From the Same Mass Model and Sign Convention as the Equations of Motion

| Field                    | Value                                                                                                    |
| ------------------------ | -------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-B-03`                                                                                                |
| Severity                 | Medium                                                                                                   |
| Category                 | implementation-bug                                                                                       |
| Auditor Confidence       | Confirmed-Reproduced                                                                                     |
| Independent Verification | Confirmed by independent verifier                                                                        |
| Domain                   | [UD-B](../domains/UD-B.md) — Dynamics Kernels: Spatial Algebra, Screw Theory, ZTCF/ZVCF, Pendulum Models |
| Suggested Issue Template | Bug                                                                                                      |
| Suggested Labels         | `bug`, `needs-triage`                                                                                    |
| Size                     | S                                                                                                        |
| Suggested Assignee       | Low-level agent                                                                                          |
| Wave                     | 2                                                                                                        |
| Depends On               | None                                                                                                     |
| Related                  | None                                                                                                     |
| Shares Files With        | `UD-B-04`, `UD-B-10`                                                                                     |
| Owner Decision Needed    | No                                                                                                       |
| Prior Coverage           | none                                                                                                     |
| Baseline Commit          | `06eb3654b6e3`                                                                                           |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Own sympy pivot reaction: it equals the package's `net_joint_forces(...)["shoulder"]` to 2e-13, while `base_force` differs by a median of 69 % over 100 random states (range 18–608 %). At rest it returns −53.94 N where the pivot supplies +53.94 N; at 10 rad/s it gives 179.6 N against 466.4 N. **Severity lowered to Medium:** the only consumer is the force series in this package's own analysis tab and chart dialog. The launcher tile runs the Tools copy, where `base_force` already delegates to `net_joint_forces` (Tools #5522), so this is an unported fix in a duplicate package reached through `python -m src.shared.python.pendulum_simulator`. The proposed fix is correct and matches Tools; porting that version is the simplest route.

## Locations

- `src/shared/python/pendulum_simulator/data_extractor.py` (lines 128-137)
- `src/shared/python/pendulum_simulator/joint_moments.py`
- `src/shared/python/pendulum_simulator/physics.py` (lines 557-606)
- `src/shared/python/pendulum_simulator/physics_triple.py`
- `src/shared/python/pendulum_simulator/simulation.py` (lines 124-134)

## Problem

`base_force` is documented as the "reaction force at the shoulder pivot". It places the arm mass at `L1/2` and the shaft mass at `L2/2`, whereas the mass matrix, gravity vector, energies and `net_joint_forces` of the same module place `m1` at the wrist and `m2 + mClub` at the club tip. It also adds the inertial terms with the sign of "force on the pendulum" and the weight with the sign of "force on the base". The result agrees with neither convention and neither mass model. `control_vector` is the difference of two `base_force` calls, and the data extractor publishes `base_force` as the "Base force Fx/Fy/magnitude" series.

## Evidence

`physics.py:570-572` and `:594-600`:

```python
    # Arm COM acceleration (at L1/2)
    ax1 = (params.L1 / 2) * (np.cos(theta1) * qdd1 - np.sin(theta1) * dtheta1**2)
    ay1 = (params.L1 / 2) * (np.sin(theta1) * qdd1 + np.cos(theta1) * dtheta1**2)
    ...
    fx = params.m1 * ax1 + params.m2 * asx + params.mClub * atx
    fy = (
        params.m1 * ay1
        + params.m2 * asy
        + params.mClub * aty
        - (params.m1 + me) * params.g
    )
```

The same module's `net_joint_forces` (`physics.py:683-689`), consistent with the equations of motion:

```python
    g_vec = np.array([0.0, -params.g])
    ...
    f_shoulder = (params.m1 * a_w + me * a_t) - (params.m1 + me) * g_vec
```

Reproduction (`../evidence/UD-B/repro_base_force.py.txt`; `m1=5, m2=0.3, mClub=0.2, L1=0.6, L2=1.0`, the docstring's typical magnitudes):

```python
p = ph.PendulumParams(m1=5.0, m2=0.30, L1=0.60, L2=1.00, mClub=0.20)
def report(label, state, tau=(0.0, 0.0)):
    qdd = ph.equations_of_motion(state, 0.0, p, lambda t: tau)[2:]
    print(label, ph.base_force(state, qdd, p), ph.net_joint_forces(state, qdd, p)["shoulder"])
report("static hang", np.array([0.0, 0.0, 0.0, 0.0]))
report("bottom of swing, omega=10 rad/s", np.array([0.0, 0.0, 10.0, 0.0]))
```

Output:

```text
--- static hang: state=[0. 0. 0. 0.], tau=(0.0, 0.0), qdd=[0. 0.]
   base_force            (fx, fy) = (   0.0000,  -53.9366)
   net_joint_forces shoulder       = (   0.0000,   53.9366)
--- bottom of swing, omega=10 rad/s, qdd forced to 0: state=[ 0.  0. 10.  0.], ... qdd=[0. 0.]
   base_force            (fx, fy) = (   0.0000,  161.0634)
   net_joint_forces shoulder       = (   0.0000,  433.9366)
   exact (point masses as in M): centripetal 380.000 N up + weight 53.937 N up -> on pendulum fy = 433.937
```

Hand check of the second case: the equations of motion carry `m1 = 5 kg` at radius 0.6 m and `m2 + mClub = 0.5 kg` at radius 1.6 m, so the pivot must supply `5*0.6*100 + 0.5*1.6*100 = 380 N` of centripetal force plus the weight `5.5*9.80665 = 53.94 N`: 433.94 N upward. `base_force` returns `5*0.3*100 + 0.3*1.1*100 + 0.2*1.6*100 - 53.94 = 161.06 N`.

Refutation attempt: if `base_force` were meant as the force of the pendulum on the base, the static value (-53.94) would be right but the swinging value would have to be -433.94, not +161.06; if it were meant as the force on the pendulum, the static value has the wrong sign. No reading makes both cases correct.

## Why It Is Wrong

Newton's second law for the whole pendulum gives the pivot force on the pendulum as `F = sum_k m_k a_k - sum_k m_k g_vec` with `g_vec = (0, -g)`, i.e. `F_y = sum m_k a_ky + (sum m_k) g`. The masses and their positions must be those of the Lagrangian that produced the accelerations: `M11 = (m1 + me) L1^2 + ...` (`physics.py` mass matrix; also shown in `gui/_equations_popup_dynamics_html.py:44-52`) corresponds to `m1` at distance `L1` and `me` at the tip. Using half-length centres of mass for the reaction while integrating tip masses breaks momentum balance.

## Impact

The plotted and exported "Base force" for the default double-pendulum model is wrong by a large factor during the swing (161 N against 434 N in the example) and has the wrong sign at rest. `control_vector`, defined as actual minus zero-torque base force, loses the gravity error by cancellation but keeps the mass-distribution error: the arm term is halved and the shaft term is evaluated at mid-shaft. `joint_moments.py` uses segment midpoints as centres of mass for all three models as well ("# COM positions (midpoints for uniform segments)"), so its moment-of-force arms are inconsistent with the dynamics in the same way; that part was read, not executed.

## Fix Specification

1. Reimplement `base_force` as a thin wrapper: `fx, fy = net_joint_forces(state, qddot, params)["shoulder"]`; keep the return dictionary shape (`fx`, `fy`, `magnitude`).
2. State the convention in the docstring: "force exerted by the fixed pivot on the pendulum, world frame, y up; the force on the base is the negative."
3. Leave `control_vector` as the difference of two `base_force` calls; add to its docstring that gravity cancels and that it equals `m1 * (a_w - a_w_ztcf) + me * (a_t - a_t_ztcf)`.
4. In `joint_moments.py`, take the centre-of-mass position of each segment from one shared helper that reflects the dynamics' mass model (tip masses for the point-mass models) instead of midpoints; if a uniform-rod model is wanted, it has to be introduced in the mass matrix, gravity vector and energies at the same time, not only in derived outputs.
5. Check the triple (`physics_triple.py`) and golfer modules for a `base_force`-like function with the same pattern and apply the same wrapper approach.
6. Golden files or snapshot tests that pinned the old `base_force` numbers must be regenerated from the corrected function, not edited by hand; say so in the PR.

## Tests to Add

- `tests/unit/pendulum_simulator/test_base_force.py::test_static_hang_supports_weight` — parameters above, state zeros: `fy == pytest.approx(5.5 * 9.80665, abs=1e-9)`, `fx == 0`.
- `::test_bottom_of_swing_centripetal_load` — state `[0, 0, 10, 0]`, `qddot = 0`: `fy == pytest.approx(380.0 + 5.5 * 9.80665, abs=1e-9)`.
- `::test_base_force_equals_rate_of_change_of_linear_momentum` — random state and torque; integrate one RK4 step of 1e-5 s, compute total linear momentum `sum m_k v_k` (m1 at wrist, me at tip) before and after; `(p1 - p0)/dt + (m1 + me) * (0, g)` equals `base_force` within 1e-4 relative.
- `::test_control_vector_zero_when_torque_zero` — with zero applied torque and no joint limits, `control_vector` magnitude < 1e-12.

## Acceptance Criteria

- [ ] `base_force` equals `net_joint_forces(...)["shoulder"]` for random states.
- [ ] Static and bottom-of-swing analytic cases pass at 1e-9.
- [ ] The momentum-balance test passes.
- [ ] Docstring states the sign convention.
- [ ] `joint_moments.py` centre-of-mass positions come from the same mass model as the dynamics.

## Size and Dependencies

S (<100 lines) for steps 1–3 and tests; step 4 is a separate S–M change. No dependencies.

## Reproduction Scripts

- [`repro_base_force.py.txt`](../evidence/UD-B/repro_base_force.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
