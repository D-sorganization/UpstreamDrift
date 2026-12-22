# UD-E-04: Compute Muscle Joint Torques From Tendon Force, Not Active Fibre Force

| Field                    | Value                                                               |
| ------------------------ | ------------------------------------------------------------------- |
| Audit ID                 | `UD-E-04`                                                           |
| Severity                 | Medium                                                              |
| Category                 | scientific-accuracy                                                 |
| Auditor Confidence       | Confirmed-Reproduced                                                |
| Independent Verification | Not independently re-verified                                       |
| Domain                   | [UD-E](../domains/UD-E.md) — OpenSim Engine Layer and Muscle Models |
| Suggested Issue Template | Physics                                                             |
| Suggested Labels         | `physics`, `needs-triage`                                           |
| Size                     | S                                                                   |
| Suggested Assignee       | Low-level agent                                                     |
| Wave                     | 2                                                                   |
| Depends On               | None                                                                |
| Related                  | `UD-E-02`                                                           |
| Shares Files With        | `UD-E-11`, `UD-E-16`                                                |
| Owner Decision Needed    | No                                                                  |
| Prior Coverage           | none                                                                |
| Baseline Commit          | `06eb3654b6e3`                                                      |

## Locations

- `src/engines/physics_engines/opensim/python/muscle_analysis.py` (lines 146)

## Problem

`OpenSimMuscleAnalyzer.get_muscle_forces` returns the **active fibre force** (along the fibre), and
`compute_muscle_joint_torques`, `compute_muscle_induced_accelerations` and the engine's IAA multiply that by
the moment arm. The force a muscle applies to the skeleton is the tendon force: fibre force (active plus
passive) projected by the pennation angle. The result is too large by `1 / cos(alpha)` and ignores passive
force. A moment arm that fails to compute is replaced by `0.0` with a debug-level log.

## Evidence

`muscle_analysis.py:146`: `force = muscle.getActiveFiberForce(self.state)`

`muscle_analysis.py:205-213`:

```
                    try:
                        # Moment arm = dL/dq (change in muscle length per unit coordinate change)
                        moment_arm = muscle.computeMomentArm(self.state, coord)
                        moment_arms[muscle_name][coord_name] = float(moment_arm)
                    except (RuntimeError, ValueError, OSError) as e:
                        logger.debug(
                            f"Could not compute moment arm for {muscle_name} about {coord_name}: {e}"
                        )
                        moment_arms[muscle_name][coord_name] = 0.0
```

`muscle_analysis.py:284`: `torques[speed_idx] = force * moment_arm`

Reproduction (`../evidence/UD-E/repro_iaa.py.txt`, same model and state as UD-E-02), output:

```
pennation cos(alpha)       = 0.7168273902198938
active fiber force         = 25.407934384285046
active fiber along tendon  = 18.213103295565354
passive fiber force        = -1.0282508702753002
tendon force (actuation)   = 17.476024907734576
moment arm                 = 0.05737787837375322
true muscle gen. force r*F = 1.0027372316126764
repo compute_muscle_joint_torques = 1.4578533688298099  ratio to true (incl. passive): 1.4538737795595582
ratio to active-along-tendon torque: 1.3950359788752495
```

`../evidence/UD-E/repro_minact.py.txt`: `computeMomentArm = 0.05737788 ;  dL/dq = -0.05737788  (so r = -dL/dq)`.

## Why It Is Wrong

For a pennated Hill muscle the tendon force is `F_T = (F_active + F_passive) cos(alpha)` (Zajac 1989, Fig. 4
and eq. 9; Millard et al. 2013, eq. 1) and the generalised force is `tau_j = r_j F_T` with
`r_j = -dL_MT/dq_j` (An et al. 1984; this is what `computeMomentArm` returns). `1 / 0.7168 = 1.395`, the
printed ratio. The independent check in `verify_fix_ideas.py` shows the exact generalised force of this
muscle is 1.002737 N m = `r * getActuation`. The comment "Moment arm = dL/dq" has the wrong sign; the code
is right only because it uses OpenSim's value. Substituting 0.0 for a failed moment arm deletes that
muscle's contribution without any visible trace at the default log level.

## Impact

Per-muscle joint torques, `total_muscle_torque`, and muscle-induced accelerations are overestimated by
`1 / cos(alpha)` (1–3 % for most limb muscles, 10–40 % for strongly pennated ones such as soleus or
gastrocnemius at short lengths) and omit passive force, which dominates near the end of range of motion.

## Fix Specification

1. In `get_muscle_forces` replace `getActiveFiberForce` with `getActiveFiberForceAlongTendon`; in
   `get_passive_muscle_forces` replace `getPassiveFiberForce` with `getPassiveFiberForceAlongTendon`.
   State in both docstrings: "force along the tendon [N]; multiply by the moment arm to get generalised force".
2. Add `get_tendon_forces()` returning `muscle.getTendonForce(state)` per muscle, and make
   `compute_muscle_joint_torques` use it (so each muscle's torque is its total generalised force).
   If callers need the active-only torque, add an explicit `component: Literal["total", "active", "passive"] = "total"` argument.
3. Fix the comment at line 206 to "Moment arm r = -dL/dq (OpenSim convention); generalised force = r \* tendon force".
4. In the `except` at lines 209-213 raise a `StateError` (from `core.contracts.exceptions`) naming the muscle
   and coordinate instead of storing `0.0`. If a caller really wants to skip, give `get_moment_arms` a
   `strict: bool = True` argument and, when false, store `float("nan")` and log at warning level.
5. Do not change `accumulate_muscle_generalized_forces`; only its inputs change.

## Tests to Add

- `tests/unit/engines/opensim/test_muscle_joint_torque.py` (`requires_opensim`), pennated Millard pendulum:
  - `test_joint_torque_equals_moment_arm_times_tendon_force`: `compute_muscle_joint_torques()["mus"][0] == r * getTendonForce` to 1e-10.
  - `test_joint_torque_matches_inverse_dynamics_difference`: equals `ID_without_muscle - ID_with_muscle` at zero acceleration (1.002737 N m at the reproduction state) to 1e-8 — independent of any muscle accessor.
  - `test_failed_moment_arm_raises`: monkeypatch `computeMomentArm` to raise `RuntimeError`; expect `StateError`.

## Acceptance Criteria

- [ ] `repro_iaa.py` prints ratio 1.000 for `repo compute_muscle_joint_torques` vs `r*F`.
- [ ] No code path stores `0.0` for a moment arm that raised.
- [ ] Comment at line 206 states `r = -dL/dq`.

## Size and Dependencies

S. Prerequisite for the closure test of UD-E-02.

## Reproduction Scripts

- [`repro_iaa.py.txt`](../evidence/UD-E/repro_iaa.py.txt)
- [`repro_minact.py.txt`](../evidence/UD-E/repro_minact.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
