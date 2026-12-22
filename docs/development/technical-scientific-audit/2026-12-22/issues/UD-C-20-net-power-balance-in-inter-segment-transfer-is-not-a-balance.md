# UD-C-20: `net_power_balance` in Inter-Segment Transfer Is Not a Balance; First Sample Uses a Hard-Coded `dt`

| Field                    | Value                                                                  |
| ------------------------ | ---------------------------------------------------------------------- |
| Audit ID                 | `UD-C-20`                                                              |
| Severity                 | Medium                                                                 |
| Category                 | scientific-accuracy                                                    |
| Auditor Confidence       | Confirmed-By-Reading                                                   |
| Independent Verification | Not independently re-verified                                          |
| Domain                   | [UD-C](../domains/UD-C.md) — MuJoCo, MyoSuite and JAXSim Engine Layers |
| Suggested Issue Template | Physics                                                                |
| Suggested Labels         | `physics`, `needs-triage`                                              |
| Size                     | M                                                                      |
| Suggested Assignee       | Low-level agent                                                        |
| Wave                     | 2                                                                      |
| Depends On               | `UD-C-14`                                                              |
| Related                  | None                                                                   |
| Shares Files With        | None                                                                   |
| Owner Decision Needed    | No                                                                     |
| Prior Coverage           | none                                                                   |
| Baseline Commit          | `06eb3654b6e3`                                                         |

## Locations

- `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/power_flow.py` (lines 376, 431, 83)

## Problem

`compute_inter_segment_transfer` documents `net_power_balance` as a quantity that "Should equal zero for
validation", but computes it as `power_from_parent − power_to_children − power_generation + power_diss`,
where `power_from_parent` and `power_generation` are both derived from the same joint `τ·q̇` of the
body's own joint (`_compute_body_joint_power`). The rate of change of the segment's mechanical energy
and gravity power do not appear, so the expression is not an energy balance and has no reason to vanish.
Separately, `analyze_trajectory` uses `dt = 0.01` for the first sample regardless of the time vector.

## Evidence

`power_flow.py:83`: `net_power_balance: Should equal zero for validation (Watts)`
`power_flow.py:431`: `net_balance = (` … `power_from_parent - power_to_children - power_generation + power_diss`
`power_flow.py:376`: `dt = times[i] - times[i - 1] if i > 0 else 0.01`

## Why It Is Wrong

Segment power balance (Robertson & Winter 1980; Winter, _Biomechanics and Motor Control of Human
Movement_): `dE_seg/dt = Σ joint-force powers + Σ joint-moment powers` at the proximal and distal ends
(with gravity either in `E` or as an external power). A validation residual must contain `dE/dt`. The
repository's own `interface_power.py` implements that form. Refutation attempt: looked for `dE/dt` or a
kinetic/potential term inside `compute_inter_segment_transfer` — none.

## Impact

Users are told a non-zero value indicates an invalid result, when the value is structurally non-zero;
or, worse, a coincidentally small value is read as validation. The first-frame work/energy increments
are mis-scaled when the sampling interval is not 10 ms (the golf models run at 1–2 ms).

## Fix Specification

1. Replace the body with a call into the interface-power provider (after UD-C-14 is fixed) and define
   `net_power_balance = dE_seg/dt − (P_proximal + P_distal + P_actuator_on_segment)`.
2. If the simpler joint-coordinate bookkeeping is kept for display, rename the field
   (`joint_power_bookkeeping_w`) and delete the "should equal zero" claim.
3. `analyze_trajectory`: for `i == 0` use `times[1] - times[0]` (require `len(times) >= 2`), or take `dt`
   as a required argument.

## Tests to Add

- `test_power_flow.py::test_net_power_balance_zero_for_conservative_double_pendulum` (undamped, torque-free).
- `::test_net_power_balance_zero_with_actuation`.
- `::test_first_sample_dt_from_time_vector` with a 1 ms time base.

## Acceptance Criteria

- [ ] `|net_power_balance| < 1e-6·max|P|` on both fixtures; no hard-coded `0.01` remains.

## Size and Dependencies

M. After UD-C-14.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
