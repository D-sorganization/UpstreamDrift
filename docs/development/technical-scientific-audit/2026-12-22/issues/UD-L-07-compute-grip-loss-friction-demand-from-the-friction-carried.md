# UD-L-07: Compute Grip-Loss Friction Demand From the Friction-Carried Loads, Not the Transverse Force

| Field                    | Value                                                                                                     |
| ------------------------ | --------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-L-07`                                                                                                 |
| Severity                 | High                                                                                                      |
| Category                 | scientific-accuracy                                                                                       |
| Auditor Confidence       | Confirmed-Reproduced                                                                                      |
| Independent Verification | Confirmed by independent verifier                                                                         |
| Domain                   | [UD-L](../domains/UD-L.md) — Model Generation, Humanoid Builder, Grip/Hand Contact, Club Data and Fitting |
| Suggested Issue Template | Physics                                                                                                   |
| Suggested Labels         | `physics`, `needs-triage`                                                                                 |
| Size                     | M                                                                                                         |
| Suggested Assignee       | Low-level agent                                                                                           |
| Wave                     | 1                                                                                                         |
| Depends On               | None                                                                                                      |
| Related                  | `UD-L-09`, `UD-L-10`                                                                                      |
| Shares Files With        | `UD-L-21`                                                                                                 |
| Owner Decision Needed    | No                                                                                                        |
| Prior Coverage           | none                                                                                                      |
| Baseline Commit          | `06eb3654b6e3`                                                                                            |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Re-ran the evaluator on the committed series. Those runs contain no tangential-force traces, so the faulty estimator is what produced the published predictions. For the driver it ignores peak axial pulls of about 2.0 kN per hand and peak torque-over-radius of 5.8 and 7.9 kN; its mean demand is only 19–24 % of √(F_ax² + (τ/r)²). At μ = 0.9 the minimum margin is 0.836 as published, against −0.057 with slip at 1.544 s when friction carries the load (r = 12.7 mm). At r = 13.5 mm it is +0.006 and no slip, so the chosen radius matters. At μ = 0.6 the repository still reports no slip; the corrected demand slips at 1.114 s. **Reach:** an offline report, not the launcher or API. **Fix corrections:** the function is `loads_from_contact_run`, and step 1 helps only new runs because committed ones lack pair traces.

## Locations

- `src/shared/python/grip_contact/grip_loss_loads.py` (lines 124-136, 89-92)
- `src/shared/python/grip_contact/topology_contact.py` (lines 1181-1195)

## Problem

The grip-loss predictor needs, per pad, the tangential (friction) force demand. When a `ContactRun` has no
per-side `tangential_force_n`, `_estimate_tangential_from_hand_wrench` estimates it as the hand force component
**perpendicular** to the grip axis, shared among pads by normal force, and discards the component **along** the
axis and the torque about it. For a pad on a cylinder that is backwards: a transverse force is carried by a
redistribution of normal pressure, while the axial pull (the centripetal load that actually pulls a club out of the
hands) and the axial torque are the loads friction must carry.

The MuJoCo run builds its `ContactRun` without `tangential_force_n` (it records `pair_tangential_force_n` under a
different key), so this estimator is the production path for the offline report.

## Evidence

`grip_loss_loads.py:124-136`:

```python
    force = np.asarray(series.force_on_club_n[side], dtype=float)
    axis = np.asarray(series.club_rotation[:, :, 0], dtype=float)
    axial = np.einsum("ni,ni->n", force, axis)[:, None] * axis
    transverse = force - axial
    transverse_mag = np.linalg.norm(transverse, axis=1)
    fn = np.asarray(normal_force_n, dtype=float)
    fn_sum = np.maximum(np.sum(fn, axis=1), 1e-12)
    if friction is None:
        # Caller supplies friction via evaluator margin; here bound demand only.
        cap = transverse_mag
    else:
        cap = np.minimum(transverse_mag, friction * np.sum(fn, axis=1))
    return cap[:, None] * (fn / fn_sum[:, None])
```

`grip_contact_sim.py:881`: `return ContactRun(series, rec["normal"], roll, axial, **extra)` where `extra` is
`PairTraceRecorder.result()`, whose keys are `pair_normal_force_n`, `pair_tangential_force_n`,
`pair_contact_point_drift_m`, `channel_reasons`, `hand_states`, `club_states` (`topology_contact.py:1181-1195`) —
no `tangential_force_n`.

Reproduction (`../evidence/UD-L/grip_loss3.py.txt`):

```python
import numpy as np
from src.shared.python.grip_contact.grip_loss_loads import _estimate_tangential_from_hand_wrench
from src.shared.python.grip_contact.parity import GripKineticsSeries
n = 5; series = object.__new__(GripKineticsSeries)        # only the two fields the estimator reads are set
setf = lambda k, v: object.__setattr__(series, k, v)
setf("club_rotation", np.tile(np.eye(3), (n, 1, 1)))      # grip axis = world x
setf("force_on_club_n", {"L": np.tile([500.0, 0.0, 0.0], (n, 1)), "R": np.zeros((n, 3))})
print(_estimate_tangential_from_hand_wrench(series, "L", np.full((n, 6), 100.0))[0])
setf("force_on_club_n", {"L": np.tile([0.0, 300.0, 0.0], (n, 1)), "R": np.zeros((n, 3))})
print(_estimate_tangential_from_hand_wrench(series, "L", np.full((n, 6), 100.0))[0])
```

Actual output:

```text
500 N pull ALONG the grip axis  -> per-pad tangential estimate: [0. 0. 0. 0. 0. 0.] sum = 0.0 N
300 N push ACROSS the grip axis -> per-pad tangential estimate: [50. 50. 50. 50. 50. 50.] sum = 300.0 N
```

## Why It Is Wrong

The repository's own model says so: `pad_layout.py` documents that the pad ring has "no stiffness against
translation along the axis or against rotation about it: those loads are carried by Coulomb friction only", and
`friction_band.combined_squeeze_n` uses tangential demand `sqrt(F_ax² + (τ_ax/r)²)` with the transverse force
handled separately through normal-force redistribution (`N ≥ 2F_perp`). The estimator contradicts both. Near impact
the axial pull on a driver is of order `m v²/r` ≈ several hundred newtons; the estimator maps exactly that load to
zero friction demand.

## Impact

`scripts/grip/grip_loss_offline_report.py` reports slip/release onset from margins that ignore the dominant
slip-driving load and count a load that does not drive slip. A swing with a large centripetal pull and little
transverse force is reported safe; the reverse is reported as slipping.

## Fix Specification

1. In `load_series_from_contact_run`, when `run.tangential_force_n` is absent but `run.pair_tangential_force_n` is
   present, build the per-pad tangential series from the recorded pair traces (map pair keys to the same pad order
   used for `normal_force_n`; raise if the shapes cannot be matched). This uses the simulated friction forces
   instead of any estimate.
2. Replace the fallback estimator by the friction-carried demand:
   `F_ax = force · a`, `τ_ax = moment_about_grip_axis_point · a`, `T_side = sqrt(F_ax² + (τ_ax / r)²)` with
   `r = PadLayout.grip_radius_m` and the moment taken about a point on the grip axis (transport it with
   `M_P = M_O + (O − P) × F`); allocate `T_side` across pads in proportion to normal force. The series carries
   `torque_on_club_nm[side]` and `grip_point_m[side]` (`parity.py:180-182`); confirm the torque's reference point
   from the producer before use and transport it to the grip axis if it is not already there.
3. Rename the function (`_estimate_friction_demand_from_hand_wrench`) and fix the docstring. Mark the result as an
   estimate in `GripLoadSeries` (new field `tangential_source: Literal["recorded", "estimated_axial"]`) and print
   it in the offline report.
4. Fix the hard-coded `role = "lead" if side == "L" else "trail"` at `:85` in the same PR (UD-L-21).
5. Do NOT keep the transverse term "as a conservative addition": it is not friction demand; if transverse-load
   unloading of pads matters, it must enter through the normal forces.

## Tests to Add

`tests/unit/grip_contact/test_grip_loss_loads_friction_demand.py`:

- `test_axial_pull_is_friction_demand`: 500 N along the axis, six pads at 100 N → per-pad tangential 500/6 ± 1e-9.
- `test_transverse_push_is_not_friction_demand`: 300 N across the axis, no axial torque → zeros.
- `test_axial_torque_contributes`: 2 N·m about the axis, r = 0.0127 m → total 157.48 N ± 0.01.
- `test_recorded_pair_tangential_preferred`: a `ContactRun` with `pair_tangential_force_n` → values copied, source
  `"recorded"`.

## Acceptance Criteria

- [ ] Axial pull and axial torque produce tangential demand `sqrt(F_ax² + (τ_ax/r)²)`; pure transverse force produces none.
- [ ] A MuJoCo `ContactRun` with pair traces yields `tangential_source == "recorded"`.
- [ ] The offline report states the source of the tangential series.

## Size and Dependencies

M (≈200 lines). Do before UD-L-09 and UD-L-10, which change how these series are consumed.

## Reproduction Scripts

- [`grip_loss3.py.txt`](../evidence/UD-L/grip_loss3.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
