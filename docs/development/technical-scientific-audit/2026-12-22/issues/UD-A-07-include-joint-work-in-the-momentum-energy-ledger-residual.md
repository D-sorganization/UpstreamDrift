# UD-A-07: Include Joint Work in the Momentum/Energy Ledger Residual

| Field                    | Value                                                                                             |
| ------------------------ | ------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-A-07`                                                                                         |
| Severity                 | Medium                                                                                            |
| Category                 | validation-gap                                                                                    |
| Auditor Confidence       | Confirmed-Reproduced                                                                              |
| Independent Verification | Not independently re-verified                                                                     |
| Domain                   | [UD-A](../domains/UD-A.md) — Shared Physics Core: Ball Flight, Aerodynamics, Impact, Contact, GRF |
| Suggested Issue Template | Bug                                                                                               |
| Suggested Labels         | `bug`, `needs-triage`                                                                             |
| Size                     | S                                                                                                 |
| Suggested Assignee       | Low-level agent                                                                                   |
| Wave                     | 2                                                                                                 |
| Depends On               | None                                                                                              |
| Related                  | None                                                                                              |
| Shares Files With        | None                                                                                              |
| Owner Decision Needed    | No                                                                                                |
| Prior Coverage           | none                                                                                              |
| Baseline Commit          | `06eb3654b6e3`                                                                                    |

## Locations

- `src/shared/python/physics/momentum_energy_ledger.py` (lines 205-210)
- `tests/unit/analysis/test_momentum_energy_ledger_15688.py` (lines 130-131)

## Problem

`MomentumEnergyFrame` carries `w_joint_j` (cumulative joint/actuator work) but the work–energy residual ignores
it: `ΔE − ΔW_ext + ΔW_diss`. An actuated system whose producer books actuator work in `w_joint_j` fails closure,
and the field can hold any value without detection. The unit test named "actuated joint work energy closure"
passes only because it writes the same work into both `w_joint_j` and `w_ext_j`.

## Evidence

`momentum_energy_ledger.py:205-210`:

```python
    e_res = (
        (t_trans + t_rot + v_pot)
        - (t_trans[0] + t_rot[0] + v_pot[0])
        - (w_ext - w_ext[0])
        + (w_diss - w_diss[0])
    )
```

`test_momentum_energy_ledger_15688.py:130-131`:

```python
                w_joint_j=w,
                w_ext_j=w,
```

Reproduction (`../evidence/UD-A/t09_misc.py.txt`, section B; rotor I = 0.25 kg·m² driven by a 5 N·m joint torque):

```
  joint work booked ONLY as w_joint_j (w_ext=0)              -> LedgerConservationError: work-energy residual exceeds 0.00125 J
  joint work duplicated into w_ext_j (as the unit test does) -> accepted, max|energy residual| = 1.78e-15 J
  w_ext_j correct, w_joint_j = 1000x wrong                   -> accepted, max|energy residual| = 1.78e-15 J
```

(Case 1 keeps the unit test's external-torque bookkeeping on the angular-momentum side; the point is only that
`w_joint_j` never enters the energy residual, which case 3 shows directly.)

## Why It Is Wrong

For a multibody system with internal actuators, `Δ(T + V) = W_joint + W_ext − W_diss`. Joint torques are internal
forces: they change mechanical energy but not total linear or angular momentum, which is why the ledger keeps
them out of `tau_ext_com_n_m`. Booking joint work as external work to make the residual close contradicts the
momentum side of the same ledger, and a field that never enters a check is unvalidated data in a "fail-closed"
contract.

## Impact

No producer in `src/` builds this ledger yet (only the test does), so nothing is mis-reported today; the first
real producer (a torque-driven swing) will either fail closure or adopt the test's double-booking convention.

## Fix Specification

1. In `build_momentum_energy_ledger` read `w_joint = col("w_joint_j")` before the residual and use
   `e_res = ΔE − (w_joint − w_joint[0]) − (w_ext − w_ext[0]) + (w_diss − w_diss[0])`.
2. Include `np.abs(w_joint)` in the scale passed to `_atol` for the energy tolerance.
3. Document on `MomentumEnergyFrame`: `w_joint_j` = cumulative work of internal joint/actuator torques;
   `w_ext_j` = cumulative work of external non-conservative forces only (gravity is in `v_pot_j`); the two are
   disjoint.
4. Fix `test_tv04_actuated_joint_work_energy_closure` to set `w_ext_j=0.0` and `tau_ext_com_n_m=0` with constant
   `l_com` replaced by a case that is physically consistent: a reaction-free rotor cannot gain angular momentum
   from an internal torque, so model a two-body counter-rotating pair (L_total = 0) or keep the external torque
   and book its work as `w_ext_j` with `w_joint_j=0`. Add a second test for the pure-joint case.
5. Do not widen `energy_atol_j` to make a mis-booked series pass.

## Tests to Add

In `tests/unit/analysis/test_momentum_energy_ledger_15688.py`:

- `test_joint_work_alone_closes`: counter-rotating pair, `w_joint_j = ΔT`, `w_ext_j = 0` → accepted, residual < 1e-11 J.
- `test_wrong_joint_work_is_rejected`: same series with `w_joint_j` scaled by 2 → `LedgerConservationError`.
- `test_double_booked_work_is_rejected`: `w_joint_j = w_ext_j = ΔT` → `LedgerConservationError`.

## Acceptance Criteria

- [ ] Every work field in the frame participates in exactly one residual.
- [ ] `t09_misc.py` section B: first case accepted, second and third rejected.

## Size and Dependencies

S. Independent.

## Reproduction Scripts

- [`t09_misc.py.txt`](../evidence/UD-A/t09_misc.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
