# UD-Q-09: Normalise the Energy-Balance Check by Work, Not by a Datum-Dependent Total Energy

| Field                    | Value                                                                                                                |
| ------------------------ | -------------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-Q-09`                                                                                                            |
| Severity                 | Medium                                                                                                               |
| Category                 | numerical-method                                                                                                     |
| Auditor Confidence       | Confirmed-Reproduced                                                                                                 |
| Independent Verification | Not independently re-verified                                                                                        |
| Domain                   | [UD-Q](../domains/UD-Q.md) — Scientific Governance: Design Manual, SPEC, Ledgers and Validation Evidence Versus Code |
| Suggested Issue Template | Physics                                                                                                              |
| Suggested Labels         | `physics`, `needs-triage`                                                                                            |
| Size                     | S                                                                                                                    |
| Suggested Assignee       | Low-level agent                                                                                                      |
| Wave                     | 2                                                                                                                    |
| Depends On               | None                                                                                                                 |
| Related                  | None                                                                                                                 |
| Shares Files With        | `UD-A-12`                                                                                                            |
| Owner Decision Needed    | No                                                                                                                   |
| Prior Coverage           | New.                                                                                                                 |
| Baseline Commit          | `06eb3654b6e3`                                                                                                       |

## Locations

- `src/shared/python/physics/physics_validation.py` (lines 217)

## Problem

`PhysicsValidator.verify_energy_conservation` compares the one-step energy change with the work of the applied
torques, then divides the mismatch by `max(|work|, |E_t|, 1e-10)`. `E_t` includes potential energy measured from
world `z = 0`, so the pass threshold scales with how high the model sits. The check passes when the applied torque
never reaches the dynamics.

## Evidence

`physics_validation.py:283-290`:

```python
        dE = E_next - E_t
        energy_error = abs(dE - work_applied)

        # Relative error (avoid division by zero)
        denominator = max(abs(work_applied), abs(E_t), 1e-10)
        relative_error = energy_error / denominator

        passes = relative_error < self.tolerance_energy
```

Reproduction (`../evidence/UD-Q/repro_energy_validator.py.txt`, canonical triple pendulum, `τ·q̇ = 32.5 W`, `dt = 1 ms`; the subclass
steps with zero torque while reporting the torque to the check):

```text
correct physics : True rel_err=1.60e-05
torque dropped  : True rel_err=3.07e-04 | Energy conserved: ΔE=-1.7858e-03 J, Work=3.2567e-02 J, Error=3.4353e-02 J (3.07e-04 relative)
```

The mismatch is 105 % of the claimed work and is reported as "Energy conserved".

A second defect is in the same path: `step_forward` applies `torques[: len(ctrl)]` through `data.ctrl`
(`:217`), while the work uses `τ·q̇` over generalized velocities (`:274-281`). For a model with no actuators, or
with actuator gear other than 1, the applied generalized force is not `τ`.

Refutation attempt: a multi-step check might exist. `run_full_validation` (`:392`) calls the same single-step method.

## Why It Is Wrong

A power-balance test must be sensitive to the power it balances. With `|E_t| ≈ 112 J` and tolerance `1e-3`, any
mismatch under 0.112 J per millisecond step (112 W) passes. Adding a constant to the height datum loosens it further.

## Impact

The module is the repository's named physics validator. It reports conservation for a model whose actuation is
disconnected, which is the U1 defect class (#9477). It has no production caller today; unit tests use it.

## Fix Specification

1. Compute `relative_error = energy_error / max(abs(work_applied), abs(dE), eps_abs)` where
   `eps_abs = tolerance_energy_abs` is a new constructor argument in joules (default `1e-9`). Remove `abs(E_t)`.
2. Pass when `energy_error <= tolerance_energy_abs` or `relative_error < tolerance_energy`.
3. Account for dissipation: subtract `∫ q̇ᵀ D q̇ dt` using `model.dof_damping`, or reject models with non-zero damping
   in this check with a clear error.
4. Apply the torque as a generalized force: write `data.qfrc_applied[:] = torques` and leave `ctrl` at zero, so the
   work definition and the applied load match for any actuator layout. Require `len(torques) == model.nv`.
5. Re-tune `tolerance_energy` against the integrator: for RK4 at 1 ms the measured correct-physics mismatch above is
   1.8e-3 J on 3.3e-2 J of work (5.5 %), so a single-step relative tolerance of `1e-3` on work is not reachable.
   Integrate N steps (for example 100) and compare cumulative work with cumulative energy change, or use the
   midpoint power. Record the measured numbers in the PR as the tolerance evidence.

## Tests to Add

- The torque-dropped subclass from `../evidence/UD-Q/repro_energy_validator.py.txt` must fail.
- Shifting the model 100 m upward must not change the verdict.
- A model with `nu = 0` and non-zero `torques` must either apply them or raise.

## Acceptance Criteria

- [ ] `../evidence/UD-Q/repro_energy_validator.py.txt` prints `torque dropped : False`.
- [ ] The correct-physics case still passes with the documented tolerance.
- [ ] No term in the normaliser depends on the potential-energy datum.

## Size and Dependencies

S–M. Step 5 changes a tolerance; follow the repository's `Tolerance-Change-Evidence` rule.

---

## Reproduction Scripts

- [`repro_energy_validator.py.txt`](../evidence/UD-Q/repro_energy_validator.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
