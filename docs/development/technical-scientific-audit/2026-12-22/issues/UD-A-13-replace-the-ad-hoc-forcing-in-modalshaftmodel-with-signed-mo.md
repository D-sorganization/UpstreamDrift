# UD-A-13: Replace the Ad Hoc Forcing in `ModalShaftModel` With Signed Modal Forces

| Field                    | Value                                                                                             |
| ------------------------ | ------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-A-13`                                                                                         |
| Severity                 | Low                                                                                               |
| Category                 | scientific-accuracy                                                                               |
| Auditor Confidence       | Confirmed-Reproduced                                                                              |
| Independent Verification | Not independently re-verified                                                                     |
| Domain                   | [UD-A](../domains/UD-A.md) — Shared Physics Core: Ball Flight, Aerodynamics, Impact, Contact, GRF |
| Suggested Issue Template | Physics                                                                                           |
| Suggested Labels         | `physics`, `needs-triage`                                                                         |
| Size                     | S                                                                                                 |
| Suggested Assignee       | Low-level agent                                                                                   |
| Wave                     | 3                                                                                                 |
| Depends On               | `UD-A-11`                                                                                         |
| Related                  | None                                                                                              |
| Shares Files With        | `UD-A-06`                                                                                         |
| Owner Decision Needed    | No                                                                                                |
| Prior Coverage           | referenced in code as issue #2166 (the scale factor only)                                         |
| Baseline Commit          | `06eb3654b6e3`                                                                                    |

## Locations

- `src/shared/python/physics/_shaft_model.py` (lines 178-207, 201-207)
- `src/shared/python/physics/ground_reaction_forces.py` (lines 185)

## Problem

`ModalShaftModel.apply_load` adds `|force| × φ × 1e-6` directly to the modal **displacement** on every call. The
`1e-6` factor is flagged in the code as ad hoc, but two further consequences are not: the force sign is discarded
(the magnitude is used), and repeated calls ratchet the deflection upward with no dependence on time step,
stiffness or mass. `step()` then integrates an unforced oscillator.

## Evidence

`_shaft_model.py:201-207`:

```python
            modal_force = (
                phi_at_load * math.sqrt(np.vdot(force, force))
            )  # ⚡ Bolt: math.sqrt(np.vdot) is ~3x faster than np.linalg.norm for small 1D arrays
            # Scale factor needs proper modal mass derivation (see issue #2166).
            # Current 1e-6 is an ad-hoc value that produces plausible
            # deflections but lacks rigorous justification.
            self.modal_coords[i] += modal_force * 1e-6
```

Reproduction (`../evidence/UD-A/t06_shaft.py.txt`, section 6; standard graphite shaft, tip load):

```
   tip deflection after apply_load(-10 N) = 2.9999999999999997e-05
   tip deflection after 1000 apply_load(+10 N) calls without step = 0.029999999999999284
   static FEM tip deflection for 10 N on standard shaft: 0.05868411801295859
```

## Why It Is Wrong

A modal coordinate obeys `m_i q̈ + 2ζω_i m_i q̇ + m_i ω_i² q = φ_i(x_F)·F`, with `m_i = ∫ μ φ_i² dx`; the static
response is `q_i = φ_i F / (m_i ω_i²)` and reverses with the sign of F. The model returns +3e-5 m for a −10 N load
where the finite-element solution of the same shaft is −0.0587 m.

## Impact

`create_shaft_model(ShaftFlexModel.MODAL)` has no caller in `src/`; anyone selecting it gets deflections of the
wrong sign and roughly 2,000× too small for a single call. Reported as Low because it is unused and partly
labelled.

## Fix Specification

1. Add `self.modal_forces = np.zeros(n_modes)` and `self.modal_masses`; in `initialize` compute
   `m_i = ∫ μ(x) φ_i(x)² dx` by trapezoidal quadrature over `properties.station_positions` (use the per-station
   mass profile, not the average; use the same `np.trapezoid`/`np.trapz` compatibility lookup as
   `ground_reaction_forces.py:185`).
2. `apply_load`: take the signed transverse component (`force[1]`, matching the FEM model) and do
   `self.modal_forces[i] += phi_at_load * force[1]`; do not touch `modal_coords`.
3. `step`: `acc = modal_forces[i]/m_i − 2ζω q̇ − ω² q`; integrate as now; zero `modal_forces` after the step.
4. Add `ModalShaftModel.compute_static_solution(position, force)` returning `Σ φ_i(x)·φ_i(x_F)·F/(m_i ω_i²)`.
5. State in the class docstring that the polynomial shapes `x²(3−2x)` and `x^{n+1}` are not orthogonal eigenmodes
   and the model is qualitative; alternatively (preferred, larger) obtain modes from
   `FiniteElementShaftModel` (`eigh(K, M)`) and drop the polynomial shapes.
6. Close or update issue #2166 through a PR that cites this change; do not close it by hand.

## Tests to Add

`tests/unit/physics/test_modal_shaft_forcing.py`:

- `test_load_sign_reverses_deflection`: ±10 N give equal and opposite tip deflection after a settle run.
- `test_repeated_apply_without_step_does_not_move_shaft`: 1,000 `apply_load` calls with no `step` → deflections all zero.
- `test_static_modal_response_first_mode`: single-mode static tip deflection equals `φ₁(L)² F/(m₁ω₁²)` to 1e-12.

## Acceptance Criteria

- [ ] No literal `1e-6` scale remains in `apply_load`.
- [ ] `t06_shaft.py` section 6 shows a negative deflection for a negative load and zero drift without stepping.

## Size and Dependencies

S (M if modes are taken from the FEM). After UD-A-11 if the FEM modes are reused.

## Reproduction Scripts

- [`t06_shaft.py.txt`](../evidence/UD-A/t06_shaft.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
