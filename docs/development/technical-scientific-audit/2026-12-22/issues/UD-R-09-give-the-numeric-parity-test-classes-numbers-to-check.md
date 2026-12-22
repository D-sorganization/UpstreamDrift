# UD-R-09: Give the "Numeric Parity" Test Classes Numbers to Check

| Field                    | Value                                                                       |
| ------------------------ | --------------------------------------------------------------------------- |
| Audit ID                 | `UD-R-09`                                                                   |
| Severity                 | Medium                                                                      |
| Category                 | validation-gap                                                              |
| Auditor Confidence       | Confirmed-Reproduced                                                        |
| Independent Verification | Not independently re-verified                                               |
| Domain                   | [UD-R](../domains/UD-R.md) — Findings Still Open From the 2026-10-16 Review |
| Suggested Issue Template | Bug                                                                         |
| Suggested Labels         | `bug`, `needs-triage`                                                       |
| Size                     | S                                                                           |
| Suggested Assignee       | Low-level agent                                                             |
| Wave                     | 2                                                                           |
| Depends On               | None                                                                        |
| Related                  | None                                                                        |
| Shares Files With        | `UD-A-10`, `UD-R-13`                                                        |
| Owner Decision Needed    | No                                                                          |
| Prior Coverage           | F-UD-012 (Medium) — **still present**, unchanged                            |
| Baseline Commit          | `06eb3654b6e3`                                                              |

## Locations

- `rust_core/upstream-physics/src/ball_flight.rs` (lines 525-568)
- `rust_core/upstream-physics/src/contact.rs` (lines 159-166, 492)
- `rust_core/upstream-physics/src/lib.rs` (lines 52-65)
- `rust_core/upstream-physics/src/rk4.rs` (lines 336)
- `tests/rust_bindings/test_rust_python_numeric_parity.py` (lines 128-134, 128-140)

## Problem

The module's docstring says it exists because earlier parity tests "did NOT compare the exact numeric output
of Rust vs Python". Two of its classes still compare nothing: `TestRK4NumericParity` ("Verify RK4 integrator
matches analytical solutions to high precision") asserts that a config object is not `None`, and
`TestContactParity` ("Verify Rust contact model matches Python physics") asserts that a parameter object is
not `None`.

## Evidence

`test_rust_python_numeric_parity.py:128-134` and `:150-153`:

```python
class TestRK4NumericParity:
    """Verify RK4 integrator matches analytical solutions to high precision."""

    def test_config_creation(self) -> None:
        """IntegratorConfig must accept and store params correctly."""
        config = upstream_physics.IntegratorConfig(dt=0.01, max_steps=500)
        assert config is not None
```

```python
    def test_elastic_bounce_rust(self) -> None:
        """Perfectly elastic contact parameters must construct successfully."""
        params = upstream_physics.ContactParameters(cor=1.0, friction=0.0)
        assert params is not None
```

Refutation attempt: the Rust crate does test the integrator against closed forms internally
(`rust_core/upstream-physics/src/rk4.rs:336 test_exponential_decay`, `:365 test_harmonic_oscillator`,
`:502 test_projectile_motion`; `contact.rs:492 test_elastic_bounce`). So the kernel is covered by `cargo
test`; what is not covered is the **Python binding** — argument order, units and field mapping across PyO3 —
which is the thing these Python classes claim to verify.

## Why It Is Wrong

A test named and documented as an analytical-accuracy check that cannot fail on a wrong number is a false
record of validation (shared brief, "Validation gaps": a test that cannot fail).

## Impact

A swapped argument or wrong unit in `simulate_ball_trajectory_py` / `calculate_impact_py` would pass this
module.

## Fix Specification

File: `tests/rust_bindings/test_rust_python_numeric_parity.py`.

1. Keep the two constructor tests but move them to a class named `TestBindingConstruction` with an accurate
   docstring.
2. Replace the body of `TestRK4NumericParity` with a vacuum-projectile test through the PyO3 entry point
   (signature at `rust_core/upstream-physics/src/lib.rs:52-65`), mirroring the Rust unit test at
   `ball_flight.rs:525-568`:
   - `ball = upstream_physics.AeroBallProperties(mass=0.04593, radius=0.02135, drag_coefficient=0.0, spin_decay_rate=0.0)`
   - `air = upstream_physics.AirProperties(density=0.0, viscosity=1.81e-5, temperature=288.15, pressure=101325.0)`
     (the constructor accepts zero density)
   - `g = 9.80665`, `v0 = (30.0, 0.0, 20.0)`, `pos0 = (0, 0, 0)`, `omega0 = 0.0`,
     `config = IntegratorConfig(dt=1e-3, max_steps=20000)`.
   - Expected: for every point except the last, `x = 30 t`, `z = 20 t − ½ g t²`, `vz = 20 − g t` with
     `abs=1e-9` (classical RK4 is exact for a constant-acceleration ODE up to round-off); the last point has
     `z == 0.0` exactly and `x = 30 · (2·20/g) = 122.3659…` m with `abs=1e-5` (the landing point is linearly
     interpolated inside one step; the bound is `g·dt²/8 · |vx/vz|`).
3. Replace the body of `TestContactParity` with closed-form impact checks through `calculate_impact_py`
   (`lib.rs:85-97`), surface normal +Z. The Python `ContactResult` exposes only `speed` today
   (`rust_core/upstream-physics/src/contact.rs:159-166`), so first add read-only getters for `velocity` (as a
   3-tuple), `spin_rate` and `energy_lost`. Then assert:

   - `calculate_impact_py(0, 0, -10, 0.0, ContactParameters(cor=1.0, friction=0.0))`: velocity `(0, 0, 10)` and
     `energy_lost == 0`, both `abs=1e-9`;
   - `cor=0.5`: velocity `(0, 0, 5)` and `energy_lost = ½ m (10² − 5²)`, with `m` read from the parameter object;
   - `vx = 7`, `cor=0.5`, `friction=0.0`: velocity `(7, 0, 5)`.

   These values and the projectile values in step 2 were checked against the built binding
   (`../evidence/UD-R/repro_f012.py.txt`): speeds 10, 5 and 8.602325; projectile error 1.4e-11 before landing and 8.6e-7 m at
   landing.

4. Do not weaken or delete the module-level skip; it is correct that these need the wheel.

## Tests to Add

Those in the specification (same file): `TestRK4NumericParity::test_vacuum_projectile_matches_closed_form`,
`TestContactParity::test_elastic_normal_bounce_closed_form`,
`TestContactParity::test_cor_half_energy_loss_closed_form`,
`TestContactParity::test_frictionless_keeps_tangential_velocity`.

## Acceptance Criteria

- [ ] No test in the two classes has `assert ... is not None` as its only assertion.
- [ ] The projectile test fails if `vel0` components are permuted or gravity is given a wrong sign (verify once locally by editing the call).
- [ ] The module passes in the CI unit gate that installs the wheel (`ci-standard.yml:1430-1442`).

## Size and Dependencies

S. Needs the built `upstream_physics` wheel to run.

## Reproduction Scripts

- [`repro_f012.py.txt`](../evidence/UD-R/repro_f012.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
