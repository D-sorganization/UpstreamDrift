# UD-A-11: Derive Shaft FEM Damping From `damping_ratio` and Apply Loads Consistently

| Field                    | Value                                                                                             |
| ------------------------ | ------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-A-11`                                                                                         |
| Severity                 | Medium                                                                                            |
| Category                 | numerical-method                                                                                  |
| Auditor Confidence       | Confirmed-Reproduced                                                                              |
| Independent Verification | Not independently re-verified                                                                     |
| Domain                   | [UD-A](../domains/UD-A.md) — Shared Physics Core: Ball Flight, Aerodynamics, Impact, Contact, GRF |
| Suggested Issue Template | Physics                                                                                           |
| Suggested Labels         | `physics`, `needs-triage`                                                                         |
| Size                     | M                                                                                                 |
| Suggested Assignee       | Low-level agent                                                                                   |
| Wave                     | 2                                                                                                 |
| Depends On               | None                                                                                              |
| Related                  | None                                                                                              |
| Shares Files With        | None                                                                                              |
| Owner Decision Needed    | No                                                                                                |
| Prior Coverage           | none                                                                                              |
| Baseline Commit          | `06eb3654b6e3`                                                                                    |

## Locations

- `rust_core/upstream-physics/src/shaft_fem.rs`
- `src/shared/python/physics/_shaft_fem.py` (lines 208-218, 211-218, 288-299)

## Problem

Two defects in the time-domain side of `FiniteElementShaftModel` (the stiffness and mass matrices themselves are
correct, see Verified Correct):

1. Rayleigh damping uses hard-coded `alpha = 0.1`, `beta = 1e-4`. The comment's own formula gives α = 2.28, not
   0.1, and `ShaftProperties.damping_ratio` (also copied into every `BeamElement.damping`) is never used. The
   realised modal damping of the standard shaft is 0.6 % / 2.9 % / 7.6 % for modes 1–3 instead of the stated 2 %,
   and it does not change when `damping_ratio` changes.
2. `apply_load` says it finds the "nearest node" but truncates (`int(position / L_elem)`), so a load anywhere in
   the first element is silently discarded and a load at 0.999 L is applied at 0.9 L; it also assigns rather than
   accumulates, so two loads at one node in a step leave only the second.

## Evidence

`_shaft_fem.py:211-218`:

```python
        # Derivation: for two target frequencies ω₁, ω₂ with damping ratio ζ,
        #   α = 2ζ·ω₁·ω₂ / (ω₁ + ω₂)
        #   β = 2ζ / (ω₁ + ω₂)
        # With ω₁=2π·10≈62.8, ω₂=2π·100≈628.3, ζ=0.02:
        #   α ≈ 0.1, β ≈ 5.8e-5 (rounded to 1e-4 for conservatism)
        alpha = 0.1  # Mass proportional coefficient
        beta = 0.0001  # Stiffness proportional coefficient
        self.C = alpha * self.M + beta * self.K
```

`_shaft_fem.py:288-299`:

```python
        # Find nearest node to load position
        node_idx = int(np.clip(position / L_elem, 0, self.n_nodes - 1))

        # Map to free DOF index (node 0 is fixed)
        if node_idx == 0:
            return  # Cannot apply load at fixed end
        ...
            self.f_ext[free_dof_idx] = force[1] if len(force) > 1 else force[0]
```

Reproduction (`../evidence/UD-A/t06_shaft.py.txt`, sections 3–5; uniform 1 m shaft, 10 elements, 10 N):

```
   load at a=0.050 m: FEM tip deflection 0.000000e+00, exact 1.794135e-04
   load at a=0.099 m: FEM tip deflection 0.000000e+00, exact 6.916894e-04
   load at a=0.950 m: FEM tip deflection 4.138065e-02, exact 4.500845e-02
   load at a=0.999 m: FEM tip deflection 4.138065e-02, exact 4.858152e-02
   mode 1: f=18.88 Hz, modal damping ratio from C = 0.00635 (alpha/2w + beta w/2 = 0.00635)
   mode 2: f=92.72 Hz, modal damping ratio from C = 0.02921 (alpha/2w + beta w/2 = 0.02921)
   mode 3: f=241.26 Hz, modal damping ratio from C = 0.07583 (alpha/2w + beta w/2 = 0.07583)
   comment's own formula: alpha=2*zeta*w1*w2/(w1+w2)=2.2848 (code uses 0.1), beta=2*zeta/(w1+w2)=5.787e-05 (code uses 1e-4)
   C changes when damping_ratio 0.02 -> 0.2 ? False
   two 5 N tip loads -> f_ext tip = 5.0
```

## Why It Is Wrong

For Rayleigh damping `ζ(ω) = α/(2ω) + βω/2`; matching ζ at ω₁ and ω₂ requires α = 2ζω₁ω₂/(ω₁+ω₂) and
β = 2ζ/(ω₁+ω₂). With 10 and 100 Hz and ζ = 0.02 that is α = 2.285 s⁻¹, β = 5.79e-5 s. For a point load P at
distance a on a cantilever the tip deflection is `P a² (3L − a) / (6EI)`; with consistent (Hermite) nodal loads the
cubic beam element reproduces nodal displacements exactly for uniform EI, so the 8–15 % errors above are purely
from the load placement.

## Impact

The only production consumer today, `motion_matching/club_shaft_chain.py:345-365`, uses `K`, `M` and a tip-load
static solve, which are unaffected. Anything that uses `step()` (shaft kick/lag during the downswing) gets the
first bending mode under-damped by a factor of three and higher modes over-damped, independent of the configured
ratio, and any distributed or mid-span loading is misplaced by up to one element.

## Fix Specification

1. In `_assemble_matrices`, after assembling K and M, leave `C` unset; compute it in
   `_apply_boundary_conditions` after reduction: solve `eigh(self.K, self.M, eigvals_only=True,
subset_by_index=[0, 1])` for ω₁, ω₂ (rad/s) and set `α = 2ζω₁ω₂/(ω₁+ω₂)`, `β = 2ζ/(ω₁+ω₂)` with
   `ζ = self.properties.damping_ratio`; `self.C = α·M + β·K`. For a single-element mesh with fewer than two
   positive eigenvalues use stiffness-proportional damping `β = 2ζ/ω₁`. Validate `0 ≤ ζ < 1`.
2. Replace the comment with the formula and the statement that modes 1 and 2 are damped at exactly ζ.
3. Rewrite `apply_load`: validate `0 ≤ position ≤ L` (raise `ValueError` otherwise); element index
   `e = min(int(position / L_elem), n_elements − 1)`, local `ξ = position / L_elem − e` (set ξ = 1 for the tip);
   add (`+=`) the consistent nodal loads for a transverse force F and moment M₀ to the four element DOFs using
   `N₁ = 1 − 3ξ² + 2ξ³`, `N₂ = L_e(ξ − 2ξ² + ξ³)`, `N₃ = 3ξ² − 2ξ³`, `N₄ = L_e(−ξ² + ξ³)` for the force and their
   derivatives `dN/dx` for the moment; skip the two clamped DOFs.
4. Remove the unused `BeamElement.damping` field or document it as informational; mirror any dataclass change in
   `rust_core/upstream-physics/src/shaft_fem.rs` (`BeamElement.damping`) to keep the two definitions aligned.
5. `compute_static_solution` must zero `self.f_ext` before applying its load (it currently solves with whatever
   other loads are pending) and restore afterwards.
6. Do not change the element stiffness or mass matrices.

## Tests to Add

`tests/unit/physics/test_shaft_fem_loads_and_damping.py`:

- `test_point_load_anywhere_matches_closed_form`: uniform shaft, a ∈ {0.05, 0.099, 0.5, 0.95, 0.999, 1.0}·L →
  tip deflection equals `P a²(3L − a)/(6EI)` to relative 1e-9.
- `test_loads_accumulate`: two 5 N tip loads → same deflection as one 10 N load.
- `test_out_of_range_load_rejected`: position −0.01 and 1.01·L raise `ValueError`.
- `test_modal_damping_equals_configured_ratio`: for ζ ∈ {0.005, 0.02, 0.05}, `φᵢᵀCφᵢ/(2ωᵢ)` = ζ to 1e-9 for
  modes 1 and 2 (mass-normalised eigenvectors).
- `test_free_decay_log_decrement`: release the first mode shape, integrate 20 periods with `step(dt = T₁/200)`,
  fitted logarithmic decrement = 2πζ/√(1 − ζ²) within 2 %.

## Acceptance Criteria

- [ ] `t06_shaft.py` section 3 matches the exact deflections; section 4 reports 0.02 for modes 1 and 2 and changes with `damping_ratio`.
- [ ] `club_shaft_chain.py` frequencies and tip deflections are unchanged (they use only K and M).

## Size and Dependencies

M. Independent of the ball-flight findings.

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
