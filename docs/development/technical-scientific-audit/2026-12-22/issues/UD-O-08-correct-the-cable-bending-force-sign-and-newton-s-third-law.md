# UD-O-08: Correct the Cable Bending Force (Sign and Newton's Third Law)

| Field                    | Value                                                                                        |
| ------------------------ | -------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-O-08`                                                                                    |
| Severity                 | Medium                                                                                       |
| Category                 | scientific-accuracy                                                                          |
| Auditor Confidence       | Confirmed-Reproduced                                                                         |
| Independent Verification | Confirmed by independent verifier                                                            |
| Domain                   | [UD-O](../domains/UD-O.md) — Robotics, Control, Learning, Neural Motion and Research Modules |
| Suggested Issue Template | Physics                                                                                      |
| Suggested Labels         | `physics`, `needs-triage`                                                                    |
| Size                     | S                                                                                            |
| Suggested Assignee       | Low-level agent                                                                              |
| Wave                     | 2                                                                                            |
| Depends On               | None                                                                                         |
| Related                  | None                                                                                         |
| Shares Files With        | `UD-O-12`                                                                                    |
| Owner Decision Needed    | No                                                                                           |
| Prior Coverage           | none                                                                                         |
| Baseline Commit          | `06eb3654b6e3`                                                                               |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Compared the bending force with the numerical gradient of the bending energy. For a bent three-node cable (stiffness 1000) the code gives only +275.9 in y on the middle node; the gradient gives −2378.1 there and +1189.1 on each end. Over 20 random eight-node cables the cosine between the code's force and the correct force was between −0.93 and −0.71, so it pushes the wrong way, and the internal forces did not sum to zero (6 % to 82 % of the force norm). In a free simulation the bend grew from 0.02 to 0.46 m and the cable drifted by about 1 m in 4 s. The proposed formula matches the gradient to 9e-11, sums to zero to 5e-13, and makes the bend decay. Lowered to Medium: the manual describes this package as experimental and nothing outside tests imports it.

## Locations

- `src/research/deformable/objects.py` (lines 550-577, 562-577)

## Problem

The cable's bending force is applied only to the middle node of each node triple and points _away_ from the
chord, so a bent cable is pushed to bend further. Because nothing is applied to the two neighbours, the
internal forces do not sum to zero: the cable accelerates its own centre of mass.

## Evidence

`src/research/deformable/objects.py:562-577` (elided line marked `...`):

```python
                bend_force = k_bend * (1 - cos_angle)
                direction = (
                    v2[active] / l2[active, np.newaxis]
                    - v1[active] / l1[active, np.newaxis]
                )
                ...
                    forces[middle_indices] -= (
                        bend_force[bending_active, np.newaxis]
                        * direction[bending_active]
                        / direction_norm[bending_active, np.newaxis]
                    )
```

Reproduction `../evidence/UD-O/cable_repro.py.txt` (three nodes `(0,0,0), (0.5,0.2,0), (1,0,0)`, rest lengths equal to the
current segment lengths so stretching forces vanish, gravity excluded):

```
(a) internal forces on bent, unstretched cable:
 [[   0.            0.            0.        ]
 [   0.         7692.30769231    0.        ]
 [   0.            0.            0.        ]]
    middle node sits at y=+0.2 above the chord; force_y on middle = +7692.308
    (restoring force must point toward the chord, i.e. negative y)
    sum of internal forces (must be 0 by Newton III): [   0.         7692.30769231    0.        ]
(c) middle-node height above chord over 20 steps of 0.1 ms: start 0.20000 -> end 0.20002
```

## Why It Is Wrong

With unit tangents `t₁ = v₁/l₁`, `t₂ = v₂/l₂`, `t₂ − t₁` points from the middle node toward the chord (here
−y). The code subtracts a positive multiple of it, i.e. pushes the node in `+y`. A conservative bending model
derives all three nodal forces from one energy, e.g. `E = k_b (1 − cos θ)`, `cos θ = t₁·t₂`:
`F_{i+1} = k_b (t₁ − cos θ · t₂)/l₂`, `F_{i−1} = −k_b (t₂ − cos θ · t₁)/l₁`, `F_i = −(F_{i−1} + F_{i+1})`
(gradient of the energy; cf. Bergou et al., "Discrete Elastic Rods", SIGGRAPH 2008, for the general form).
These sum to zero and produce zero net torque. For the reproduction geometry they give `F_i` along −y.

## Impact

Any cable/rope simulation with non-zero bending stiffness (the default: `k_bend = 0.1·k_stretch` when not
supplied, `objects.py:537`) is unstable in bending and violates momentum conservation. Results from
`Cable.step` are not physically meaningful.

## Fix Specification

1. Replace the block at `objects.py:550-577` with the three-node energy-gradient forces above, vectorised:
   compute `t1`, `t2`, `c = clip(sum(t1*t2), −1, 1)` for active triples;
   `f_next = k_bend * (t1 − c[:,None]*t2) / l2[:,None]`; `f_prev = −k_bend * (t2 − c[:,None]*t1) / l1[:,None]`;
   accumulate with `np.add.at(forces, idx+1, f_next)`, `np.add.at(forces, idx−1, f_prev)`,
   `np.add.at(forces, idx, −(f_next + f_prev))`.
2. Document `bending_stiffness` as an energy scale in joules (N·m); the default must not be derived from
   `youngs_modulus` with mismatched units — see UD-O-12 for the unit clean-up; until then keep the numeric
   default but state the unit in the docstring.
3. Fixed (pinned) nodes: apply the existing pin mask after accumulation, as for stretch forces.
4. Do not "fix" by flipping the sign only; a middle-node-only force still violates Newton's third law.

## Tests to Add

`tests/research/test_cable_bending.py`:

- `test_bending_force_is_restoring`: reproduction geometry → `F_middle,y < 0`, `F_end,y > 0`.
- `test_internal_forces_sum_to_zero` and `test_internal_torque_is_zero` (`Σ x_i × F_i = 0`), tolerance 1e-9
  relative, for 20 random bent configurations.
- `test_bending_force_matches_energy_gradient`: central finite difference of `k_b Σ(1 − cos θ_i)` with step
  1e-6, tolerance 1e-5 relative.
- `test_straight_cable_has_zero_bending_force`.
- `test_bent_cable_straightens`: with damping and no gravity the middle-node height decreases monotonically
  over the first 100 steps.

## Acceptance Criteria

- [ ] `cable_repro.py` (a) shows a negative y force on the middle node and a zero force sum.
- [ ] Energy-gradient test passes.

## Size and Dependencies

S. Independent.

## Reproduction Scripts

- [`cable_repro.py.txt`](../evidence/UD-O/cable_repro.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
