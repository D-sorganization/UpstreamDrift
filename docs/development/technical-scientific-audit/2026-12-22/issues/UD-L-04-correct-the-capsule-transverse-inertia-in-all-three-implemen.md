# UD-L-04: Correct the Capsule Transverse Inertia in All Three Implementations and Replace the Tautological Oracle

| Field                    | Value                                                                                                     |
| ------------------------ | --------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-L-04`                                                                                                 |
| Severity                 | Medium                                                                                                    |
| Category                 | scientific-accuracy                                                                                       |
| Auditor Confidence       | Confirmed-Reproduced                                                                                      |
| Independent Verification | Confirmed by independent verifier                                                                         |
| Domain                   | [UD-L](../domains/UD-L.md) — Model Generation, Humanoid Builder, Grip/Hand Contact, Club Data and Fitting |
| Suggested Issue Template | Physics                                                                                                   |
| Suggested Labels         | `physics`, `needs-triage`                                                                                 |
| Size                     | S                                                                                                         |
| Suggested Assignee       | Low-level agent                                                                                           |
| Wave                     | 2                                                                                                         |
| Depends On               | None                                                                                                      |
| Related                  | `UD-L-01`, `UD-L-13`                                                                                      |
| Shares Files With        | None                                                                                                      |
| Owner Decision Needed    | No                                                                                                        |
| Prior Coverage           | referenced in code as "fixed once and reverted by the squash b8d95ad25" (a different error)               |
| Baseline Commit          | `06eb3654b6e3`                                                                                            |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Derived the solid capsule symbolically (hemisphere centroid 3r/8 from the flat face) and checked it by numerical quadrature and in MuJoCo; all agree with the finding's formula. The repository's transverse moment is too high by exactly (9/64)·m_s·r², where m_s is the mass of the two caps: +35 % at zero cylinder length, +11 % at r = L. The axial moment is right. The regression test compares against a copy of the same expression, so it cannot detect this. **Severity lowered:** on real limbs the error is small. In the model from the mounted Character Builder endpoint (1.75 m, 75 kg) it is +0.8 % for the thigh, +0.1 to +0.3 % for shin and arms, and +4.7 % for the tiny shoulder links; trunk, head, hands and feet are not capsules. The proposed formula is correct.

## Locations

- `src/shared/python/humanoid_character_builder/mesh/primitive_inertia.py` (lines 211-213, 217)
- `src/shared/python/model_generation/inertia/primitives.py` (lines 174-187)
- `tests/unit/tools/model_generation/test_capsule_inertia_fix.py` (lines 54-59)

## Problem

All three capsule implementations compute the transverse (perpendicular-to-axis) inertia of the two hemispherical
caps as `(2/5)·m_s·r² + m_s·(L/2 + 3r/8)²`. `(2/5)·m_s·r²` is the caps' inertia about the centre of the _flat
face_, not about each hemisphere's own centre of mass, so the parallel-axis shift is applied from the wrong point.
The result is too large by `m_s·(9/64)·r²`.

## Evidence

`primitives.py:174-187`:

```python
    i_sphere_center = (2.0 / 5.0) * m_sphere * radius**2

    # Each hemisphere is offset from center
    # Using parallel axis theorem
    # Distance from capsule center to hemisphere center
    hemisphere_offset = length / 2.0 + (3.0 / 8.0) * radius
    ...
    i_sphere_perp = i_sphere_center + m_sphere * hemisphere_offset**2
```

`core/types.py:246`: `i_sphere_perp = i_sphere + m_sphere * hemisphere_offset**2`;
`primitive_inertia.py:217`: `i_sphere_trans = i_sphere_cm + m_sphere * d_hemi**2`.

The "independent oracle" in the test is the same formula (`test_capsule_inertia_fix.py:54-59`):

```python
    i_sphere_center = (2.0 / 5.0) * m_sphere * radius**2

    hemisphere_offset = length / 2.0 + (3.0 / 8.0) * radius

    # CORRECT: factor is 1.0, not 0.5
    i_sphere_perp = i_sphere_center + m_sphere * hemisphere_offset**2
```

with `ATOL = 1e-12  # Tight tolerance -- all implementations use the same formula` (`:101`).

Reproduction (`../evidence/UD-L/capsule_check.py.txt`): compare against the closed form and against MuJoCo's own capsule inertia.

```python
import math, mujoco
from src.shared.python.model_generation.inertia.primitives import capsule_inertia
def exact(m, r, L):
    vc = math.pi*r*r*L; vs = 4/3*math.pi*r**3; mc = m*vc/(vc+vs); ms = m*vs/(vc+vs)
    return mc*(3*r*r + L*L)/12 + ms*(0.4*r*r + L*L/4 + 3*L*r/8)
def mj(m, r, L):
    g = f'type="capsule" size="{r} {L/2}"' if L > 0 else f'type="sphere" size="{r}"'
    return mujoco.MjModel.from_xml_string(
        f'<mujoco><worldbody><body><geom {g} mass="{m}"/></body></worldbody></mujoco>').body_inertia[1][0]
for m, r, L in [(1, .05, 0), (1, .05, .05), (7, .07, .30), (1.2, .04, .20), (10, .1, .01)]:
    print(m, r, L, capsule_inertia(m, r, L)["ixx"], exact(m, r, L), mj(m, r, L))
```

Actual output (transverse inertia, kg·m²):

```text
m=1    r=0.05 L=0.00: repo 1.351563e-03  exact 1.000000e-03  mujoco 1.000000e-03  err +35.16%
m=1    r=0.05 L=0.05: repo 2.022321e-03  exact 1.821429e-03                        err +11.03%
m=7    r=0.07 L=0.30: repo 1.014362e-01  exact 1.002916e-01                        err  +1.14%
m=1.2  r=0.04 L=0.20: repo 7.039579e-03  exact 6.982737e-03                        err  +0.81%
m=10   r=0.10 L=0.01: repo 5.576163e-02  exact 4.268023e-02                        err +30.65%
```

Axial inertia agrees with the closed form and MuJoCo in every case. At `L = 0` the repository's "capsule" is a
sphere whose inertia it reports 35 % too high.

## Why It Is Wrong

For a solid hemisphere of mass `m_h` and radius `r`: inertia about a diameter of its flat face is `(2/5)m_h r²`; its
COM is `3r/8` from the flat face; so about a transverse axis through its own COM it is
`(2/5 − 9/64) m_h r² = (83/320) m_h r²`. Shifting to the capsule centre (distance `d = L/2 + 3r/8`):

`I_caps,⊥ = 2·[(83/320)(m_s/2) r² + (m_s/2) d²] = m_s·[(2/5) r² + L²/4 + (3/8) L r]`.

The code's value exceeds this by `m_s·(9/64) r²`. Limit check: `L → 0` must give the sphere value `(2/5) m r²`.

## Impact

Every capsule link produced through `InertiaCalculator`, `Inertia.from_capsule`, `ParametricBuilder`, the assets
REST route, the CLI and the humanoid builder's primitive path carries an over-estimated transverse inertia: about
+1 % for slender limb-like capsules, +11 % to +35 % for stubby ones (cylinder length comparable to or smaller than the radius). The dedicated
regression test asserts equality with a copy of the same expression, so the gate cannot fail.

## Fix Specification

1. Create one function, `capsule_inertia(mass, radius, length, axis)` in `model_generation/inertia/primitives.py`,
   and make `Inertia.from_capsule` (`core/types.py`) and `PrimitiveInertiaCalculator.compute_capsule`
   (`humanoid_character_builder/mesh/primitive_inertia.py`) delegate to it (respect import direction:
   `humanoid_character_builder` may import `model_generation.inertia.primitives`; if a cycle appears, move the
   function to a leaf module both import).
2. Formula (z = capsule axis, `L` = cylinder length, `r` = radius, `m_c`, `m_s` split by volume as today):
   `I_axial = ½ m_c r² + (2/5) m_s r²`;
   `I_perp = m_c (3r² + L²)/12 + m_s [(2/5) r² + L²/4 + (3/8) L r]`.
3. Fix the stale comment at `primitive_inertia.py:211-213` ("+/- (h/2 + 2r/3)").
4. Replace `_correct_capsule_inertia` in `test_capsule_inertia_fix.py` by an oracle that does not share code or
   algebra with production: numerical quadrature of `∫(x² + z²) dm` over the solid (e.g. `scipy.integrate.quad` in
   cylindrical slices), plus the MuJoCo cross-check when `mujoco` is importable.
5. Do NOT widen `ATOL` to make an old golden value pass; regenerate any golden URDF/JSON that embeds capsule
   inertias and list them in the PR.
6. Mirror to Tools (seam ruling) and add the formula to the calculation registry / design manual chapter that covers
   primitive inertias.

## Tests to Add

`tests/unit/tools/model_generation/test_capsule_inertia_fix.py` (rewrite):

- `test_zero_length_equals_sphere`: `capsule(m, r, 0)` transverse and axial both equal `0.4·m·r²` within 1e-12
  relative (replace the current `>=` assertion).
- `test_matches_quadrature`: five (m, r, L) cases above, relative error < 1e-9 against quadrature.
- `test_matches_mujoco` (skip without mujoco): relative error < 1e-6 against `MjModel.body_inertia`.
- `test_three_entry_points_agree`: `capsule_inertia`, `Inertia.from_capsule`, `compute_capsule` identical.
- `test_long_capsule_tends_to_cylinder`: `L = 1000 r` within 0.5 % of the solid cylinder value.

## Acceptance Criteria

- [ ] `capsule(1, 0.05, 0)` returns 1.000000e-03 kg·m² on all three axes.
- [ ] All five reference cases match quadrature to 1e-9 relative and MuJoCo to 1e-6.
- [ ] Only one implementation of the formula remains; the other two entry points delegate.
- [ ] The test oracle contains no expression copied from production code.

## Size and Dependencies

S–M (≈120 lines plus regenerated goldens). No dependencies; do first because UD-L-01 and UD-L-13 consume it.

## Reproduction Scripts

- [`capsule_check.py.txt`](../evidence/UD-L/capsule_check.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
