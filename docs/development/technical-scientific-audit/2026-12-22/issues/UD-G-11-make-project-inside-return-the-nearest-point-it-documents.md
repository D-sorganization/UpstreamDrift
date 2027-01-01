# UD-G-11: Make `project_inside` Return the Nearest Point It Documents

| Field                    | Value                                                                                                                |
| ------------------------ | -------------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-G-11`                                                                                                            |
| Severity                 | Low                                                                                                                  |
| Category                 | numerical-method                                                                                                     |
| Auditor Confidence       | Confirmed-Reproduced                                                                                                 |
| Independent Verification | Not independently re-verified                                                                                        |
| Domain                   | [UD-G](../domains/UD-G.md) — Motion Matching Core (Kinematic/Kinetic Match, Cost, Inverse Dynamics, Counterfactuals) |
| Suggested Issue Template | Physics                                                                                                              |
| Suggested Labels         | `physics`, `needs-triage`                                                                                            |
| Size                     | S                                                                                                                    |
| Suggested Assignee       | Low-level agent                                                                                                      |
| Wave                     | 3                                                                                                                    |
| Depends On               | None                                                                                                                 |
| Related                  | None                                                                                                                 |
| Shares Files With        | None                                                                                                                 |
| Owner Decision Needed    | No                                                                                                                   |
| Prior Coverage           | None found.                                                                                                          |
| Baseline Commit          | `06eb3654b6e3`                                                                                                       |

## Locations

- `src/shared/python/motion_matching/dynamics_filter.py` (lines 61-87)
- `src/shared/python/motion_matching/pipeline/dynamics.py` (lines 645)

## Problem

The docstring says the function returns the "nearest point … inside the hull" by "cyclic projection onto the violated half-planes (Dykstra for convex sets)". The code repeatedly projects onto the single most violated half-plane with no correction terms. That is a greedy alternating projection. It returns a feasible point, but not the nearest one when the point lies in the outward cone of a hull vertex.

## Evidence

```python
# dynamics_filter.py:81–86
    for _ in range(200):
        violation = normals @ x - offsets
        worst = int(np.argmax(violation))
        if violation[worst] <= 1e-12:
            break
        x = x - violation[worst] * normals[worst]
```

Reproduction against a constrained least-squares reference on a foot-sized quadrilateral:

```python
"""UD-G repro J: dynamics_filter.project_inside is not the nearest point ('Dykstra')."""
import numpy as np
from scipy.optimize import minimize
from src.shared.python.motion_matching.dynamics_filter import project_inside, _hull_edges

# A foot-like quadrilateral support hull with an obtuse corner near (0.30, 0.10).
hull = np.array([[0.0, 0.0], [0.30, 0.0], [0.34, 0.10], [0.0, 0.12]])
normals, offsets = _hull_edges(hull)
def true_nearest(p):
    cons = [{"type": "ineq", "fun": lambda x, n=n, o=o: o - n @ x} for n, o in zip(normals, offsets)]
    return minimize(lambda x: np.sum((x - p) ** 2), hull.mean(axis=0), constraints=cons,
                    options={"ftol": 1e-15, "maxiter": 500}).x
rng = np.random.default_rng(0)
worst = (0.0, None)
for _ in range(400):
    p = hull.mean(axis=0) + rng.normal(scale=0.4, size=2)
    a = project_inside(p, hull); b = true_nearest(p)
    feasible = (normals @ a - offsets).max() <= 1e-9
    excess = np.linalg.norm(a - p) - np.linalg.norm(b - p)
    if excess > worst[0]:
        worst = (excess, (p, a, b, feasible))
excess, (p, a, b, feasible) = worst
print("point:", p.round(4))
print("project_inside ->", a.round(5), "| distance", round(float(np.linalg.norm(a - p)), 5), "| feasible:", feasible)
print("true nearest   ->", b.round(5), "| distance", round(float(np.linalg.norm(b - p)), 5))
print("project_inside result is", round(float(np.linalg.norm(a - b)) * 1000, 2), "mm away from the nearest point")
print("--- modest excursions past the (0.30, 0.00) corner")
for d in ([0.05, -0.03], [0.03, -0.05], [0.08, -0.02]):
    p = np.array([0.30, 0.0]) + d
    a = project_inside(p, hull); b = true_nearest(p)
    print("p =", p.round(3), "| project_inside", a.round(4), "| nearest", b.round(4),
          "| off by", round(float(np.linalg.norm(a - b)) * 1000, 2), "mm")
```

Output:

```text
point: [ 1.1167 -0.6195]
project_inside -> [0.19904 0.     ] | distance 1.10715 | feasible: True
true nearest   -> [ 0.3 -0. ] | distance 1.02503
project_inside result is 100.96 mm away from the nearest point
--- modest excursions past the (0.30, 0.00) corner
p = [ 0.35 -0.03] | project_inside [0.2966 0.    ] | nearest [ 0.3 -0. ] | off by 3.45 mm
p = [ 0.33 -0.05] | project_inside [0.3041 0.0103] | nearest [ 0.3 -0. ] | off by 11.14 mm
p = [ 0.38 -0.02] | project_inside [0.3041 0.0103] | nearest [0.3041 0.0103] | off by 0.0 mm
```

## Why It Is Wrong

Dykstra's algorithm keeps a correction vector per set so that the limit is the Euclidean projection onto the intersection. Plain successive projection converges to some point of the intersection, generally not the nearest. For a point beyond a vertex the nearest point is the vertex itself; the greedy scheme lands on an adjacent edge away from it.

## Impact

The caller uses the result as the zero-moment-point target when the measured point leaves the support polygon. A target that is 3 to 11 mm further than necessary for a modest excursion past a corner (100 mm in the worst sampled case) asks the cart-table step for a larger centre-of-mass shift than the minimum. The result is still feasible, which is why this is Low.

## Fix Specification

1. Replace the loop with an exact projection onto a convex polygon: if the point is inside the shrunk hull, return it; otherwise project onto each edge segment of the shrunk polygon (clamping the edge parameter to `[0, 1]`) and return the closest of those projections. Build the shrunk polygon's vertices by intersecting adjacent offset half-planes.
2. Keep the existing centroid fallback when the margin empties the hull.
3. Correct the docstring to describe the method actually used.
4. Do **not** just rename the docstring to "a feasible point" unless the owner of `pipeline/dynamics.py` confirms the nearest point is not required.

## Tests to Add

- Property test: for random points around random convex quadrilaterals, the result is feasible and its distance to the input equals that of a `scipy.optimize.minimize` reference within 1e-8.
- A fixed case: hull `[[0,0],[0.30,0],[0.34,0.10],[0,0.12]]`, point `(0.33, −0.05)`, expected `(0.30, 0.0)`.

## Acceptance Criteria

- [ ] `repro_J_project_inside.py` reports 0.0 mm for every case.
- [ ] Docstring and behaviour agree.

## Size and Dependencies

S. The caller is in another auditor's slice (`pipeline/`); behaviour there changes slightly.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
