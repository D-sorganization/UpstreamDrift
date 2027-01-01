# UD-B-05: Apply the Swing-Plane Inclination to Gravity in the Distributed-Inertia Triple Pendulum

| Field                    | Value                                                                                                    |
| ------------------------ | -------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-B-05`                                                                                                |
| Severity                 | Medium                                                                                                   |
| Category                 | scientific-accuracy                                                                                      |
| Auditor Confidence       | Confirmed-Reproduced                                                                                     |
| Independent Verification | Not independently re-verified                                                                            |
| Domain                   | [UD-B](../domains/UD-B.md) — Dynamics Kernels: Spatial Algebra, Screw Theory, ZTCF/ZVCF, Pendulum Models |
| Suggested Issue Template | Physics                                                                                                  |
| Suggested Labels         | `physics`, `needs-triage`                                                                                |
| Size                     | S                                                                                                        |
| Suggested Assignee       | Low-level agent                                                                                          |
| Wave                     | 2                                                                                                        |
| Depends On               | None                                                                                                     |
| Related                  | None                                                                                                     |
| Shares Files With        | None                                                                                                     |
| Owner Decision Needed    | No                                                                                                       |
| Prior Coverage           | none                                                                                                     |
| Baseline Commit          | `06eb3654b6e3`                                                                                           |

## Locations

- `src/engines/pendulum_models/python/double_pendulum_model/physics/double_pendulum.py` (lines 284-291)
- `src/engines/pendulum_models/python/double_pendulum_model/physics/triple_pendulum.py` (lines 295, 49-51, 67-70)
- `src/engines/pendulum_models/python/double_pendulum_model/ui/pendulum_pyqt_app.py` (lines 492, 511)

## Problem

`TriplePendulumParameters` carries `plane_inclination_deg` (default 35 degrees) and the UI draws the triple pendulum in a plane tilted by that angle, but the dynamics use the full gravitational acceleration. The sibling double pendulum in the same package projects gravity onto the plane. With default parameters the two models that the same application shows side by side run under different effective gravity (9.807 against 8.033 m/s^2), and the triple pendulum's picture does not match its physics.

## Evidence

`triple_pendulum.py:67-70`:

```python
    @property
    def gravity(self) -> float:
        """Return effective gravitational acceleration."""
        return self.gravity_m_s2 if self.gravity_enabled else 0.0
```

`double_pendulum.py:284-291`:

```python
    @property
    def projected_gravity(self) -> float:
        """Compute gravity component projected onto the swing plane."""
        if not self.gravity_enabled:
            return 0.0
        if not self.constrained_to_plane:
            return self.gravity_m_s2
        return self.gravity_m_s2 * math.cos(self.plane_inclination_rad)
```

UI (`pendulum_pyqt_app.py:511`): `plane_rotation = self._plane_rotation(self.triple_params.plane_inclination_deg)` — the same call as for the double pendulum at line 492.

Output of `../evidence/UD-B/verify_pendulum_eom.py.txt` (which prints the values handed to each kernel while checking the equations):

```text
engines triple (distributed): max|dM|=1.33e-15  max|d bias|=4.26e-14  max|dG|=1.42e-14
   triple default params: g passed to kernel = 9.80665, plane_inclination_deg = 35.0
engines double (distributed): max|dM|=4.44e-16  max|dC|=5.33e-15  max|dG|=7.11e-15   (g_eff=8.03314 = 9.80665*cos(35.0 deg))
```

Refutation attempt: a search of `triple_pendulum.py` for "plane" and "inclin" finds only the field declaration at line 51; nothing reads it.

## Why It Is Wrong

For motion confined to a plane tilted by angle `a` from the vertical (the UI's rotation is about the horizontal x-axis), only the in-plane component `g cos a` does work on the mechanism; the normal component is carried by the planar constraint. `cos(35 deg) = 0.819`, so gravity torques in the triple model are 22 % too large relative to the inclined-plane model the UI shows and relative to the double pendulum, and small-oscillation periods are shorter by a factor `sqrt(0.819) = 0.905`.

## Impact

Comparisons between the double and triple pendulum in this package (same application, same default inclination) mix two gravity levels. Any passive-swing timing or energy read from the triple model is for a vertical plane, not the plane shown.

## Fix Specification

1. In `TriplePendulumParameters` add `constrained_to_plane: bool = True` and `plane_inclination_rad`/`projected_gravity` properties identical to the double pendulum's (factor the shared logic into one helper used by both classes).
2. Pass `self.parameters.projected_gravity` instead of `self.parameters.gravity` at `triple_pendulum.py:295`; keep `gravity` as a deprecated alias that returns `projected_gravity` or remove it after updating callers.
3. Update the potential-energy and any other gravity uses in the same file to the projected value (search for `.gravity` and `gravity_m_s2`).
4. If the owners intend the triple model to be vertical instead, set its default inclination to 0 and stop rotating its drawing; either way the field must not be silently ignored. Record the decision in the calculation reference (`manuals/upstreamdrift`).
5. Regenerate, do not hand-edit, any golden trajectory that changes; do not loosen cross-model comparison tolerances.

## Tests to Add

- `tests/unit/engines/pendulum_models/test_triple_plane_inclination.py::test_default_projected_gravity` — `TriplePendulumParameters.default().projected_gravity == pytest.approx(9.80665 * math.cos(math.radians(35.0)), rel=1e-12)`.
- `::test_gravity_vector_scales_with_cos_inclination` — gravity torque vector at a fixed pose with inclination 35 equals `cos(35 deg)` times the vector with inclination 0, relative 1e-12.
- `::test_double_and_triple_share_effective_gravity` — both default parameter sets report the same `projected_gravity`.

## Acceptance Criteria

- [ ] `plane_inclination_deg` changes the triple pendulum's gravity loading.
- [ ] Double and triple defaults use the same effective gravity.
- [ ] The triple pendulum's rendering plane and dynamics plane agree.

## Size and Dependencies

S (<100 lines). No dependencies.

## Reproduction Scripts

- [`verify_pendulum_eom.py.txt`](../evidence/UD-B/verify_pendulum_eom.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
