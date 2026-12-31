# UD-M-02: Replace the Angle-of-Repose "Real Path" That Returns a Hard-Coded 30 Degrees

| Field                    | Value                                                                                              |
| ------------------------ | -------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-M-02`                                                                                          |
| Severity                 | Medium                                                                                             |
| Category                 | validation-gap                                                                                     |
| Auditor Confidence       | Confirmed-Reproduced                                                                               |
| Independent Verification | Confirmed by independent verifier                                                                  |
| Domain                   | [UD-M](../domains/UD-M.md) — BunkerShot3D: Granular/Sand–Club–Ball Simulation and Its V&V          |
| Suggested Issue Template | Bug                                                                                                |
| Suggested Labels         | `bug`, `needs-triage`                                                                              |
| Size                     | S                                                                                                  |
| Suggested Assignee       | Low-level agent                                                                                    |
| Wave                     | 2                                                                                                  |
| Depends On               | None                                                                                               |
| Related                  | None                                                                                               |
| Shares Files With        | None                                                                                               |
| Owner Decision Needed    | No                                                                                                 |
| Prior Coverage           | None. Issue #7999 fixed the same failure mode in `drained_shear_cell.py`; this sibling was missed. |
| Baseline Commit          | `06eb3654b6e3`                                                                                     |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Confirmed with MuJoCo 4.2.0 and with 3.17.0, inside the repository's pinned range (`>=3.6,<4`). The repository test's own parameters return exactly 30.0°, and sliding friction of 0.15 and 0.85 both return 30.0°, so the result does not depend on friction. A synthetic cone built at 32° and passed to the unmodified estimator returned 59.3°, close to 90° − 32°, which confirms that the angle is measured from the vertical. Rated Medium rather than High because the only non-test caller in `src` is the calibration routine, and its sensitivity check rejects a flat response instead of accepting a false fit. The experiment is still exported publicly with this backend as the default, so a direct caller gets a meaningless angle.

## Locations

- `docs/bunkershot3d/calibration.md` (lines 12-17)
- `src/bunkershot3d/backends/packing.py`
- `src/bunkershot3d/calibration/angle_of_repose.py` (lines 1-6, 167-177, 180-185, 20-130, 72-74, 86-87)
- `src/bunkershot3d/calibration/drained_shear_cell.py`
- `tests/bunkershot3d/test_angle_of_repose_calibration.py` (lines 127-138, 135-138)

## Problem

`_mujoco_angle_of_repose` is documented as the "Real path: MuJoCo cylindrical hopper simulation (settle +
measure pile half-angle)". It never forms a pile and returns the literal `30.0` for every friction
coefficient. `compute_angle_of_repose(..., backend="mujoco")` therefore returns 30.0 as "a single
angle-of-repose measurement", and `AngleOfReposeExperiment.calibrate()` returns the first grid point as a
calibrated friction. The one test of this path cannot fail.

## Evidence

Four silent fallbacks and a clip (`angle_of_repose.py:86-87, 95-96, 124-130`):

```python
    if not grain_positions:
        return 30.0
    ...
    if z_max <= z_min + r:
        return 30.0
    ...
    if not valid.any():
        return 30.0
    slopes = np.abs(dr[valid] / dz[valid])
    median_slope = float(np.median(slopes))
    angle_deg = float(np.degrees(np.arctan(median_slope)))
    return float(np.clip(angle_deg, 5.0, 70.0))
```

The "hopper" is a solid cylinder geom that the grains are spawned inside (`angle_of_repose.py:72-74`):

```python
        f'<geom type="cylinder" size="{cyl_radius} {cyl_height / 2}" '
        f'pos="0 0 {cyl_height / 2}" rgba="0.7 0.7 0.9 0.3" '
        'contype="1" conaffinity="1"/>' + grains_xml + "</worldbody></mujoco>"
```

The only test (`test_angle_of_repose_calibration.py:135-138`):

```python
        angle = _mujoco_angle_of_repose(friction=0.5, n_grains=80, settle_steps=1500)
        assert 5.0 <= angle <= 50.0, (
            f"Angle {angle:.1f} out of physical range [5, 50] deg"
        )
```

Run on its own (`../evidence/UD-M/check_repose_test_case.py.txt`), that exact call prints
`test case n_grains=80, settle_steps=1500 -> 30.0`: the test passes on the fallback constant.

Reproduction (`../evidence/UD-M/repro_repose.py.txt`; the repository function runs unmodified, `mujoco.mj_step` is wrapped in
the script's process only to keep a handle on the final state):

```python
for mu in [0.1, 0.5, 0.9]:
    ang = aor._mujoco_angle_of_repose(mu)
    m, d = held["m"], held["d"]          # model/data captured from the function's own mj_step calls
    pos = d.xpos[1:]; rad = np.hypot(pos[:, 0], pos[:, 1])
    print(f"friction={mu:.2f}  returned = {ang:.3f} deg  mock = {aor._mock_angle_of_repose(mu):.1f} ...")
```

```text
friction=0.10  returned = 30.000 deg  mock = 22.4  (2.9s)
   grains=200  all finite=True  z range=[-0.0000, 0.0050] m  radius range=[0.001, 0.834] m  grains still within r<0.10: 179  |z - r|<1mm (resting on plane): 21  warnings=0
   geom types (0=plane,5=cylinder,2=sphere): [0, 5, 2]  -> the 'hopper' is one SOLID cylinder geom of radius 0.10 m
friction=0.50  returned = 30.000 deg  mock = 32.0  (4.0s)
   grains=200  all finite=True  z range=[-0.0000, 0.0049] m  radius range=[0.003, 0.786] m  grains still within r<0.10: 179  |z - r|<1mm (resting on plane): 21  warnings=0
friction=0.90  returned = 30.000 deg  mock = 41.6  (4.0s)
   grains=200  all finite=True  z range=[-0.0001, 0.0047] m  radius range=[0.004, 0.922] m  grains still within r<0.10: 179  |z - r|<1mm (resting on plane): 21  warnings=0
```

Every grain centre ends within 5 mm of the floor (one grain radius), so `z_max <= z_min + r` and the
second fallback fires. The public entry points (`../evidence/UD-M/repro_repose_consumers.py.txt`):

```python
exp = AngleOfReposeExperiment(backend="mpm")          # the non-mock "real path"
try:
    print("check_sensitivity:", CalibrationOptimizer(exp).check_sensitivity())
except Exception as exc:
    print("check_sensitivity raised", type(exc).__name__, "-", str(exc)[:110])
print("compute_angle_of_repose(0.2, backend='mujoco') =", compute_angle_of_repose(0.2, backend="mujoco"))
print("AngleOfReposeExperiment('mpm').calibrate() =", exp.calibrate(), f"({time.time()-t:.0f}s)")
```

```text
check_sensitivity raised InertParameterError - AngleOfReposeExperiment objective is flat in ['friction_coefficient']; optimising over it would return optimis
compute_angle_of_repose(0.2, backend='mujoco') = 30.0
AngleOfReposeExperiment('mpm').calibrate() = {'friction_coefficient': 0.1} (49s)
```

## Why It Is Wrong

Five independent defects, any one of which invalidates the number:

1. A MuJoCo `cylinder` geom is a solid, not a tube. Grains spawned inside it are expelled by penetration
   recovery; 179 of 200 end inside the cylinder's footprint with centres at or below one grain radius, and
   the rest scatter up to 0.9 m from the axis.
2. All grains are placed in one layer: `layer_capacity = int(π (0.10/0.01)²) = 314 > 200`
   (`angle_of_repose.py:37`), and the "20 attempts" loop appends and breaks on the first attempt with no
   overlap test (`:47-60`), so 200 spheres of 10 mm diameter start at random radii in one plane,
   interpenetrating each other and the solid cylinder.
3. Nothing is poured or lifted. The cylinder is static for all 3000 steps.
4. The estimator takes `arctan(|dr/dz|)` (`:127-129`; the two-bin fallback at `:116` uses
   `arctan2(max_r, pile_height)`), the angle from the **vertical**. A cone with repose angle θ has
   `dz/dr = tan θ`, so this returns `90° − θ`, yet it is compared with `target_angle = 32.0` (`:158`).
5. Every failure returns a plausible constant instead of raising — the pattern issue #7999 removed from
   the shear cell ("a caller asking for a real calibration silently received fabricated data",
   `drained_shear_cell.py:6-7`).

Refutation attempted: `calibrate_all.calibrate_backend(..., use_mock=False)` is protected, because
`CalibrationOptimizer.check_sensitivity` raises `InertParameterError` on the flat objective. The direct
entry points `compute_angle_of_repose` and `AngleOfReposeExperiment.calibrate()` are not protected.

## Impact

Any caller of the public `compute_angle_of_repose` with `backend="mpm"` (the default) or `"mujoco"` gets
30.0 regardless of input. `calibrate()` reports `friction_coefficient = 0.1` — the first of nine grid
points, all tied at residual 2.0. The test module docstring advertises "a real MuJoCo hopper experiment
path" (`test_angle_of_repose_calibration.py:7-8`), and `docs/bunkershot3d/calibration.md:12-17` calls it
"The physical calibration path" that "computes the macroscopic pile half-angle". The grain diameter is also 10 mm, 25× the 0.4 mm sand
in `calibration/configs/canonical.yaml`.

A related dead end, by reading: `calibrate_all.main` defaults to the real backends
(`DEFAULT_BACKENDS = ("chrono", "mpm", "liggghts")`, `calibrate_all.py:32`) with `use_mock=False`
(`:60`). For `mpm` the flat objective raises `InertParameterError`; for `chrono` and `liggghts` the
`AngleOfReposeExperiment` constructor already raises `BackendNotImplementedError`, and
`DrainedShearCellExperiment` would raise it for every non-mock backend. So no real-backend calibration file
can be produced today. That is a correct refusal, and it means the package has no working angle-of-repose
prediction on any tier (see UD-M-03).

## Fix Specification

1. Replace the four `return 30.0` statements and the `np.clip` with
   `raise CalibrationError("<specific reason>")` (import from `..solvers.exceptions`).
2. Until a physically meaningful apparatus exists, make the non-mock path raise
   `BackendNotImplementedError`, mirroring `DrainedShearCellExperiment.__init__`
   (`drained_shear_cell.py`), and change `AngleOfReposeExperiment.__init__` so only `backend="mock"` or
   `use_mock=True` constructs.
3. If the MuJoCo path is rebuilt instead: (a) build the container from wall geoms (a ring of thin boxes,
   or a mesh tube) and lift it kinematically after settling; (b) place grains on a lattice with spacing
   ≥ 2.05 r over as many layers as needed (`backends/packing.py::lattice_positions` already exists);
   (c) fit the flank as `z` against `r` by least squares and report `degrees(arctan(|dz/dr|))`;
   (d) require the fitted flank to span ≥ 5 grain diameters in height and raise otherwise;
   (e) take the RNG from `bunkershot3d.provenance.rng`, not `default_rng(seed=42)`.
4. Remove `AngleOfReposeExperiment.calibrate()`'s tie-breaking-by-order: raise when the best residual is
   not strictly below every other grid point.
5. Rewrite `docs/bunkershot3d/calibration.md:12-17` and the module docstring (`angle_of_repose.py:1-6`) to
   say that no physical angle-of-repose path is implemented (option 2), or to describe the new apparatus
   (option 3).

## Tests to Add

- `test_real_path_refuses_until_implemented`: `AngleOfReposeExperiment(backend="mujoco")` raises
  `BackendNotImplementedError` (if option 2), or
- `test_repose_angle_responds_to_friction` (if option 3, `slow`): angles at friction 0.2 and 0.8 differ by
  at least 5° and increase with friction; `test_no_constant_fallback`: a degenerate pile raises.
- Delete the `5 ≤ angle ≤ 50` test; it passes on the fabricated constant.

## Acceptance Criteria

- [ ] No code path in `angle_of_repose.py` returns a literal angle.
- [ ] `compute_angle_of_repose(0.2, backend="mujoco")` either raises or returns a value that changes with friction.
- [ ] Neither the module docstring nor `docs/bunkershot3d/calibration.md` calls a non-functional path "real" or "physical".

## Size and Dependencies

S for option 2 (recommended first), L for option 3. Independent.

## Reproduction Scripts

- [`check_repose_test_case.py.txt`](../evidence/UD-M/check_repose_test_case.py.txt)
- [`repro_repose.py.txt`](../evidence/UD-M/repro_repose.py.txt)
- [`repro_repose_consumers.py.txt`](../evidence/UD-M/repro_repose_consumers.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
