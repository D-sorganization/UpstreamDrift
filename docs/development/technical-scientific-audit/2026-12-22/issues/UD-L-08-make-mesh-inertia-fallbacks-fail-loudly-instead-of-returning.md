# UD-L-08: Make Mesh-Inertia Fallbacks Fail Loudly Instead of Returning Fabricated or Dimensionally Wrong Values

| Field                    | Value                                                                                                     |
| ------------------------ | --------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-L-08`                                                                                                 |
| Severity                 | Medium                                                                                                    |
| Category                 | units                                                                                                     |
| Auditor Confidence       | Confirmed-Reproduced                                                                                      |
| Independent Verification | Confirmed by independent verifier                                                                         |
| Domain                   | [UD-L](../domains/UD-L.md) — Model Generation, Humanoid Builder, Grip/Hand Contact, Club Data and Fitting |
| Suggested Issue Template | Physics                                                                                                   |
| Suggested Labels         | `physics`, `needs-triage`                                                                                 |
| Size                     | M                                                                                                         |
| Suggested Assignee       | Low-level agent                                                                                           |
| Wave                     | 2                                                                                                         |
| Depends On               | None                                                                                                      |
| Related                  | `UD-L-05`                                                                                                 |
| Shares Files With        | `UD-L-13`                                                                                                 |
| Owner Decision Needed    | No                                                                                                        |
| Prior Coverage           | none                                                                                                      |
| Baseline Commit          | `06eb3654b6e3`                                                                                            |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Ran the calculator on real `trimesh` meshes of a forearm-sized cylinder. The closed 1.2 kg mesh is right (0.00724 kg·m²). Removing six faces gives 1.70 kg·m², about 235 times too large, still labelled as a normal mesh result. A missing or corrupt file returns mass 1.0 kg and inertia 0.1. A millimetre mesh with `mesh_scale` 0.001 gives 7237 kg·m², a factor of 10⁶. **Correction:** the result also carries `is_watertight` (`False` or `None`), so a careful caller has more than a log line. **Severity lowered:** I found no production caller. `ParametricBuilder` creates an instance and never uses it, and the URDF generators use a different class (`MeshInertiaCalculator`) that repairs and validates meshes. The defect affects direct users of the public library API.

## Locations

- `src/shared/python/model_generation/inertia/calculator.py` (lines 232-236, 259-262, 321-331)

## Problem

`InertiaCalculator`'s mesh modes return a result object labelled as a mesh computation in four situations where no
valid mesh computation happened:

1. Mesh cannot be loaded, or `trimesh` is not installed → `mass = 1.0 kg`, `I = diag(0.1) kg·m²`, with
   `mode = MESH_*` and `source = <mesh path>`.
2. Non-watertight mesh with a specified mass → the unit-density inertia (m⁵) is scaled by
   `mass / (trace(I)/3)`, i.e. a quantity in m⁵ is treated as a mass.
3. Non-watertight mesh in uniform-density mode → inertia scaled by density but mass silently set to 1.0 kg.
4. `Geometry.mesh_scale` (e.g. `0.001` for millimetre meshes) is never applied.

`InertiaResult.create_default` similarly returns `I = 0.1·m` (radius of gyration 0.316 m whatever the body size).

## Evidence

`calculator.py:321-331`:

```python
        if mode == InertiaMode.MESH_SPECIFIED_MASS and mass is not None:
            if volume and volume > 0:
                return raw_inertia * (mass / volume), mass
            raw_mass = float(np.trace(raw_inertia) / 3.0)
            return (
                (raw_inertia * (mass / raw_mass), mass)
                if raw_mass > 0
                else (raw_inertia, mass)
            )
        final_mass = volume * density if volume else mass or 1.0
        return raw_inertia * density, final_mass
```

`calculator.py:259-262` (scale ignored):

```python
    def _resolve_mesh_path(self, source: Any) -> Path:
        """Resolve source to a mesh file path."""
        if isinstance(source, Geometry) and source.mesh_filename:
            return Path(source.mesh_filename)
```

Reproduction (`../evidence/UD-L/anthro_mode.py.txt`, second half):

```python
import numpy as np
from src.shared.python.model_generation.inertia.calculator import InertiaCalculator
from src.shared.python.model_generation.inertia.result import InertiaMode
c = InertiaCalculator()
raw = np.diag([2.0e-5, 2.0e-5, 4.0e-6])   # m^5: unit-density inertia of a forearm-sized mesh
print(c._compute_scaled_inertia(raw, None, 1.2, 1050.0, InertiaMode.MESH_SPECIFIED_MASS))
print(c._compute_scaled_inertia(raw, None, None, 1050.0, InertiaMode.MESH_UNIFORM_DENSITY))
print(c._create_default_inertia_result(None, InertiaMode.MESH_UNIFORM_DENSITY, "missing.stl"))
```

Actual output:

```text
non-watertight, mass=1.2 kg     -> diag(1.636, 1.636, 0.327) kg·m^2, mass 1.2
non-watertight, uniform density -> diag(0.021, 0.021, 0.0042) kg·m^2, mass 1.0
load failure default            -> InertiaResult(ixx=0.1, iyy=0.1, izz=0.1, mass=1.0, mode=MESH_UNIFORM_DENSITY, source='missing.stl')
```

A 1.2 kg forearm-sized body is assigned 1.6 kg·m² (radius of gyration 1.17 m; a real forearm is ≈ 0.007 kg·m²).

## Why It Is Wrong

Unit-density inertia has dimension m⁵; the only consistent scalings are `ρ·I_unit` (with `m = ρV`) or
`(m/V)·I_unit`. `trace(I_unit)/3` is not a volume or a mass. If the volume is unavailable the inertia is not
computable from mass alone. Returning a constant labelled as a mesh result is fabricated data presented as
computed. With a `0.001` scale ignored, volume is off by 10⁹ and inertia by 10¹⁵ (10⁶ at fixed mass).

## Impact

Any model built with mesh-based inertia where the mesh is missing, non-watertight, or authored in millimetres gets
physically meaningless mass properties, marked as mesh-derived. Only a log warning distinguishes them.

## Fix Specification

1. `_load_mesh` / `_extract_mesh_properties` failure: raise a typed error (`InertiaComputationError(mesh_path,
reason)`) by default. Add an explicit opt-in `on_failure="primitive_bbox"` that returns a result with
   `mode=InertiaMode.PRIMITIVE` (never `MESH_*`), computed from the collision/visual bounding box, and
   `source="fallback:bbox:<path>"`.
2. Non-watertight mesh: if `volume` is missing or non-positive, attempt repair (`trimesh.repair.fill_holes`,
   then convex hull as a labelled approximation `source="convex_hull:<path>"`); otherwise raise. Delete the
   `trace/3` branch and the `mass or 1.0` default.
3. Apply `Geometry.mesh_scale` (`mesh.apply_scale(scale)`; require uniform or per-axis positive scale) before
   computing properties; include the scale in the cache key.
4. For `trimesh.Scene` inputs use the scene-graph-aware flattening (`scene.to_geometry()` / `dump(concatenate=True)`)
   so node transforms are respected (by reading: `concatenate(list(loaded.geometry.values()))` at `:283` ignores
   them).
5. `InertiaResult.create_default`: remove, or require characteristic dimensions and return a labelled primitive.
   Update its callers.
6. Do NOT replace the error by a smaller default; do NOT silence the watertightness warning.

## Tests to Add

`tests/unit/tools/model_generation/test_mesh_inertia_fallbacks.py`:

- `test_missing_mesh_raises`; `test_missing_trimesh_raises` (patch import).
- `test_non_watertight_without_volume_raises_or_labels_hull` (`pytest.importorskip("trimesh")`, open box mesh).
- `test_mesh_scale_applied`: unit cube with scale 0.001 and density 1000 → mass 1e-6 kg, `I = m·s²/6` with
  `s = 0.001` (1e-9 relative).
- `test_no_result_labelled_mesh_without_mesh`: any fallback result has `mode != MESH_*`.

## Acceptance Criteria

- [ ] No code path returns `mass = 1.0` / `I = 0.1` without the caller having asked for a fallback.
- [ ] `_compute_scaled_inertia` contains no expression mixing m⁵ with kg.
- [ ] A millimetre mesh with `scale="0.001 0.001 0.001"` yields SI mass properties.

## Size and Dependencies

M (≈250 lines). Independent; coordinate the error type with UD-L-05 (parser) so both use the same exception family.

## Reproduction Scripts

- [`anthro_mode.py.txt`](../evidence/UD-L/anthro_mode.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
