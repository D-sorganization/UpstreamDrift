# UD-O-12: Report Real Cable Tension and Give the Mass–Spring Models Consistent Units

| Field                    | Value                                                                                        |
| ------------------------ | -------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-O-12`                                                                                    |
| Severity                 | Medium                                                                                       |
| Category                 | units                                                                                        |
| Auditor Confidence       | Confirmed-Reproduced                                                                         |
| Independent Verification | Not independently re-verified                                                                |
| Domain                   | [UD-O](../domains/UD-O.md) — Robotics, Control, Learning, Neural Motion and Research Modules |
| Suggested Issue Template | Physics                                                                                      |
| Suggested Labels         | `physics`, `needs-triage`                                                                    |
| Size                     | M                                                                                            |
| Suggested Assignee       | Low-level agent                                                                              |
| Wave                     | 2                                                                                            |
| Depends On               | `UD-O-08`                                                                                    |
| Related                  | None                                                                                         |
| Shares Files With        | `UD-O-08`                                                                                    |
| Owner Decision Needed    | No                                                                                           |
| Prior Coverage           | none                                                                                         |
| Baseline Commit          | `06eb3654b6e3`                                                                               |

## Locations

- `src/research/deformable/objects.py` (lines 517-527, 523-527, 536, 594, 796)

## Problem

`Cable.get_tension()` returns the mean magnitude of the _net_ nodal force. In a uniformly stretched cable the
net force on every interior node is zero, so the value is `2T/N` (only the two end nodes contribute) and tends
to zero as the mesh is refined. Separately, Young's modulus (Pa) is used directly as a spring stiffness, node
mass is `density × length / n` (kg/m² if density is kg/m³), and cloth node mass is the constant
`density × 0.01` regardless of cloth size or resolution.

## Evidence

`objects.py:523-527`:

```python
        forces = self.compute_internal_forces()
        ...
        return float(np.mean(np.sqrt(np.einsum("ij,ij->i", forces, forces))))
```

`objects.py:536`: `k_stretch = self._material.youngs_modulus`;
`objects.py:594`: `node_mass = self._material.density * self._total_rest_length / self.n_nodes`;
`objects.py:796`: `node_mass = self._material.density * 0.01  # Assume thin cloth`.

Reproduction `../evidence/UD-O/cable_repro.py.txt` (straight cable stretched 1 %, E = 1e6, so under the module's own
convention the uniform tension is `E·strain = 10000`):

```
(b) n=  5 nodes: get_tension()=4000.000 ; true uniform tension E*strain = 10000.0
(b) n= 11 nodes: get_tension()=1818.182 ; true uniform tension E*strain = 10000.0
(b) n=101 nodes: get_tension()=198.020 ; true uniform tension E*strain = 10000.0
```

(`2·10000/5 = 4000`, `2·10000/11 = 1818.18`, `2·10000/101 = 198.02`.)

## Why It Is Wrong

Tension is the internal axial force in a segment: `T_j = (E A / l₀_j)(l_j − l₀_j)` (Hooke's law for a bar),
independent of discretisation. `E` alone is a pressure; the axial stiffness of a segment is `E A / l₀` (N/m).
Lumped node mass for a cable is `ρ A L / n` (kg) and for a cloth `ρ h · area / n_nodes`.

## Impact

`get_tension()` under-reports by a factor `N/2` (50× for 101 nodes). Dynamics are in arbitrary units: the wave
speed `sqrt(k/m)` of the simulated cable is not that of the declared material, and cloth behaviour changes
when the mesh is refined.

## Fix Specification

1. `Cable.get_tension()` → return `float(np.mean(T_seg))` where
   `T_seg = self._spring_stiffness * (l − l₀)` clipped at 0 for slack segments (a cable cannot carry
   compression); add `get_segment_tensions() -> ndarray` and `get_max_tension()`.
2. Add `cross_section_area: float | None` (m²) to the material/cable config. If provided:
   `k_seg = E·A / l₀_seg` (N/m) and `node_mass = ρ·A·L₀ / n_nodes` (kg, ρ in kg/m³). If not provided, keep the
   present numbers but rename the internal quantities (`axial_stiffness_n`, `linear_density_kg_per_m`) and
   state in the docstring that `youngs_modulus` is then interpreted as `E·A` in newtons and `density` as kg/m;
   log this once at WARNING.
3. Cloth: replace `density * 0.01` with `density * thickness * total_area / n_nodes`; add `thickness` (m) to
   the config with no silent default (raise `ValueError` if missing), or accept `areal_density` (kg/m²).
4. Add a CFL-style guard to the explicit integrators: warn when `dt > 2 / sqrt(k_max / m_node)` (explicit
   Euler/symplectic stability bound for a mass–spring chain is `dt < 2/ω_max`).
5. Update docstrings with units for every material field.

## Tests to Add

`tests/research/test_cable_tension_units.py`:

- `test_uniform_tension_independent_of_mesh`: n ∈ {5, 11, 101}, 1 % strain → `get_tension()` equals
  `E·A·0.01` within 1e-9 relative.
- `test_slack_cable_has_zero_tension`.
- `test_node_mass_sums_to_total_mass`: `Σ m_i = ρ A L₀` (cable) and `ρ h A_total` (cloth) for two resolutions.
- `test_longitudinal_wave_speed`: small axial perturbation travels at `sqrt(E/ρ)` ± 5 % (n = 200).

## Acceptance Criteria

- [ ] `cable_repro.py` (b) prints the same tension for all three resolutions.
- [ ] Every material attribute has a documented SI unit; no `* 0.01` magic mass remains.

## Size and Dependencies

M. After UD-O-08 (same file).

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
