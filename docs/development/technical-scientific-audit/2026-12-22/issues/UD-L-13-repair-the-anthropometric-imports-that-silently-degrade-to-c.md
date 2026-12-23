# UD-L-13: Repair the Anthropometric Imports That Silently Degrade to Cylinder and Hard-Coded Fallbacks

| Field                    | Value                                                                                                     |
| ------------------------ | --------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-L-13`                                                                                                 |
| Severity                 | Medium                                                                                                    |
| Category                 | implementation-bug                                                                                        |
| Auditor Confidence       | Confirmed-Reproduced                                                                                      |
| Independent Verification | Not independently re-verified                                                                             |
| Domain                   | [UD-L](../domains/UD-L.md) — Model Generation, Humanoid Builder, Grip/Hand Contact, Club Data and Fitting |
| Suggested Issue Template | Bug                                                                                                       |
| Suggested Labels         | `bug`, `needs-triage`                                                                                     |
| Size                     | S                                                                                                         |
| Suggested Assignee       | Low-level agent                                                                                           |
| Wave                     | 2                                                                                                         |
| Depends On               | `UD-L-14`                                                                                                 |
| Related                  | `UD-L-01`                                                                                                 |
| Shares Files With        | `UD-L-01`, `UD-L-08`                                                                                      |
| Owner Decision Needed    | No                                                                                                        |
| Prior Coverage           | none                                                                                                      |
| Baseline Commit          | `06eb3654b6e3`                                                                                            |

## Locations

- `src/shared/python/model_generation/builders/parametric_builder.py`
- `src/shared/python/model_generation/inertia/calculator.py` (lines 361-364, 361-386)

## Problem

Both call sites import `src.shared.python.model_generation.humanoid.anthropometry`, a module that does not exist
(`model_generation/humanoid/` contains only `__init__.py`, which re-exports the functions from
`humanoid_character_builder.core.anthropometry`). The `ImportError` is caught, so:

- `InertiaMode.ANTHROPOMETRIC` always returns a uniform cylinder of radius `0.1·L`, labelled `PRIMITIVE`.
- `ParametricBuilder` always uses its hard-coded fallback ratios; `gender_factor` is inert (UD-L-01).

## Evidence

`calculator.py:361-364` and `:380-386`:

```python
        try:
            from src.shared.python.model_generation.humanoid.anthropometry import (
                estimate_segment_inertia_from_gyration,
            )
        ...
        except ImportError:
            logger.warning(
                "Anthropometry data not available, falling back to primitive"
            )
            return self._compute_primitive(
                Geometry.cylinder(length * 0.1, length), mass, dimensions
            )
```

Reproduction (`../evidence/UD-L/anthro_mode.py.txt`, first half):

```python
c = InertiaCalculator()
r = c.compute("thigh", mass=10.0, mode=InertiaMode.ANTHROPOMETRIC, dimensions={"length": 0.43})
print(r.mode, r.source, r.ixx, r.iyy, r.izz)
print(estimate_segment_inertia_from_gyration("thigh", 10.0, 0.43, 0.5))
```

Actual output:

```text
WARNING ... Anthropometry data not available, falling back to primitive
ANTHROPOMETRIC thigh -> InertiaMode.PRIMITIVE primitive:cylinder 0.1587, 0.1587, 0.009245
de Leva gyration (direct): ixx 0.2252, iyy 0.2220, izz 0.0447
```

## Why It Is Wrong

The requested mode is never executed; the substitute differs by −30 % transverse and −79 % longitudinal for a thigh.
A missing optional dependency is a legitimate reason to fall back; a wrong import path inside the same repository is
not, and the broad `except ImportError` hides it.

## Impact

Every caller asking for anthropometric inertia gets a cylinder; every `ParametricBuilder` humanoid ignores sex.

## Fix Specification

1. Import from the package: `from src.shared.python.model_generation.humanoid import
estimate_segment_inertia_from_gyration` (and `get_segment_length_ratio`, `get_segment_mass_ratio` in
   `parametric_builder.py`).
2. Remove both `except ImportError` fallbacks (the package is in-repo); let an import failure propagate.
3. **Do this only together with UD-L-14**: enabling the path as-is would switch callers to de Leva radii applied
   to the wrong lengths and axes.
4. Do NOT keep the cylinder fallback under a different exception type.

## Tests to Add

`tests/unit/tools/model_generation/test_anthropometric_mode.py`: `compute("thigh", mode=ANTHROPOMETRIC, …)` returns
`mode == ANTHROPOMETRIC` and the de Leva values (after UD-L-14) within 1e-9; a static test that every
`from src.shared.python… import` inside `model_generation` resolves (`importlib.import_module` over the names found
by `ast`).

## Acceptance Criteria

- [ ] `InertiaMode.ANTHROPOMETRIC` returns a result with `mode == ANTHROPOMETRIC`.
- [ ] `ParametricBuilder` thigh mass differs between `gender_factor` 0 and 1.
- [ ] No `except ImportError` guards an in-repository import in these two files.

## Size and Dependencies

S (<80 lines). Must land with or after UD-L-14; unblocks UD-L-01 step 2.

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
