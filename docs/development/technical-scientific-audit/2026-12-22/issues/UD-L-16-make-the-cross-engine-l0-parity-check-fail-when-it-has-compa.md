# UD-L-16: Make the Cross-Engine L0 Parity Check Fail When It Has Compared Nothing

| Field                    | Value                                                                                                     |
| ------------------------ | --------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-L-16`                                                                                                 |
| Severity                 | Medium                                                                                                    |
| Category                 | validation-gap                                                                                            |
| Auditor Confidence       | Confirmed-Reproduced                                                                                      |
| Independent Verification | Not independently re-verified                                                                             |
| Domain                   | [UD-L](../domains/UD-L.md) — Model Generation, Humanoid Builder, Grip/Hand Contact, Club Data and Fitting |
| Suggested Issue Template | Bug                                                                                                       |
| Suggested Labels         | `bug`, `needs-triage`                                                                                     |
| Size                     | M                                                                                                         |
| Suggested Assignee       | Low-level agent                                                                                           |
| Wave                     | 2                                                                                                         |
| Depends On               | None                                                                                                      |
| Related                  | None                                                                                                      |
| Shares Files With        | None                                                                                                      |
| Owner Decision Needed    | No                                                                                                        |
| Prior Coverage           | none                                                                                                      |
| Baseline Commit          | `06eb3654b6e3`                                                                                            |

## Locations

- `src/shared/python/humanoid_character_builder/spec_export.py` (lines 274-288, 287, 341-342)
- `src/shared/python/humanoid_character_builder/spec_params.py` (lines 244-249, 318)

## Problem

`verify_cross_engine_l0_parity` is described as verifying "L0 export parity across MuJoCo, Drake/URDF, OpenSim,
and Pinocchio". Three weaknesses let it pass without evidence:

1. `_verify_pinocchio` wraps the whole Pinocchio comparison in `except (ImportError, ModuleNotFoundError,
TypeError): pass`. A `TypeError` raised while _building_ the Pinocchio model (a real export defect) is swallowed
   and the function returns normally.
2. The MJCF, URDF and OpenSim frame-error figures are `max(errors) if errors else 0.0` over frames filtered by
   name membership. If no name matches (renamed frames, changed metadata keys), the reported error is `0.0`.
3. Only total mass and frame/body **origins** at `q = 0` are compared — no per-body mass, COM, inertia tensor,
   joint axis or frame orientation — so the check cannot detect the class of defects in UD-L-03…06.

## Evidence

`spec_export.py:341-342`:

```python
    except (ImportError, ModuleNotFoundError, TypeError):
        pass
```

`spec_params.py:244-249`:

```python
    mjcf_frame_errors = [
        float(np.linalg.norm(spec_frame_origins[fname] - mjcf_site_origins[sname]))
        for fname, sname in frame_sites.items()
        if fname in spec_frame_origins and sname in mjcf_site_origins
    ]
    mjcf_max_frame_err = max(mjcf_frame_errors) if mjcf_frame_errors else 0.0
```

(same pattern at `spec_params.py:318` and `spec_export.py:287`).

Reproduction (`../evidence/UD-L/verify_swallow.py.txt`):

```python
from src.shared.python.humanoid_character_builder import spec_export as se
import src.engines.physics_engines.pinocchio.python.native_model as nm
class Broken:
    def __init__(self, doc): raise TypeError("simulated: builder rejected the document")
nm.FullBodyPinocchioModel = Broken
n = se._verify_pinocchio({"joints": []}, {"pelvis": np.zeros(3)}, 75.0, mass_tol_kg=1e-6, frame_tol_m=1e-6)
print("_verify_pinocchio returned", n)
```

Actual output:

```text
_verify_pinocchio returned 0 -> no exception although the Pinocchio model could not even be built
```

## Why It Is Wrong

A verification that reports success when the comparison set is empty, or when the engine under test failed to
build, is a gate that cannot fail in exactly the situations it exists for. "Not installed" is a legitimate skip, but
it must be reported as a skip, not folded into a pass.

## Impact

The character-builder tool (`src/tools/character_builder/core.py:215`) can show a parity result of 0.0 m / pass for
an export that was never compared. Cross-engine consistency of the primary golfer model rests on this check.

## Fix Specification

1. `_verify_pinocchio`: catch only `ImportError` around `import pinocchio`; return a status object
   `{"status": "skipped", "reason": "pinocchio not installed"}`; let every other exception propagate. Remove the
   mock-detection branch from production code (tests should patch explicitly).
2. In `_verify_mjcf`, `_verify_urdf`, `_verify_osim`: count compared frames; raise `ValueError` when the count is
   zero or smaller than the number of spec frames expected for that engine; return the count.
3. Extend the comparison to per-body mass, COM position and inertia tensor (expressed in the world frame at
   `q = 0`), and to joint axis directions, with tolerances `1e-9 kg`, `1e-6 m`, `1e-9 kg·m²` relative `1e-6`,
   `1e-9` (unit-vector difference). Start with MJCF via `mujoco` and URDF via Pinocchio where importable.
4. Return per-engine `{"status": "verified" | "skipped", "frames_compared": n, …}` and make the tool display
   skipped engines as skipped.
5. Do NOT widen `frame_tol_m` (1e-3 m) to absorb new failures; investigate them.

## Tests to Add

`tests/unit/tools/humanoid_character_builder/test_l0_parity_gate.py`: builder raising `TypeError` → propagates;
frame-name mismatch → `ValueError("no frames compared")`; Pinocchio absent (patched import) → status `skipped`;
deliberately perturbed body inertia in one export → failure.

## Acceptance Criteria

- [ ] No engine can report `0.0` error with zero compared frames.
- [ ] A build failure in any engine fails the check.
- [ ] Per-body inertial properties are compared for at least MJCF and URDF.

## Size and Dependencies

M (≈300 lines). Independent of the other findings.

## Reproduction Scripts

- [`verify_swallow.py.txt`](../evidence/UD-L/verify_swallow.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
