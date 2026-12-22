# UD-L-20: Remove the Sign Flip in `InertiaResult.as_urdf_dict`

| Field                    | Value                                                                                                     |
| ------------------------ | --------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-L-20`                                                                                                 |
| Severity                 | Low                                                                                                       |
| Category                 | scientific-accuracy                                                                                       |
| Auditor Confidence       | Confirmed-By-Reading                                                                                      |
| Independent Verification | Not independently re-verified                                                                             |
| Domain                   | [UD-L](../domains/UD-L.md) — Model Generation, Humanoid Builder, Grip/Hand Contact, Club Data and Fitting |
| Suggested Issue Template | Physics                                                                                                   |
| Suggested Labels         | `physics`, `needs-triage`                                                                                 |
| Size                     | S                                                                                                         |
| Suggested Assignee       | Low-level agent                                                                                           |
| Wave                     | 3                                                                                                         |
| Depends On               | None                                                                                                      |
| Related                  | None                                                                                                      |
| Shares Files With        | None                                                                                                      |
| Owner Decision Needed    | No                                                                                                        |
| Prior Coverage           | none                                                                                                      |
| Baseline Commit          | `06eb3654b6e3`                                                                                            |

## Locations

- `src/shared/python/humanoid_character_builder/mesh/inertia_calculator.py` (lines 95-109)

## Problem

`as_urdf_dict` negates `ixy`, `ixz`, `iyz`, citing "URDF uses the convention where products of inertia are negated
compared to the standard mathematical inertia tensor". The class stores the off-diagonal _tensor elements_
(`ixy=float(inertia[0, 1])` from the mesh inertia matrix), and URDF's `<inertia ixy=…>` is exactly that tensor
element. The negation is therefore wrong. No production caller was found (`grep -rn as_urdf_dict src` → only the
definition and a test that checks key presence).

## Evidence

```python
        return {
            "ixx": self.ixx,
            "ixy": -self.ixy,  # URDF negates products of inertia
            "ixz": -self.ixz,
```

## Why It Is Wrong

URDF `<inertia>` attributes are the elements of the 3×3 rotational inertia matrix (above-diagonal elements of a
symmetric matrix); `I_xy = −∫xy dm` is already the matrix element. Negating it mirrors the principal axes.

## Impact

None today (unused); a trap for the first caller with an asymmetric mesh.

## Fix Specification

1. Return the stored components unchanged and correct the docstring; or delete the method and its test.
2. Do NOT "fix" by negating at storage time.

## Tests to Add

`test_as_urdf_dict_preserves_tensor`: for a tensor with non-zero products, the 3×3 rebuilt from `as_urdf_dict()`
has the same eigenvectors as `as_matrix()` (1e-12).

## Acceptance Criteria

- [ ] `as_urdf_dict()["ixy"] == result.ixy`.

## Size and Dependencies

S (<20 lines). Independent.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
