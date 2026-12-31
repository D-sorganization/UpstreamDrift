# UD-L-18: Stop `ClubSpecification.from_dict` Presenting Invented Head Mass, Loft, MOI and CG as Club Data

| Field                    | Value                                                                                                     |
| ------------------------ | --------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-L-18`                                                                                                 |
| Severity                 | Medium                                                                                                    |
| Category                 | validation-gap                                                                                            |
| Auditor Confidence       | Confirmed-By-Reading                                                                                      |
| Independent Verification | Not independently re-verified                                                                             |
| Domain                   | [UD-L](../domains/UD-L.md) — Model Generation, Humanoid Builder, Grip/Hand Contact, Club Data and Fitting |
| Suggested Issue Template | Bug                                                                                                       |
| Suggested Labels         | `bug`, `needs-triage`                                                                                     |
| Size                     | S                                                                                                         |
| Suggested Assignee       | Low-level agent                                                                                           |
| Wave                     | 2                                                                                                         |
| Depends On               | None                                                                                                      |
| Related                  | None                                                                                                      |
| Shares Files With        | None                                                                                                      |
| Owner Decision Needed    | No                                                                                                        |
| Prior Coverage           | partly acknowledged in code (`catalog_legacy.py` labels the adapter "unverified")                         |
| Baseline Commit          | `06eb3654b6e3`                                                                                            |

## Locations

- `src/shared/python/club_data/loader.py` (lines 60)

## Problem

When a club record lacks a field, `from_dict` substitutes a specific physical value: head mass 250 g, loft 30°, lie
62°, shaft mass 80 g, grip mass 50 g, swing weight "D2", MOI 3000 g·cm², CG 15 mm, length 37 in. The dataclass's
own defaults are different again (200 g, 10°, 56°, 65 g, 5000 g·cm², 25 mm). The loaded object cannot distinguish a
measured value from a placeholder, and the Club Data tab displays loader values directly.

## Evidence

`loader.py:110-119`:

```python
            length_inches=float(data.get("length_inches", 37.0)),
            head_mass_grams=float(data.get("head_mass_grams", 250.0)),
            loft_degrees=float(data.get("loft_degrees", 30.0)),
            lie_angle_degrees=float(data.get("lie_angle_degrees", 62.0)),
            shaft_flexibility=data.get("shaft_flexibility", "Regular"),
            shaft_mass_grams=float(data.get("shaft_mass_grams", 80.0)),
            grip_mass_grams=float(data.get("grip_mass_grams", 50.0)),
            swing_weight=data.get("swing_weight", "D2"),
            moment_of_inertia=float(data.get("moment_of_inertia", 3000.0)),
            center_of_gravity_mm=float(data.get("center_of_gravity_mm", 15.0)),
```

## Why It Is Wrong

A driver record with no head mass becomes a 250 g, 30°-loft club — values of a mid-iron — with swing weight "D2",
none of which was in the source. The newer catalog (`public_clubs.json`, `catalog.py`) models provenance per claim
and uses `None` for unknowns, which is the correct pattern; the legacy loader contradicts it.

## Impact

Any consumer of `ClubSpecification` (display, export, any downstream mass-property use) treats placeholders as
data. Swing weight in particular is shown as a label that is neither computed nor sourced.

## Fix Specification

1. Make the physical fields `float | None` (and `swing_weight: str | None`); `from_dict` uses `data.get(key)` with
   no numeric default and records `missing_fields: tuple[str, ...]`.
2. Remove the divergent dataclass defaults (no default for physical quantities).
3. Display code shows "—" for `None` and a "not in source" note; exports omit the field.
4. Keep `catalog_legacy` as the only adapter that maps old records, and have it carry the missing-field list into
   the catalog's provenance.
5. If a swing-weight value is ever computed, implement it once with the standard definition (moment of the club's
   weight about a fulcrum 14 in from the butt, in inch-ounces, mapped to the lettered scale) and label it computed;
   do NOT fill "D2".

## Tests to Add

`tests/unit/club_data/test_loader_no_invented_defaults.py`: `from_dict({"name": "X"})` → all physical fields `None`,
`missing_fields` lists them; round trip `to_dict` does not introduce numbers; display helper renders "—".

## Acceptance Criteria

- [ ] No numeric literal default for a physical club property remains in `loader.py`.
- [ ] A record missing head mass displays as missing, not 250 g.

## Size and Dependencies

S–M (≈150 lines incl. display changes). Independent.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
