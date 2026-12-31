# UD-D-14: `assert_valid_parity_pair` Accepts Every Cross-Tier Pair Except Tier 1 vs Tier 3, Contrary to Its Postcondition

| Field                    | Value                                                                                                        |
| ------------------------ | ------------------------------------------------------------------------------------------------------------ |
| Audit ID                 | `UD-D-14`                                                                                                    |
| Severity                 | Low                                                                                                          |
| Category                 | docs-vs-code                                                                                                 |
| Auditor Confidence       | Confirmed-Reproduced                                                                                         |
| Independent Verification | Not independently re-verified                                                                                |
| Domain                   | [UD-D](../domains/UD-D.md) — Pinocchio and Drake Engine Layers, Engine Protocol and Cross-Engine Consistency |
| Suggested Issue Template | Bug                                                                                                          |
| Suggested Labels         | `bug`, `needs-triage`                                                                                        |
| Size                     | S                                                                                                            |
| Suggested Assignee       | Low-level agent                                                                                              |
| Wave                     | 3                                                                                                            |
| Depends On               | None                                                                                                         |
| Related                  | None                                                                                                         |
| Shares Files With        | None                                                                                                         |
| Owner Decision Needed    | No                                                                                                           |
| Prior Coverage           | None found.                                                                                                  |
| Baseline Commit          | `06eb3654b6e3`                                                                                               |

## Locations

- `src/engines/tiers.py` (lines 200-228)

## Problem

The docstring postcondition says the function "returns `None` only if the pair is same-tier, or Tier 1 vs Tier 3
with an explicit `allow_stripped_rigid_proxy=True` declaration". The implementation rejects only the set
`{Tier 1, Tier 3}`; any pair involving Tier 2 is accepted with no declaration.

## Evidence

```python
223:     cross_tier = {tier_a, tier_b} == {_RIGID_TIER, _MUSCULOSKELETAL_TIER}
224:     if cross_tier and not allow_stripped_rigid_proxy:
```

Inline run over all engine pairs:

```
mujoco(tier_1_rigid_body) vs simscape(tier_2_soft_contact): ACCEPTED silently
pinocchio(tier_1_rigid_body) vs putting_green(tier_2_soft_contact): ACCEPTED silently
opensim(tier_3_musculoskeletal) vs simscape(tier_2_soft_contact): ACCEPTED silently
myosuite(tier_3_musculoskeletal) vs putting_green(tier_2_soft_contact): ACCEPTED silently
mujoco(tier_1_rigid_body) vs opensim(tier_3_musculoskeletal): rejected
```

## Why It Is Wrong

The stated fail-closed guarantee does not hold for six of the eight cross-tier combinations observed. Tier 1 vs
Tier 2 (Simscape as reference for rigid-body engines) is evidently an intended comparison, so the defect may be
the docstring rather than the code — but Tier 3 vs Tier 2 passing undeclared is not covered by either reading.

## Impact

A musculoskeletal engine can be compared against a soft-contact engine under a guard that claims to forbid
undeclared cross-tier parity.

## Fix Specification

1. Change the check to `tier_a != tier_b` and require an explicit declaration for every cross-tier pair. Add a
   second keyword `allow_soft_contact_reference: bool = False` that permits Tier 1 vs Tier 2 only; keep
   `allow_stripped_rigid_proxy` for Tier 1 vs Tier 3. Tier 2 vs Tier 3 has no permitting flag and always raises.
2. Update callers that compare against Simscape to pass `allow_soft_contact_reference=True`.
3. Update the docstring to list the exact matrix.

## Tests to Add

- Parametrized over all engine pairs from the tier table: same-tier passes; each cross-tier pair raises without its
  flag and passes only with the matching flag; Tier 2 vs Tier 3 always raises.

## Acceptance Criteria

- [ ] Docstring and behaviour agree for every pair in the tier table.

## Size and Dependencies

S. Needs the owner's confirmation of the intended matrix (Open Questions).

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
