# UD-Q-10: Remove the "Calculation Inventory Is Empty" Statements That Contradict the Registry

| Field                    | Value                                                                                                                |
| ------------------------ | -------------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-Q-10`                                                                                                            |
| Severity                 | Medium                                                                                                               |
| Category                 | docs-vs-code                                                                                                         |
| Auditor Confidence       | Confirmed-By-Reading                                                                                                 |
| Independent Verification | Not independently re-verified                                                                                        |
| Domain                   | [UD-Q](../domains/UD-Q.md) — Scientific Governance: Design Manual, SPEC, Ledgers and Validation Evidence Versus Code |
| Suggested Issue Template | Bug                                                                                                                  |
| Suggested Labels         | `bug`, `needs-triage`                                                                                                |
| Size                     | S                                                                                                                    |
| Suggested Assignee       | Low-level agent                                                                                                      |
| Wave                     | 2                                                                                                                    |
| Depends On               | `UD-Q-03`                                                                                                            |
| Related                  | None                                                                                                                 |
| Shares Files With        | None                                                                                                                 |
| Owner Decision Needed    | No                                                                                                                   |
| Prior Coverage           | Follows from the response to F-UD-014 (calculations were registered; the prose was not updated).                     |
| Baseline Commit          | `06eb3654b6e3`                                                                                                       |

## Locations

- `manuals/upstreamdrift/chapters/00-governance.qmd` (lines 57-61, 59-60)
- `manuals/upstreamdrift/index.qmd` (lines 11-12)

## Problem

The registry holds six calculations with status `inventory-partial`. The manual's index, its governance chapter,
three other chapters and eight registry blockers still say the inventory is empty or instruct that it stay empty.

## Evidence

`index.qmd:11-12`: "The calculation inventory is empty and release remains blocked by UP-D1 through UP-D8."

`00-governance.qmd:59-60`: "UP-D0 establishes governance only. The empty calculation registry is honest evidence
that UP-D1 has not completed the inventory."

Chapter 58, which is itself the registered chapter for `UP-CALC-rigid-contact-reduction`, ends (`:63-64`): "The
calculation registry remains empty and publication remains blocked."

Registry blockers, for example `UP-R6-flexible-shaft-chain` (`:411`): "Keep calculations empty until a measured
profile, UP-D1 inventory and review." Seven others carry equivalent text:
`UP-D1-constrained-mixed-moco-replay-inventory`, `UP-D1-physical-inertia-principal-moments-inventory`,
`UP-D1-native-diagnostic-execution-contract-inventory`, `UP-D1-native-contact-source-closure-inventory`,
`UP-D1-analytic-muscle-replay-input-contract-inventory`, `UP-D1-segmental-spine-inventory` and
`UP-CAP-interface-capability-ellipsoids`. The native-contact blocker (`:376`, "keep calculation inventory empty")
governs chapter 58, which the registry also lists as a registered calculation.

The test `test_registry_is_fail_closed_until_up_d1_inventory` asserts `>= 5` calculations under a name that says the
registry is fail-closed until the inventory exists.

## Why It Is Wrong

The manual describes its own state incorrectly, and the registry gives standing instructions that the registry
itself violates. An agent following a blocker's "Keep calculations empty" would delete the six entries; an agent
following the entries would ignore the blockers.

## Impact

The governance record cannot be used to answer "is this calculation inventoried?". The honesty statement in
`00-governance.qmd` now asserts something false.

## Fix Specification

1. `index.qmd:11-12`: state that six provisional calculations are registered, the inventory is partial, and release
   remains blocked.
2. `00-governance.qmd:57-61`: replace the "empty calculation registry" sentence with the `inventory-partial` state
   and what it means.
3. Chapters 28, 58, 62: replace "registry remains empty" with "this calculation is / is not registered; registry
   status is inventory-partial".
4. In each of the eight blockers, replace "Keep calculations empty" with the condition under which that pathway's
   calculation may be registered.
5. Rename the test to `test_registry_is_partial_and_release_blocked`.
6. Add to the governance gate a check that `index.qmd` does not contain "inventory is empty" when
   `calculations` is non-empty.

## Tests to Add

- A gate test: registry with calculations plus an index that says "inventory is empty" fails.

## Acceptance Criteria

- [ ] `grep -rni "registry remains empty\|inventory is empty\|keep calculations empty" manuals/upstreamdrift` returns nothing.
- [ ] `python3 -m scripts.check_design_manual_governance` passes.

## Size and Dependencies

S. Do after UD-Q-03 so the registry entries referred to are the corrected ones.

---

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
