# UD-L-19: Wire the Shaft-Flex Comparison Gate Into the Fitting Path and Align Its Disclosure Keys

| Field                    | Value                                                                                                     |
| ------------------------ | --------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-L-19`                                                                                                 |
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
| Prior Coverage           | none (module cites #15684 Slice 5)                                                                        |
| Baseline Commit          | `06eb3654b6e3`                                                                                            |

## Locations

- `src/shared/python/club_fitting/__main__.py`
- `src/shared/python/club_fitting/flex_sweep.py` (lines 65-66)
- `src/shared/python/club_fitting/shaft_flex_comparison_gate.py` (lines 1-8, 28-34)
- `src/shared/python/club_fitting/shaft_report.py`

## Problem

`shaft_flex_comparison_gate.py` defines the "F2/F5" gates: an open-loop flex sweep passes "only with exactly 0.0 m
grip deviation, `default_not_measured` EI and all three modeling-limit disclosures". A repository-wide search finds
no production importer of the module — only its unit test — so no fitting result is actually gated. The gate also
requires disclosure flags named `prescribed_hands_no_adaptation`, `rigid_fit_absorbed_bend`,
`default_not_measured_ei`, while the sweep and CLI emit `open_loop_same_motion_assumption` and
`capture_absorbed_bend_caveat` (two keys, different names), so the real output could not satisfy the gate if it
were connected.

## Evidence

`shaft_flex_comparison_gate.py:28-34`:

```python
REQUIRED_DISCLOSURE_FLAGS: frozenset[str] = frozenset(
    {
        "prescribed_hands_no_adaptation",
        "rigid_fit_absorbed_bend",
        "default_not_measured_ei",
    }
)
```

`flex_sweep.py:65-66,71`: `DISCLOSURES: dict[str, str] = { "open_loop_same_motion_assumption": (…),
"capture_absorbed_bend_caveat": (…) }`; `__main__.py:75`: `"disclosures": dict(DISCLOSURES),`.

`grep -rn "shaft_flex_comparison_gate" --include=*.py src scripts` (excluding tests) returns nothing.

## Why It Is Wrong

A gate that validates caller-constructed dataclasses in a unit test, and is never applied to the artefacts the
product emits, provides no assurance; its existence suggests the opposite. The disclosure-name mismatch shows the
two sides were never run together.

## Impact

Shaft-fitting sweep results (`python -m src.shared.python.club_fitting`) are published without the acceptance
checks the gate describes (zero grip deviation, EI provenance, disclosures). The sweep's own disclosures are honest,
so the risk is a false sense of gating rather than a wrong number.

## Fix Specification

1. Define one source of truth for disclosure identifiers (an `Enum` or constants module in `club_fitting`) and use
   it in both `flex_sweep.DISCLOSURES` and the gate. Map the three required limits to emitted text; add the missing
   third disclosure (EI provenance) to `DISCLOSURES`.
2. Call the F5 gate from `club_fitting/__main__.py` (and from `shaft_report.py` if it produces user-facing
   results) on the actual sweep result before writing output; on failure exit non-zero and write no result file.
3. Call the F2 gate wherever a rigid-vs-chain comparison is reported; if no such production path exists, say so
   in the module docstring and in the industrial-readiness ledger entry for #15684 rather than implying it.
4. Do NOT relax "exactly 0.0 m grip deviation" without measurements (fleet tolerance rule).

## Tests to Add

`tests/unit/club_fitting/test_flex_sweep_gate_integration.py`: run the real sweep on the smallest fixture and pass
its output through the gate (must pass); remove one disclosure → gate fails; CLI exits non-zero on gate failure.

## Acceptance Criteria

- [ ] The gate is imported by at least one production module and exercised on real sweep output in a test.
- [ ] Disclosure identifiers are defined once and shared.

## Size and Dependencies

S–M (≈150 lines). Independent.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
