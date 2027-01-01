# UD-D-11: `parity_scorecard_gate.py` Rejects the Committed Files It Declares Protected

| Field                    | Value                                                                                                        |
| ------------------------ | ------------------------------------------------------------------------------------------------------------ |
| Audit ID                 | `UD-D-11`                                                                                                    |
| Severity                 | Low                                                                                                          |
| Category                 | validation-gap                                                                                               |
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
| Shares Files With        | `UD-D-10`                                                                                                    |
| Owner Decision Needed    | No                                                                                                           |
| Prior Coverage           | None found.                                                                                                  |
| Baseline Commit          | `06eb3654b6e3`                                                                                               |

## Locations

- `scripts/generate_parity_scorecard.py`
- `scripts/validate_parity_capability_matrix.py`
- `src/config/engine_capability_matrix.json`
- `src/config/parity_tolerances.yaml` (lines 1)
- `src/config/parity_tolerances_loader.py`
- `src/shared/python/physics/parity_scorecard_gate.py` (lines 29-34)

## Problem

The module implements tolerance-widening, waiver-expiry, CODEOWNERS and scorecard-freshness guards for
`src/config/parity_tolerances.yaml` and `src/config/engine_capability_matrix.json`. Its schema expectations
(`frame_id`, `gravity_m_s2`, `atol`/`rtol`/`baseline_*`, matrix `schema_version == "2"`) do not match either
committed file, and nothing outside its own unit test (synthetic inputs) imports it.

## Evidence

`../evidence/UD-D/t09_scorecard_gate.py.txt` (module loaded by file path):

```
PROTECTED_PATHS ('src/config/parity_tolerances.yaml', 'src/config/engine_capability_matrix.json')
registry REJECTED -> ToleranceRegistryContractError frame_id must be 'z_up_rh'
engine_capability_matrix.json REJECTED -> ScorecardSchemaError capability matrix schema_version must be "2"
engine_capability_matrix.v2.json REJECTED -> ScorecardSchemaError capability matrix schema_version must be "2"
```

Committed schemas: `parity_tolerances.yaml:1` `schema_version: "2.0.0"` with `regimes/bounds/max`;
`engine_capability_matrix.json` `schema_version: 'shadow-tracker/engine-conformance/1.0.0'`. The scorecard that is
actually generated comes from `scripts/generate_parity_scorecard.py`.

## Why It Is Wrong

A guard that cannot parse the artefact it guards enforces nothing. Its presence, tests and issue number (#15794)
suggest tolerance-widening protection exists for the parity registry; on this evidence it does not run.

## Impact

Widening a bound in `parity_tolerances.yaml` is not blocked by this module. Whether another mechanism blocks it was
not established (see Open Questions).

## Fix Specification

1. Decide which is authoritative: the committed registry schema (recommended, it has consumers:
   `src/config/parity_tolerances_loader.py`, `scripts/generate_parity_scorecard.py`,
   `scripts/validate_parity_capability_matrix.py`).
2. Port the two guards that have no equivalent — "tolerance may not exceed its recorded baseline" and "waiver
   expiry" — into `scripts/validate_parity_capability_matrix.py` (or a sibling script) operating on the real
   `regimes.*.bounds.*.max` structure, comparing against the file at the merge base (`git show origin/main:...`).
3. Add the script to the existing parity-config CI step and to pre-commit.
4. Delete `parity_scorecard_gate.py` and its unit test once the ported guards have tests, or reduce it to a thin
   wrapper over the ported functions. Do not leave two scorecard implementations.

## Tests to Add

- A test that loads the **committed** `parity_tolerances.yaml` and `engine_capability_matrix*.json` through the
  guard and passes.
- A test that widens one `max` in a temp copy relative to a baseline copy and asserts the guard fails.

## Acceptance Criteria

- [ ] The guard runs in CI against the committed files and passes.
- [ ] Raising any `max` in `parity_tolerances.yaml` without a recorded waiver fails CI.
- [ ] One scorecard implementation remains.

## Size and Dependencies

S–M. Independent.

## Reproduction Scripts

- [`t09_scorecard_gate.py.txt`](../evidence/UD-D/t09_scorecard_gate.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
