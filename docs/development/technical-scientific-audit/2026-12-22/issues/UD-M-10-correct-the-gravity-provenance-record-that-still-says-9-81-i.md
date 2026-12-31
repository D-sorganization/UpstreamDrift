# UD-M-10: Correct the Gravity Provenance Record That Still Says 9.81 Is Pinned

| Field                    | Value                                                                                           |
| ------------------------ | ----------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-M-10`                                                                                       |
| Severity                 | Low                                                                                             |
| Category                 | docs-vs-code                                                                                    |
| Auditor Confidence       | Confirmed-Reproduced                                                                            |
| Independent Verification | Not independently re-verified                                                                   |
| Domain                   | [UD-M](../domains/UD-M.md) — BunkerShot3D: Granular/Sand–Club–Ball Simulation and Its V&V       |
| Suggested Issue Template | Bug                                                                                             |
| Suggested Labels         | `bug`, `needs-triage`                                                                           |
| Size                     | S                                                                                               |
| Suggested Assignee       | Low-level agent                                                                                 |
| Wave                     | 3                                                                                               |
| Depends On               | None                                                                                            |
| Related                  | None                                                                                            |
| Shares Files With        | `UD-M-11`                                                                                       |
| Owner Decision Needed    | No                                                                                              |
| Prior Coverage           | F-UD-025 (2026-10-16) reported the local constant; the constant was fixed, this record was not. |
| Baseline Commit          | `06eb3654b6e3`                                                                                  |

## Locations

- `src/bunkershot3d/solvers/coefficients.py` (lines 223-228, 93)
- `src/bunkershot3d/solvers/envelope.py` (lines 74-80)

## Problem

The F0 solver now uses standard gravity, but the machine-readable provenance record that travels with the
RFT coefficients still states that 9.81 is used and gives a reason for pinning it.

## Evidence

`coefficients.py:223-228`:

```python
        "gravity_m_s2": PropertyProvenance(
            basis=ProvenanceBasis.CONVENTION,
            source="g = 9.81 m/s^2",
            note="Pinned because the published material-scaling table "
            "reproduces with 9.81 and not with 9.80665.",
        ),
```

`envelope.py:74-80`:

```python
GRAVITY_M_S2 = float(_CANONICAL_GRAVITY_M_S2)
"""Standard gravity used throughout the F0 tier.

The material-scaling table's rounded reference values were calculated with
``g = 9.81``. Standard gravity changes those values by about 0.035%, below
the table's reported precision.
"""
```

`../evidence/UD-M/check_misc.py.txt` output:

```text
provenance record: gravity_m_s2 -> g = 9.81 m/s^2 | Pinned because the published material-scaling table reproduces with 9.81 and not with 9.80665.
gravity actually used by the solver (envelope.GRAVITY_M_S2): 9.80665
```

## Why It Is Wrong

A provenance record that names a value the code does not use is wrong provenance. The numerical effect is
0.035 %; the defect is that the record is exported as fact.

## Impact

Any manifest or report that prints `RFT_COEFFICIENT_PROVENANCE` misstates the gravity used.

## Fix Specification

Change the record to `source=f"g = {GRAVITY_M_S2} m/s^2 (standard gravity)"` and
`note="The published material-scaling table was computed with 9.81; the 0.035 % difference is below its
reported precision."` Build the string from the constant so it cannot drift again; `coefficients.py:93`
already imports `GRAVITY_M_S2` from `.envelope`, so no new import is needed.

## Tests to Add

- `test_gravity_provenance_matches_the_solver` in `tests/bunkershot3d/solvers/test_coefficients.py`: the
  record's source contains `str(envelope.GRAVITY_M_S2)`.

## Acceptance Criteria

- [ ] The gravity record names the value `envelope.GRAVITY_M_S2` holds, 9.80665.

## Size and Dependencies

S. Independent.

## Reproduction Scripts

- [`check_misc.py.txt`](../evidence/UD-M/check_misc.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
