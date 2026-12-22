# UD-R-13: Bind the Design-Manual Gate to Source Hashes and Register the Ball-Flight Calculations

| Field                    | Value                                                                            |
| ------------------------ | -------------------------------------------------------------------------------- |
| Audit ID                 | `UD-R-13`                                                                        |
| Severity                 | Medium                                                                           |
| Category                 | validation-gap                                                                   |
| Auditor Confidence       | Confirmed-Reproduced                                                             |
| Independent Verification | Not independently re-verified                                                    |
| Domain                   | [UD-R](../domains/UD-R.md) — Findings Still Open From the 2026-10-16 Review      |
| Suggested Issue Template | Bug                                                                              |
| Suggested Labels         | `bug`, `needs-triage`                                                            |
| Size                     | M                                                                                |
| Suggested Assignee       | Low-level agent                                                                  |
| Wave                     | 2                                                                                |
| Depends On               | None                                                                             |
| Related                  | None                                                                             |
| Shares Files With        | `UD-A-01`, `UD-A-03`, `UD-A-06`, `UD-A-10`, `UD-R-09`                            |
| Owner Decision Needed    | No                                                                               |
| Prior Coverage           | F-UD-014 (Medium) — **partly fixed**: the registry went from 0 to 6 calculations |
| Baseline Commit          | `06eb3654b6e3`                                                                   |

## Locations

- `manuals/upstreamdrift/calculation-registry.json`
- `rust_core/upstream-physics/src/aerodynamics.rs`
- `rust_core/upstream-physics/src/ball_flight.rs`
- `scripts/config/design_manual_governance.json` (lines 31)
- `src/shared/python/physics/ball_enhanced_simulator.py`
- `src/shared/python/physics/ball_simulator.py`

## Problem

The governance gate now verifies six registered calculations, all `provisional`. It checks that each
`implementation_paths` entry exists; it does not record or compare a content hash, and the freshness policy
is still the placeholder `"blocked-pending-UP-D7"`. Changing the equation in a registered source file
therefore cannot fail the gate, and the two calculations that produce the platform's most visible numbers
(ball flight and the Rust kernel) are not registered at all.

## Evidence

```
$ python3 -m scripts.check_design_manual_governance
Design-manual governance verified: 70 QMD sources, 6 registered calculations, release=inventory-partial.
```

Registry: `UP-CALC-ztcf-pointwise-drift`, `UP-CALC-zvcf-pointwise-control`,
`UP-CALC-ground-reaction-breakdown`, `UP-CALC-impact-parameters`, `UP-CALC-rigid-contact-reduction`,
`UP-CALC-grip-wrench-reduction`; every entry `"evidence_class": "provisional"`; top level
`"inventory_commit": null`, 82 blockers. `scripts/config/design_manual_governance.json:31`:
`"current_gate": "blocked-pending-UP-D7"`. `grep -n "sha256\|hash\|digest" scripts/check_design_manual_governance.py`
returns nothing.

## Why It Is Wrong

`CLAUDE.md` ("Engineering Design Manual Authority") and `AGENTS.md` ("Calculation References and Design
Manual") require the calculation reference to change with the calculation. A gate that passes when the code
changes and the manual does not is not checking that rule. The release status is honestly `inventory-partial`,
so this is a gap in the gate, not a false release claim.

## Impact

`ground_reaction_forces.py` is a registered implementation path with three reproduced defects (UD-R-05);
fixing or breaking it leaves the gate green either way.

## Fix Specification

1. Registry schema: add to each calculation `implementation_digests`: a map `path → sha256` of the
   LF-normalised file content. Add a generator `python3 -m scripts.check_design_manual_governance --update-digests`
   that rewrites the map.
2. Checker: recompute digests; on mismatch exit non-zero with
   "calculation <id>: <path> changed since the manual chapter was last reviewed; update the chapter and run
   --update-digests". Set `"current_gate": "digest-bound"` in `scripts/config/design_manual_governance.json`.
3. Set `inventory_commit` to the commit at which the digests were generated (the generator writes it).
4. Register two more calculations with chapters: ball-flight trajectory
   (`src/shared/python/physics/ball_simulator.py`, `rust_core/upstream-physics/src/ball_flight.rs`,
   `rust_core/upstream-physics/src/aerodynamics.rs`) and the Python reference integrator
   (`src/shared/python/physics/ball_enhanced_simulator.py`). Mark both `provisional`; list UD-R-20, UD-R-21
   and UD-R-31 as known limitations in the chapter.
5. Keep `release_status` as it is; do not mark anything approved.

## Tests to Add

`tests/unit/design_manual/test_governance_digest_binding.py`: copy the registry and one implementation file
to `tmp_path`, run the checker (exit 0), append a comment line to the implementation file, run again → exit
non-zero and the message names the calculation id; run `--update-digests` → exit 0.

## Acceptance Criteria

- [ ] Editing any registered implementation file without `--update-digests` fails the gate.
- [ ] Eight calculations registered; `inventory_commit` is a 40-character SHA.
- [ ] The digest test passes.

## Size and Dependencies

M for steps 1–3 and the test; step 4 is a separate M PR (two manual chapters).

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
