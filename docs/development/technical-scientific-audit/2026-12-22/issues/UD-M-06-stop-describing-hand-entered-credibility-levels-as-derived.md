# UD-M-06: Stop Describing Hand-Entered Credibility Levels as Derived

| Field                    | Value                                                                                                         |
| ------------------------ | ------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-M-06`                                                                                                     |
| Severity                 | Low                                                                                                           |
| Category                 | docs-vs-code                                                                                                  |
| Auditor Confidence       | Confirmed-By-Reading                                                                                          |
| Independent Verification | Not independently re-verified                                                                                 |
| Domain                   | [UD-M](../domains/UD-M.md) — BunkerShot3D: Granular/Sand–Club–Ball Simulation and Its V&V                     |
| Suggested Issue Template | Bug                                                                                                           |
| Suggested Labels         | `bug`, `needs-triage`                                                                                         |
| Size                     | S                                                                                                             |
| Suggested Assignee       | Low-level agent                                                                                               |
| Wave                     | 3                                                                                                             |
| Depends On               | None                                                                                                          |
| Related                  | `UD-M-03`                                                                                                     |
| Shares Files With        | `UD-M-03`, `UD-Q-05`, `UD-Q-07`                                                                               |
| Owner Decision Needed    | No                                                                                                            |
| Prior Coverage           | Related to F-UD-043 (ledgers are backlog documents), which did not look at the credibility levels themselves. |
| Baseline Commit          | `06eb3654b6e3`                                                                                                |

## Locations

- `CLAUDE.md`
- `docs/bunkershot3d/validation-roadmap.md` (lines 41-47)
- `src/bunkershot3d/solvers/mpm/limit_states.py` (lines 544)
- `src/bunkershot3d/solvers/mpm/order_of_accuracy.py` (lines 578)
- `src/bunkershot3d/solvers/mpm/verification.py` (lines 321)
- `src/bunkershot3d/vandv/credibility.py` (lines 102-107)
- `src/bunkershot3d/vandv/roadmap.py` (lines 386-395, 388, 391-411, 392-395, 406-407, 500, 559, 601, 645)
- `src/config/bunkershot3d_qualification.json` (lines 384)
- `tests/bunkershot3d/solvers/mpm/test_verification.py`
- `tests/bunkershot3d/vandv/test_validation_ledger.py` (lines 278-291)

## Problem

The NASA-STD-7009B assessment is described as "derived, never hand-entered". The five non-zero levels are
integer literals in `roadmap.py` (`held_level=2`, `2`, `2`, `1`, `3`) with prose rationale, and no entry
points at a runnable check that supports it. One of those rationales is also out of date: it says the F1 tier has no
code verification, while the repository contains an F1 verification suite.

## Evidence

`credibility.py:102-107`:

```python
    This is the only place a credibility level is produced.  There is no
    hand-maintained table of numbers to fall out of step with the roadmap,
    because there is no second table: :data:`VALIDATION_LEDGER` states the
    level each factor is held at, what holds it there, and which
    measurement would lift it, and the level reported here is that level
    plus whatever ``register`` has actually bought.
```

`src/config/bunkershot3d_qualification.json:384` (acceptance criterion `separate-authorities`, status
`met`): "Scientific credibility is derived, never hand-entered, by
`bunkershot3d.vandv.credibility_assessment()` from the roadmap ledger and the shipped measurement
register".

`roadmap.py:386-395` (the level and its reason are both typed in):

```python
    LedgerEntry(
        factor=CredibilityFactor.VERIFICATION,
        held_level=2,
        threshold_level=3,
        blocker=Blocker.ANALYSIS,
        held_because=(
            "The F0 tier is verified against closed forms and exact discrete "
            "identities, but the coupled shot has no method of manufactured "
            "solutions and the F1, F2 and F3 tiers have no code verification "
            "at all. No experiment fixes that; it is proof and code work."
```

F1 verification that exists in the tree: `src/bunkershot3d/solvers/mpm/verification.py:321` (`free_fall_residuals`), `:477`
(`energy_residuals`), `:634` (`elastic_column_equilibrium`), `:719` (`column_grid_convergence`);
`src/bunkershot3d/solvers/mpm/order_of_accuracy.py:578` (`uniform_stress_patch_residual`), `:715`
(`manufactured_solution_convergence`); `src/bunkershot3d/solvers/mpm/limit_states.py:544`
(`passive_earth_pressure_limit`); exercised by `tests/bunkershot3d/solvers/mpm/test_verification.py`.

The base levels are guarded only by a second copy of the same numbers
(`test_validation_ledger.py:278-291`), so the "hand-maintained table" the docstring says does not exist is
in the test suite:

```python
    def test_no_factor_moved_when_the_ledger_gained_its_steps(self) -> None:
        """The published table, pinned level by level, against the ledger."""
        published = {
            CredibilityFactor.VERIFICATION: 2,
            CredibilityFactor.VALIDATION: 0,
            CredibilityFactor.INPUT_PEDIGREE: 2,
            CredibilityFactor.RESULTS_UNCERTAINTY: 2,
            CredibilityFactor.RESULTS_ROBUSTNESS: 1,
            CredibilityFactor.USE_HISTORY: 0,
            CredibilityFactor.MS_MANAGEMENT: 3,
            CredibilityFactor.PEOPLE_QUALIFICATIONS: None,
        }
```

That pin does catch an accidental edit. It cannot say whether a level is supported.

`../evidence/UD-M/repro_ledger.py.txt` (output in UD-M-03) confirms the shipped assessment is exactly those literals:
verification 2, input pedigree 2, results uncertainty 2, results robustness 1, M&S management 3.

## Why It Is Wrong

"Derived" is true only of the increments a measurement can buy. The starting levels are assertions. That
is a legitimate way to run a credibility assessment — NASA-STD-7009 levels are judgments — but the
repository says something stronger, and a reader of the product acceptance matrix is told the opposite of
what the code does. The stale verification text shows the practical cost: the table and the code have
already drifted apart, in the conservative direction this time. M&S management sits at its threshold (3
of 3) on the strength of a paragraph. A level raised in `roadmap.py` and in the pinned test together
passes, with nothing asking for evidence.

## Impact

No published number is wrong today, which is why this is Low. Readers of `credibility_assessment()` and
of the qualification matrix are led to treat five judgments as computed. The F1 tier's real verification
work is neither credited nor scoped, so nobody can tell from the ledger what it does and does not cover (it
has no momentum closure with the push-out active, see UD-M-01).

## Fix Specification

1. Add `evidence_checks: tuple[str, ...]` to `LedgerEntry` (`ledger.py:443`): dotted paths of callables or
   pytest node ids that constitute the executed evidence for the held level.
2. Fill it for the five analysis-held factors. For verification list the F0 checks named in the evidence
   paragraph and the F1 functions listed above.
3. Add `tests/bunkershot3d/vandv/test_ledger_evidence_resolves.py`: every entry with a non-`None`
   `held_level` above 0 names at least one check, and every named check imports or collects.
4. Rewrite the verification entry's `held_because`, `evidence` and `gap_statement` (`roadmap.py:391-411`)
   to state what F1 verification exists and what is missing (coupled-shot MMS; body–sand momentum closure
   with the backstop active; F2 and F3). Make the same correction in
   `docs/bunkershot3d/validation-roadmap.md:41-47` ("Verification needs ... coverage of the F1–F3 tiers").
5. Change the "derived" statements (`credibility.py:102-107`, the JSON evidence string at
   `bunkershot3d_qualification.json:384`, the last sentence of the BunkerShot3D section of `CLAUDE.md`) to:
   "base levels are judgments recorded in `vandv/roadmap.py` with cited evidence; increments are derived
   from the measurement register".
6. Do not change any level in this PR, and keep the pinned table test.

## Tests to Add

- The resolver test in step 3.
- `test_verification_entry_names_f1_checks`: the verification entry's `evidence_checks` includes at least
  one `solvers.mpm` path.

## Acceptance Criteria

- [ ] No document or docstring says the base levels are derived.
- [ ] Every held level above 0 points at code that exists and is collected by pytest.
- [ ] The verification entry no longer says F1 has no code verification.

## Size and Dependencies

S. Independent. Coordinate wording with UD-M-03, which changes how increments are derived.

## Reproduction Scripts

- [`repro_ledger.py.txt`](../evidence/UD-M/repro_ledger.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
