# UD-Q-05: Fix the Merged-but-Blocking U3 Entry and Enforce Evidence in the Readiness Loader

| Field                    | Value                                                                                                                |
| ------------------------ | -------------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-Q-05`                                                                                                            |
| Severity                 | Medium                                                                                                               |
| Category                 | ledger-integrity                                                                                                     |
| Auditor Confidence       | Confirmed-Reproduced                                                                                                 |
| Independent Verification | Not independently re-verified                                                                                        |
| Domain                   | [UD-Q](../domains/UD-Q.md) — Scientific Governance: Design Manual, SPEC, Ledgers and Validation Evidence Versus Code |
| Suggested Issue Template | Bug                                                                                                                  |
| Suggested Labels         | `bug`, `needs-triage`                                                                                                |
| Size                     | S                                                                                                                    |
| Suggested Assignee       | Low-level agent                                                                                                      |
| Wave                     | 2                                                                                                                    |
| Depends On               | None                                                                                                                 |
| Related                  | None                                                                                                                 |
| Shares Files With        | `UD-M-06`, `UD-Q-07`                                                                                                 |
| Owner Decision Needed    | No                                                                                                                   |
| Prior Coverage           | F-UD-024 and F-UD-043, both still present. `adversarial_review_remediation_9410.md` asked                            |
| Baseline Commit          | `06eb3654b6e3`                                                                                                       |

## Locations

- `src/config/bunkershot3d_qualification.json`
- `src/config/impact_zone_readiness.json`
- `src/config/industrial_readiness.json` (lines 55-59, 58-59)
- `src/config/industrial_readiness_loader.py` (lines 374-381, 437-442)

## Problem

U3 (#8820) is recorded as merged, but two acceptance criteria still describe it as open, and one lists it as a
blocker. The loader does not cross-check queue status against blocker lists, does not check that a merge SHA is a
commit, and accepts any existing path as a "test". The criterion that claims "Executed Tests" is marked `met` on the
strength of path existence.

## Evidence

`industrial_readiness.json:58-59`, `:95`, `:124`:

```json
      "status": "merged",
      "merge_shas": ["8ef1bec803de292e44724cdf1f96d3ebf52bf2f2"],
...
      "evidence": "... U1 and U2 are merged with the SHAs recorded here, and U3 and U4 were re-confirmed open at the named source locations and carry an ordered PR plan.",
...
      "blockers": [8820, 9417]
```

`:100-102` — the criterion text is "Every Claimed Completed Capability Links Implementation SHA, **Executed Tests**
and User-Visible Acceptance Evidence", status `met`, and its evidence is that the contract refuses an entry "that
lacks a 40-character merge SHA, a test path, or acceptance evidence".

Reproduction (`../evidence/UD-Q/repro_ledger_contradiction.py.txt`, temp copy):

```text
committed ledger: criterion 'no-false-green' (status=met) lists merged issue(s) [8820] -> ['U3'] as blockers
mutated ledger (merge SHA 000..0, 'test' = README.md, evidence 'x') loads: merged ('0000000000000000000000000000000000000000',) ('README.md',)
```

Could not verify: `git cat-file -t` fails for `8ef1bec8…` and `ee7792c5…` because the clone holds 50 commits. This
is a limit of the checkout, not evidence that the SHAs are wrong.

## Why It Is Wrong

The ledger's own header says it must not "drift into a green summary that the tree does not support". A `met`
criterion that names a merged issue as a blocker, and a completion rule that a zero SHA and `README.md` satisfy, are
both such drift.

## Impact

The generated index (`docs/operations/`) inherits the contradiction. An agent reading the acceptance section will
treat #8820 as open work. The "executed tests" claim is not backed by any execution record.

## Fix Specification

1. In `industrial_readiness.json`: remove `8820` from `no-false-green.blockers`; rewrite the `children-reconciled`
   evidence to "U1, U2 and U3 are merged …; U4 was re-confirmed open"; update `reconciled_against` and
   `reconciled_on` to the commit and date of the edit.
2. Regenerate the index with `python3 -m scripts.generate_industrial_readiness_index`.
3. In `_validate_ledger_contract` add: no acceptance `blockers` entry may be the issue of a `merged` queue item.
4. In `ReadinessItem._validate_status_contract` add: every `tests` entry must start with `tests/` or `ui/src/`, and
   a Python entry must contain `def test_`.
5. Add an optional strict check, enabled in CI with full history (`fetch-depth: 0`): each merge SHA resolves with
   `git cat-file -e <sha>^{commit}` and is an ancestor of `HEAD`. Skip with a visible reason on shallow clones.
6. Either reword the `claims-carry-evidence` criterion to "Named Tests", or set it to `partial` with a blocker until
   an execution receipt (JUnit path, run id, commit) is recorded per merged entry.

## Tests to Add

- A ledger with a merged issue in a blocker list raises `ReadinessLedgerError`.
- A merged entry whose only test is `README.md` raises.
- The strict SHA check rejects `"0" * 40` when history is available.

## Acceptance Criteria

- [ ] `../evidence/UD-Q/repro_ledger_contradiction.py.txt` prints no merged-issue-as-blocker line and the mutated ledger fails to load.
- [ ] The regenerated index no longer lists #8820 as outstanding.
- [ ] `tests/config/industrial_readiness` passes.

## Size and Dependencies

S. Apply the same loader rules to `impact_zone_readiness.json` and `bunkershot3d_qualification.json`, which share
the loader.

---

## Merged Report UD-R-14: Reconcile the Industrial-Readiness Ledger and Add a Semantic Consistency Test

A second auditor reported the same defect from a different angle. Fix both together; where the two
specifications differ, the one above governs unless a verification note says otherwise.

### Problem (UD-R-14)

The ledger's queue says child U3 (#8820) is `merged`; its acceptance section says U3 was "re-confirmed open"
and lists #8820 as a blocker of a criterion whose status is `met`. The 31 ledger tests pass on this file
because they check schema and cross-references, not agreement between sections.

### Evidence (UD-R-14)

`industrial_readiness.json:55-59`:

```json
      "issue": 8820,
      "priority": "P1",
      "title": "Engine Dashboard Exports Carry No Engine, Model Path, Run ID, or Timestamp",
      "status": "merged",
      "merge_shas": ["8ef1bec803de292e44724cdf1f96d3ebf52bf2f2"],
```

`:95` (criterion `children-reconciled`, `"status": "met"`): "...U1 and U2 are merged with the SHAs recorded
here, and U3 and U4 were re-confirmed open at the named source locations...". Criterion `no-false-green`:
`"status": "met"`, `"blockers": [8820, 9417]`. Top level: `"reconciled_on": "2026-09-09"`.

`../evidence/UD-R/runtest.sh.txt tests/config/industrial_readiness/test_readiness_ledger.py` → `31 passed`.

### Fix Specification (UD-R-14)

1. Edit `src/config/industrial_readiness.json`: in `children-reconciled.evidence` change the sentence to say
   U1, U2 and U3 are merged and U4 is open; in `no-false-green.blockers` remove `8820`; decide whether
   `no-false-green` is `met` (then `blockers` must be `[]`) or `partial` (then keep `[9417]`) — with one open
   child it should be `partial`. Update `reconciled_on` and `reconciled_against` to the commit of the edit.
2. `src/config/industrial_readiness_loader.py` (validation at `:438-441`): add two rules — (a) an acceptance
   criterion with `status == "met"` must have an empty `blockers` list; (b) every issue number in any
   `blockers` list must be the issue of a queue entry whose status is `open`.
3. Regenerate the index: `python3 -m scripts.generate_industrial_readiness_index`.
4. The same loader validates `impact_zone_readiness.json` and `bunkershot3d_qualification.json`; run their
   tests and fix any entry the new rules reject in the same PR.

### Tests to Add (UD-R-14)

In `tests/config/industrial_readiness/test_readiness_ledger.py`:
`test_met_criterion_has_no_blockers` and `test_blockers_reference_only_open_children` (each builds a minimal
ledger dict that violates the rule and expects the loader's validation error, plus asserts the committed
ledgers pass).

### Acceptance Criteria (UD-R-14)

- [ ] The committed ledger passes the two new rules; the current file fails both.
- [ ] Generated index is fresh (the existing freshness gate passes).

## Merged Report UD-R-38: Derive the Readiness Ledgers' `release_status`

A second auditor reported the same defect from a different angle. Fix both together; where the two
specifications differ, the one above governs unless a verification note says otherwise.

### Problem (UD-R-38)

`release_status` is typed by hand in each of the three ledgers. The loader rejects `ready` while work is open, but it
does not notice a ledger that stays `blocked` after everything is met, nor say what blocks it.

### Evidence (UD-R-38)

`industrial_readiness_loader.py:437-442`:

```python
        all_met = all(criterion.is_met for criterion in self.acceptance)
        if self.release_status == "ready" and (self.open_items or not all_met):
            raise ReadinessLedgerError(
                "ledger: release_status may not be 'ready' while any queue "
                "entry is open or any acceptance criterion is unmet"
            )
```

Current state, read from the files: industrial 3 merged, 1 open; impact zone 1 merged, 5 open; BunkerShot3D 16 open. All three
say `blocked`, which is correct today.

### Fix Specification (UD-R-38)

1. Replace the stored field by a property: `ready` when there are no open items and every criterion is met,
   otherwise `blocked`.
2. Keep accepting the JSON key for one release, and raise `ReadinessLedgerError` when it differs from the derived
   value; then remove it from the three files.
3. Print the derived status and the open issue numbers in the generated index.

### Tests to Add (UD-R-38)

In `tests/config/industrial_readiness/test_readiness_ledger.py`: a ledger with all items merged and all criteria met
derives `ready`; a stored value that disagrees raises, in both directions.

### Acceptance Criteria (UD-R-38)

- [ ] The three ledgers load and derive `blocked`.
- [ ] No ledger file contains a hand-entered `release_status` after step 2.

## Reproduction Scripts

- [`repro_ledger_contradiction.py.txt`](../evidence/UD-Q/repro_ledger_contradiction.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
