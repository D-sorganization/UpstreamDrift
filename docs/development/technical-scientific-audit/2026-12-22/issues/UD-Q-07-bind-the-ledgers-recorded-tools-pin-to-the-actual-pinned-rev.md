# UD-Q-07: Bind the Ledgers' Recorded Tools Pin to the Actual Pinned Revision

| Field                    | Value                                                                                                                |
| ------------------------ | -------------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-Q-07`                                                                                                            |
| Severity                 | Medium                                                                                                               |
| Category                 | ledger-integrity                                                                                                     |
| Auditor Confidence       | Confirmed-By-Reading                                                                                                 |
| Independent Verification | Not independently re-verified                                                                                        |
| Domain                   | [UD-Q](../domains/UD-Q.md) — Scientific Governance: Design Manual, SPEC, Ledgers and Validation Evidence Versus Code |
| Suggested Issue Template | Bug                                                                                                                  |
| Suggested Labels         | `bug`, `needs-triage`                                                                                                |
| Size                     | S                                                                                                                    |
| Suggested Assignee       | Low-level agent                                                                                                      |
| Wave                     | 2                                                                                                                    |
| Depends On               | None                                                                                                                 |
| Related                  | None                                                                                                                 |
| Shares Files With        | `UD-G-12`, `UD-M-06`, `UD-Q-05`                                                                                      |
| Owner Decision Needed    | No                                                                                                                   |
| Prior Coverage           | New.                                                                                                                 |
| Baseline Commit          | `06eb3654b6e3`                                                                                                       |

## Locations

- `Cargo.toml`
- `requirements-tools.txt`
- `src/config/bunkershot3d_qualification.json` (lines 5)
- `src/config/impact_acceptance.json` (lines 12, 170)
- `src/config/impact_zone_readiness.json` (lines 117)
- `tests/config/bunkershot3d_qualification/test_bunkershot3d_qualification_ledger.py` (lines 132-137)
- `tests/shared_contracts/test_impact_interval_provider.py` (lines 36)

## Problem

Three ledgers record Tools revision `62e8cdbf…` as "the vendored pin". The repository pins `24d5a5bb…` in the
submodule gitlink, `requirements-tools.txt` and `Cargo.toml`. The test that `CLAUDE.md` describes as requiring "the
exact Tools pin" checks only that the value is 40 hex characters.

## Evidence

```text
$ git ls-tree HEAD vendor/
160000 commit 24d5a5bbf87ab040422ffcf1614e2b622fd6ea5c	vendor/ud-tools
```

`bunkershot3d_qualification.json:5`: `"tools_pin": "62e8cdbf9c9f5f8a43a0342059f825e8fa78f8e1"`.

`impact_acceptance.json:12` records `"tools": "24d5a5bbf87ab040422ffcf1614e2b622fd6ea5c"`, and the same file at
`:170` says "The pinned provider consumed here is 62e8cdbf… and the served bundle is verified against that exact
gitlink".

The test (`test_bunkershot3d_qualification_ledger.py:132-137`):

```python
def test_tools_pin_is_recorded(raw_ledger: dict[str, Any]) -> None:
    """The execution contract requires both exact revisions, not a floating main."""
    assert _SHA_PATTERN.match(raw_ledger.get("tools_pin", "")), (
```

`PINNED_PROVIDER_REVISION` at `test_impact_interval_provider.py:36` is defined and never used.

## Why It Is Wrong

Acceptance evidence such as "3 passed, `--tools-mode=vendored`, Windows / Python 3.13"
(`impact_zone_readiness.json:117`) was recorded against a provider revision the repository no longer consumes. The
ledger presents it as current.

## Impact

Provider-side evidence is one or more pin bumps stale without any signal. For BunkerShot3D, where Tools owns the
impact and flight runtime, the recorded pin is part of the qualification record.

## Fix Specification

1. Add a helper `read_tools_pin(repo_root)` that returns the revision from `requirements-tools.txt` (the
   `ud-tools @ git+…@<sha>` line) and asserts it equals the `rev` in `Cargo.toml`.
2. In `test_tools_pin_is_recorded`, assert `raw_ledger["tools_pin"] == read_tools_pin(REPO_ROOT)`. Where `.git` is
   available, also assert equality with `git ls-tree HEAD vendor/ud-tools`.
3. Add the same assertion for `impact_acceptance.json["reconciled_against"]["tools"]`.
4. Update `bunkershot3d_qualification.json:5` to the current pin. In `impact_zone_readiness.json:117` and
   `impact_acceptance.json:170`, either re-run the cited provider tests at the current pin and record the new
   result, or reword to "verified at historical pin 62e8cdbf…; not re-run at 24d5a5bb…" and set the criterion to
   `partial`.
5. Use `PINNED_PROVIDER_REVISION` in an assertion or delete it.

## Tests to Add

- A ledger whose `tools_pin` differs from `requirements-tools.txt` fails.

## Acceptance Criteria

- [ ] `grep -rn 62e8cdbf src/config` returns only text that calls it historical.
- [ ] The pin-equality test fails when `requirements-tools.txt` is bumped without the ledgers.

## Size and Dependencies

S. Re-running the provider tests needs the vendored submodule initialised.

---

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
