# UD-R-10: Make `CLAUDE.md` Tell the Truth About F401/F841 and Ratchet the Real Violation Count

| Field                    | Value                                                                                 |
| ------------------------ | ------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-R-10`                                                                             |
| Severity                 | Medium                                                                                |
| Category                 | docs-vs-code                                                                          |
| Auditor Confidence       | Confirmed-Reproduced                                                                  |
| Independent Verification | Not independently re-verified                                                         |
| Domain                   | [UD-R](../domains/UD-R.md) — Findings Still Open From the 2026-10-16 Review           |
| Suggested Issue Template | Bug                                                                                   |
| Suggested Labels         | `bug`, `needs-triage`                                                                 |
| Size                     | S                                                                                     |
| Suggested Assignee       | Low-level agent                                                                       |
| Wave                     | 2                                                                                     |
| Depends On               | None                                                                                  |
| Related                  | `UD-R-15`                                                                             |
| Shares Files With        | `UD-G-12`, `UD-P-05`, `UD-R-11`, `UD-R-15`                                            |
| Owner Decision Needed    | No                                                                                    |
| Prior Coverage           | F-UD-004 (High) — **partly fixed**: #16536 → PR #16562 corrected the `pyproject.toml` |
| Baseline Commit          | `06eb3654b6e3`                                                                        |

## Locations

- `CLAUDE.md` (lines 231-235)
- `pyproject.toml` (lines 567-568, 567-571, 579)
- `scripts/ci/check_error_handling_ratchet.py`
- `scripts/config/error_handling_baseline.json`

## Problem

The binding contributor policy says three lint rules are enforced and "no longer in `extend-ignore`". Two of
them are in `extend-ignore` on the line below the comment that now admits it. The ratchet that is supposed to
hold the line counts `# noqa` comments, not violations, so the real number grew by 24 % since the review while
the ratchet reports an improvement.

## Evidence

`CLAUDE.md:231-235`:

```
Lint rules enforced (no longer in `extend-ignore`):

- `BLE001` — blind `except Exception`
- `F841` — unused local variable
- `F401` — unused import (use `__all__` or redundant-alias `import X as X`)
```

`pyproject.toml:567-568` and `:579`:

```
# Reconciled (#16536): BLE001, F841 and F401 are NOT globally enforced yet.
# - F841/F401 stay in extend-ignore below: 1811 sites repo-wide at the
...
extend-ignore = ["E501", "C901", "E402", "I001", "SIM118", "SIM105", "SIM117", "PLE0604", "SIM102", "SIM113", "PERF403", "F841", "F401",
```

Measured (ruff 0.16.9, repo root,
`ruff check . --no-cache --extend-select F401,F841 --config 'lint.extend-ignore=[]' --statistics`):
**F401 1,702, F841 141** (review: 1,372 and 123). The ratchet meanwhile prints
`IMPROVED noqa_F401: was 711, now 216 (-495)` (`python3 scripts/ci/check_error_handling_ratchet.py`).

## Why It Is Wrong

Two authoritative files contradict each other, and the metric being ratcheted (suppression comments) moves
opposite to the quantity it stands for (violations).

## Impact

Agents read `CLAUDE.md` as binding and assume unused imports/locals are caught. Dead locals in numerical code
(an assigned-but-unused intermediate is a common symptom of a formula edit that dropped a term) go unreported.

## Fix Specification

1. `CLAUDE.md:231-235`: replace the list with: "`BLE001` is enforced outside the per-file ignores in
   `pyproject.toml`. `F841` and `F401` are **not** enforced globally (they are in `extend-ignore`, #16536);
   files you touch must be clean under `ruff check --select F841,F401 <files>`; the repo-wide count may not
   grow (see `violations_F401` / `violations_F841` in `scripts/config/error_handling_baseline.json`)."
2. `scripts/ci/check_error_handling_ratchet.py`: add two measured counters, `violations_F401` and
   `violations_F841`, obtained by running
   `ruff check . --no-cache --select F401,F841 --config 'lint.extend-ignore=[]' --output-format json` and
   counting by `code`. Seed the baseline with the values measured on the PR's base commit (expected near
   1,702 and 141). Fail when either is above baseline; print the new value when below and require the baseline
   to be lowered in the same PR (see UD-R-15 for the shrink rule).
3. Do not remove `F401`/`F841` from `extend-ignore` in this PR and do not mass-add `# noqa`.

## Tests to Add

`tests/unit/ci/test_error_handling_ratchet_violation_counts.py`: run the checker's counting function on a
temporary directory with one unused import and one unused local → `{"violations_F401": 1, "violations_F841": 1}`;
baseline 0 → non-zero exit; baseline 1 → zero exit.
`tests/unit/repo_hygiene/test_claude_md_lint_claims.py`: parse `[tool.ruff.lint] extend-ignore` from
`pyproject.toml`; assert that no rule code present there appears in a `CLAUDE.md` section headed "Lint rules
enforced".

## Acceptance Criteria

- [ ] `CLAUDE.md` no longer lists F841/F401 as enforced.
- [ ] The ratchet fails on a branch that adds an unused import without a `noqa`.
- [ ] Both tests pass.

## Size and Dependencies

S. Do together with UD-R-15.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
