# UD-R-17: Remove `black` From the Remaining Agent Instruction Files and Scan Them in the Formatter Check

| Field                    | Value                                                                       |
| ------------------------ | --------------------------------------------------------------------------- |
| Audit ID                 | `UD-R-17`                                                                   |
| Severity                 | Medium                                                                      |
| Category                 | docs-vs-code                                                                |
| Auditor Confidence       | Confirmed-By-Reading                                                        |
| Independent Verification | Not independently re-verified                                               |
| Domain                   | [UD-R](../domains/UD-R.md) — Findings Still Open From the 2026-10-16 Review |
| Suggested Issue Template | Bug                                                                         |
| Suggested Labels         | `bug`, `needs-triage`                                                       |
| Size                     | S                                                                           |
| Suggested Assignee       | Low-level agent                                                             |
| Wave                     | 2                                                                           |
| Depends On               | None                                                                        |
| Related                  | None                                                                        |
| Shares Files With        | None                                                                        |
| Owner Decision Needed    | No                                                                          |
| Prior Coverage           | F-UD-015 (Medium) — **partly fixed** (`.agent/` and `.gaai/` were removed)  |
| Baseline Commit          | `06eb3654b6e3`                                                              |

## Locations

- `.claude/skills/lint/SKILL.md` (lines 3)
- `CONTRIBUTING.md`
- `scripts/check_formatter_guidance.py`

## Problem

`CLAUDE.md` says the formatter is `ruff format` at 88 columns. Four instruction files that agents load
automatically still tell them to run `black .` / `black --check .`, and the `lint` skill tells them to "search
for `NotImplementedError` that should be implemented". The Kiro steering file is `inclusion: always`. The
consistency check does not look at any of these files.

## Evidence

`.claude/skills/lint/SKILL.md` lines 18-21 contain `black .`; line 50 `black --check .`.
`scripts/check_formatter_guidance.py` scans only the Makefile, the pre-commit configuration, the manual and
`CONTRIBUTING.md`.

## Why It Is Wrong

Two formatters with different output on the same tree produce diffs that fail the `ruff format --check` CI
step; an instruction to implement every `NotImplementedError` contradicts the repository's fail-closed
pattern for unqualified paths.

## Impact

Agent sessions that follow the skill reformat files with black and open PRs that fail the format gate, or
"implement" deliberately unimplemented branches.

## Fix Specification

1. In the four files replace `black .` with `python3 -m ruff format .` and `black --check .` with
   `python3 -m ruff format --check .`; remove `black` from the tool lists and descriptions (`SKILL.md:3`).
2. In `.claude/skills/lint/SKILL.md` delete the instruction to search for and implement
   `NotImplementedError`; replace it with "do not implement `NotImplementedError` branches as part of
   linting".
3. `scripts/check_formatter_guidance.py`: add `.claude/**/*.md`, `.kiro/**/*.md`, `.agents/**`, `.ai/**`,
   `.codex/**`, `.cursor/**`, `.gemini/**`, `.jules/**`, `.specify/**` to the scanned set, and fail on the
   regex `\bblack\b(\s+--check)?\s+\.` in any of them.

## Tests to Add

Extend the existing test for `check_formatter_guidance.py` (or add
`tests/unit/ci/test_formatter_guidance_agent_dirs.py`): a temporary `.claude/skills/x/SKILL.md` containing
`black .` makes the checker exit non-zero; the committed tree passes.

## Acceptance Criteria

- [ ] `grep -rnE "\bblack\b" .claude .kiro .agents .ai .codex .cursor .gemini .jules .specify` returns no formatter instruction.
- [ ] The formatter-guidance hook covers the agent directories.

## Size and Dependencies

S. Independent.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
