# UD-R-19: Add a Dangling-Reference Check for Documentation

| Field                    | Value                                                                       |
| ------------------------ | --------------------------------------------------------------------------- |
| Audit ID                 | `UD-R-19`                                                                   |
| Severity                 | Medium                                                                      |
| Category                 | docs-vs-code                                                                |
| Auditor Confidence       | Confirmed-Reproduced                                                        |
| Independent Verification | Not independently re-verified                                               |
| Domain                   | [UD-R](../domains/UD-R.md) — Findings Still Open From the 2026-10-16 Review |
| Suggested Issue Template | Bug                                                                         |
| Suggested Labels         | `bug`, `needs-triage`                                                       |
| Size                     | M                                                                           |
| Suggested Assignee       | Low-level agent                                                             |
| Wave                     | 2                                                                           |
| Depends On               | None                                                                        |
| Related                  | None                                                                        |
| Shares Files With        | `UD-D-09`, `UD-F-13`, `UD-P-03`, `UD-P-04`, `UD-P-05`                       |
| Owner Decision Needed    | No                                                                          |
| Prior Coverage           | F-UD-023 (Medium) — **still present**, larger (541 MB → 681 MB)             |
| Baseline Commit          | `06eb3654b6e3`                                                              |

## Locations

- `.github/workflows/ci-standard.yml`

## Problem

Documentation cites repository paths that no longer exist: 576 dangling references in 146 of 1,716 Markdown
files (8,729 path references scanned). The docs-currency workflow is advisory. `docs/` also holds 2,284 JSON,
1,126 PNG, 250 `.gz`, 170 PDF and 169 `.npz` files, 28 of them over 5 MB (see UD-R-36 for the storage side).

## Evidence

Scan: every back-ticked or link-target token in tracked `*.md` that looks like a repository path
(`src/…`, `tests/…`, `scripts/…`, `docs/…` with a file extension) was tested with `os.path.exists`. The two
most frequent missing targets are named above; `impact_model.py` is now a package
(`src/shared/python/physics/impact_model/`).

## Why It Is Wrong

A procedure or evidence pointer that names a file which is not there cannot be followed or checked. `AGENTS.md`
calls a stale line "a defect".

## Impact

Readers and agents following runbooks hit missing files; evidence trails for claims (feature parity, impact
model) point nowhere.

## Fix Specification

1. Add `scripts/ci/check_doc_path_references.py`: walk tracked `*.md` outside `docs/development/DEVELOPMENT_LOG*`
   and outside dated review/assessment folders (historical records), extract path-like tokens with the regex
   `` `((?:src|tests|scripts|docs|manuals|rust_core)/[\w./\- ]+\.\w+)` `` plus Markdown link targets, and
   report those that do not exist.
2. Commit `scripts/config/doc_path_reference_baseline.json` with the current dangling set; fail on any
   dangling reference not in the baseline, and on a baseline entry that has become valid or disappeared
   (shrink-only).
3. Fix the two high-count cases immediately: replace `tests/config/feature_parity/test_feature_parity_registry.py`
   and `src/shared/python/physics/impact_model.py` with the current paths in all citing files.
4. Wire the checker into the existing docs hook stage in `.pre-commit-config.yaml` and `ci-standard.yml`.

## Tests to Add

`tests/unit/ci/test_check_doc_path_references.py`: a temporary tree with one valid and one dangling
reference → the checker reports exactly the dangling one; with it in the baseline → exit 0; after the file is
created → exit non-zero ("baseline entry is now valid; remove it").

## Acceptance Criteria

- [ ] New dangling references fail CI.
- [ ] Baseline is at most 503 entries (576 minus the 73 references to the two paths above).

## Size and Dependencies

M. Independent.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
