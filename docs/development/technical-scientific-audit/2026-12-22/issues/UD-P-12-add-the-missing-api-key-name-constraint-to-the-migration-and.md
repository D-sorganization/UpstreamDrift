# UD-P-12: Add the Missing API-Key Name Constraint to the Migration and Make Drift Checks See CHECK Constraints

| Field                    | Value                                                                                       |
| ------------------------ | ------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-P-12`                                                                                   |
| Severity                 | Low                                                                                         |
| Category                 | implementation-bug                                                                          |
| Auditor Confidence       | Confirmed-By-Reading                                                                        |
| Independent Verification | Not independently re-verified                                                               |
| Domain                   | [UD-P](../domains/UD-P.md) — Backend API, Security, Deployment, CI and Test-Suite Integrity |
| Suggested Issue Template | Bug                                                                                         |
| Suggested Labels         | `bug`, `needs-triage`                                                                       |
| Size                     | S                                                                                           |
| Suggested Assignee       | Low-level agent                                                                             |
| Wave                     | 2                                                                                           |
| Depends On               | None                                                                                        |
| Related                  | `UD-P-09`                                                                                   |
| Shares Files With        | `UD-P-09`                                                                                   |
| Owner Decision Needed    | No                                                                                          |
| Prior Coverage           | None found.                                                                                 |
| Baseline Commit          | `06eb3654b6e3`                                                                              |

## Locations

- `.github/workflows/ci-standard.yml` (lines 617)
- `docs/operations/database.md` (lines 34-35)
- `scripts/check_alembic_drift.py`
- `src/api/auth/models.py` (lines 124-130)

## Problem

The ORM model declares a CHECK constraint `api_key_name_length` on `api_keys`. The only Alembic revision creates the
table with `non_negative_usage_count` only. Development databases are built with `create_all()` (constraint present);
production databases are built by Alembic (constraint absent), and production startup refuses to use `create_all()`.

## Evidence

`src/api/auth/models.py:124-130`:

```python
    __table_args__ = (
        CheckConstraint("usage_count >= 0", name="non_negative_usage_count"),
        CheckConstraint(
            f"length(name) >= 1 AND length(name) <= {API_KEY_NAME_MAX_LENGTH}",
            name="api_key_name_length",
        ),
    )
```

`grep -n "api_key_name_length" src/api/migrations/versions/*.py` → no output. The migration's `api_keys` table
(lines 80-106) lists a single `sa.CheckConstraint("usage_count >= 0", name="non_negative_usage_count")`.

The drift helper "delegates to Alembic autogenerate checking" (`docs/operations/database.md:34-35`); Alembic's
autogenerate documentation lists CHECK constraints among the changes it does not detect, which is consistent with CI
(`ci-standard.yml:617`) being green while the constraint is missing.

## Why It Is Wrong

The model comment calls the constraint "defense-in-depth … so a bypassed/changed Pydantic layer cannot silently
truncate" (`src/api/auth/models.py:120-122`). In the only environment where that defence matters it does not exist,
and the tool meant to detect schema drift cannot see this class of difference.

## Impact

Small today (the Pydantic model enforces the same bound). It demonstrates that tests run against a different schema
than production and that CHECK-constraint drift is invisible, which becomes material when UD-P-09 adds columns and
constraints.

## Fix Specification

1. Add a new Alembic revision (do not edit the initial one) that creates `api_key_name_length` on `api_keys` with
   `op.create_check_constraint` (use `batch_alter_table` for SQLite), with a matching downgrade.
2. Extend `scripts/check_alembic_drift.py`: after autogenerate, upgrade an empty database to head, reflect CHECK
   constraints with `inspect(engine).get_check_constraints(table)`, and compare names with those in
   `Base.metadata`; exit non-zero on any difference.
3. Do **not** switch production to `create_all()`.

## Tests to Add

- `tests/integration/test_alembic_round_trip.py`: assert the set of CHECK-constraint names after `upgrade head`
  equals the set declared in metadata for every table, on PostgreSQL and SQLite.

## Acceptance Criteria

- [ ] After `upgrade head`, inserting an API key with a 256-character name fails at the database on PostgreSQL.
- [ ] Removing a `CheckConstraint` from a migration makes the drift script fail.

## Size and Dependencies

S. Land before UD-P-09's migration.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
