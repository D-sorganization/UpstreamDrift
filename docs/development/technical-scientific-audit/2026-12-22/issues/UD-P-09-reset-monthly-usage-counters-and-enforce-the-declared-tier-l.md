# UD-P-09: Reset Monthly Usage Counters and Enforce the Declared Tier Limits

| Field                    | Value                                                                                       |
| ------------------------ | ------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-P-09`                                                                                   |
| Severity                 | Medium                                                                                      |
| Category                 | implementation-bug                                                                          |
| Auditor Confidence       | Confirmed-By-Reading                                                                        |
| Independent Verification | Not independently re-verified                                                               |
| Domain                   | [UD-P](../domains/UD-P.md) — Backend API, Security, Deployment, CI and Test-Suite Integrity |
| Suggested Issue Template | Bug                                                                                         |
| Suggested Labels         | `bug`, `needs-triage`                                                                       |
| Size                     | M                                                                                           |
| Suggested Assignee       | Low-level agent                                                                             |
| Wave                     | 2                                                                                           |
| Depends On               | `UD-P-12`                                                                                   |
| Related                  | None                                                                                        |
| Shares Files With        | `UD-P-06`, `UD-P-12`                                                                        |
| Owner Decision Needed    | No                                                                                          |
| Prior Coverage           | None found.                                                                                 |
| Baseline Commit          | `06eb3654b6e3`                                                                              |

## Locations

- `src/api/auth/dependencies.py` (lines 82-126)
- `src/api/auth/models.py` (lines 100-102, 303-311)
- `src/api/auth/security.py` (lines 102-106, 490-523)

## Problem

Quota enforcement compares `users.*_this_month` counters with per-tier monthly limits and increments them atomically.
Nothing ever resets the counters, and there is no column recording which month they belong to. Four other declared
limits (`max_simulation_duration`, `max_video_length`, `concurrent_requests`, API-key `expires_at`) and the
`is_verified` flag are defined and returned by the API but never read by any enforcement code.

## Evidence

`src/api/auth/models.py:303-311`:

```python
SUBSCRIPTION_QUOTAS = {
    UserRole.FREE: UsageQuotas(
        api_calls_per_month=1000,
        video_analyses_per_month=5,
        simulations_per_month=10,
        max_simulation_duration=30,
        max_video_length=60,
        concurrent_requests=1,
    ),
```

Executed searches (repository-wide, excluding `tests/`, the model file and the migration):

```text
$ grep -rn "simulations_this_month\|video_analyses_this_month\|api_calls_this_month" --include=*.py --include=*.sql \
    --include=*.sh --include=*.yml . | grep -v "^./tests/\|^./vendor/\|/migrations/\|auth/models.py"
./src/api/auth/security.py:103:    "api_calls": User.api_calls_this_month,
./src/api/auth/security.py:104:    "video_analyses": User.video_analyses_this_month,
./src/api/auth/security.py:105:    "simulations": User.simulations_this_month,
./src/api/auth/security.py:119:    "api_calls": "api_calls_this_month",
./src/api/auth/security.py:120:    "video_analyses": "video_analyses_this_month",
./src/api/auth/security.py:121:    "simulations": "simulations_this_month",
./src/api/auth/security.py:583:        api_calls_used = int(user.api_calls_this_month)
./src/api/auth/security.py:584:        video_analyses_used = int(user.video_analyses_this_month)
./src/api/auth/security.py:585:        simulations_used = int(user.simulations_this_month)
$ grep -rn "max_simulation_duration\|max_video_length\|concurrent_requests" src --include=*.py | grep -v "auth/models.py"
(no output)
$ grep -rn "expires_at" src/api --include=*.py | grep -v "migrations/"
src/api/auth/models.py:149:    expires_at = Column(DateTime(timezone=True), nullable=True)
src/api/auth/models.py:171:    expires_at = Column(DateTime(timezone=True), nullable=False)
src/api/auth/models.py:257:    expires_at: datetime | None = None
$ grep -rn "is_verified" src/api --include=*.py | grep -v "migrations/"
src/api/auth/models.py:90:    is_verified = Column(Boolean, default=False, nullable=False)
src/api/auth/models.py:208:    is_verified: bool
src/api/database.py:249:                is_verified=True,
src/api/routes/auth.py:67:        is_verified=False,  # Email verification required
```

The only writers of the counters are `consume_quota` / `refund_quota` (`src/api/auth/security.py:490-523`).

Refutation attempts: I looked for a scheduled job, Alembic data migration, SQL script or admin endpoint that zeroes the
counters; none exists. `SimulationRequest` caps duration at a global `MAX_SIMULATION_DURATION`, not per tier.

## Why It Is Wrong

A counter named `simulations_this_month` compared with `simulations_per_month` implements a lifetime cap. A FREE user
is permanently locked out after 10 simulations or 5 video analyses, while the same user may run a 300-second
simulation that the tier table says is limited to 30 seconds.

## Impact

In cloud mode: paying or free users hit a permanent 429/quota error after their first month's allowance; advertised
tier differences in duration, video length and concurrency do not exist; API keys cannot be issued with an expiry;
unverified e-mail accounts have full access. None of this affects local desktop mode.

## Fix Specification

1. Add `usage_period_start` (`Date`, non-null, default first day of current UTC month) to `users` with an Alembic
   revision. In `UsageTracker._apply_quota_delta`, perform the reset inside the same bounded `UPDATE`: when
   `usage_period_start` is older than the current UTC month start, set all three counters to zero and the period to
   the current month before applying the delta. Keep it a single atomic statement per dialect (PostgreSQL and SQLite).
2. Enforce `max_simulation_duration` in the simulation quota dependency (compare `request.duration` with the tier
   limit → 403 with the limit named), `max_video_length` where video metadata is first known, and
   `concurrent_requests` with a per-user in-process semaphore (document that it is per worker).
3. Check `APIKey.expires_at` in `_lookup_api_key_by_prefix`/`_lookup_cached_api_key`
   (`src/api/auth/dependencies.py:82-126`) and accept an optional expiry in `APIKeyCreate`.
4. Either gate non-auth routes on `is_verified` or remove the "Email verification required" comment and field from
   responses; do not leave a flag that implies a control.
5. Do **not** reset counters from a background thread or at process start; restarts must not grant quota.

## Tests to Add

- `tests/unit/api/test_usage_period_reset.py`: consume to the limit, move `usage_period_start` one month back,
  assert the next `consume_quota` succeeds and counters read 1; concurrent consumption across the boundary never
  exceeds the limit (two sessions).
- Tests for duration limit per tier, expired API key rejection, and the Alembic upgrade/downgrade of the new column.

## Acceptance Criteria

- [ ] A user at the limit in month N can consume in month N+1 without manual intervention.
- [ ] A FREE user's 31-second simulation request is rejected with the tier limit in the message.
- [ ] An API key past `expires_at` returns 401.

## Size and Dependencies

M. Needs a migration; coordinate with UD-P-12.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
