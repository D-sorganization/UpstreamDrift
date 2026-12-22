---
issue: 17011
summary: "Tighten the heavy-shard contribution test's rationale and pin its no-interpolation invariant; record why per-shard collected-set parity is not asserted"
branch: "lane/ud17011-heavy-guard-tighten"
---

Two non-blocking findings from the exact-head review of #17002 (`6443074923`).

Item 1: `test_contribution_counts_only_the_allowlisted_hit_tables` claimed the
`"drop table x"` decoy would raise if it were interpolated. That condition is not
reachable — `_contribution` counts a fixed tuple of literal table names, and
`sqlite_master` is read only to decide membership (`if table in tables`), never to
compose SQL. The docstring now says the decoy guards a hypothetical
future table-list loop, and the reading is enforced rather than asserted in prose
by the new `test_contribution_never_interpolates_a_table_name`, which rejects an
f-string, `%`/`+` composition, `.format()`, or a `table`/`tables` name in any
`execute` argument of `_contribution`.

Item 2 (collected-set parity) is rejected with the reason recorded in the module
docstring: the only manifest that exists before a shard run is the nine-identity
`requires_gl` set, which `--require-node` already turns red when a row is missing
from the report; and a fixed collected-*count* floor is not a stable denominator
because it moves with the installed optional engines (run 50777975578's GL report
is 9 pinned cases plus 19 optional-engine module rows). A parity check a shard
cannot satisfy by installing another engine needs a tree-derived manifest, which
is a separate change.
