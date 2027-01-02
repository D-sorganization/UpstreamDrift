---
issue: 18524
summary: "Fix Parallel Limb Placement, Per-Side Ankle Stations, and Finite Positive Overlay Geometry"
---

PR 18548 repairs the three P2 findings from review 6588984655. Placement chooses
a numerically stable fallback for parallel limb axes, uses each side's ankle
station, and rejects invalid dimensions, coordinates and directions. Fixtures
and renderer inputs are synthetic. The calculation reference records the basis,
foot offset, acceptance criteria and remaining scientific/visual limitations.

TDD evidence: five parallel-arm cases failed before their correction; the
asymmetric-foot test then failed before its correction; 54 invalid-input cases
failed their exception contracts before validation was added. The affected
geometry and minimum unit scope passed: 302 passed, one skipped, 903 deselected.
Full Ruff lint and format checks passed. Design-manual structural governance
passed with release status `inventory-partial`. `scripts.pre_pr` is absent in
this branch, so that entry point could not run.

Branch: `claude/inertia-overlays-18524`. The repair commit is the commit adding
this fragment; the exact SHA and final hook results are recorded on PR 18548.
Next step: independent review of the pushed head. This repair lane does not
approve, merge, or arm the PR.
