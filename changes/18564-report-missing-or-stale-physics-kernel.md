---
issue: 18564
summary: "Report a missing or stale upstream_physics kernel with the exact install step and check revision against crate version"
---

`rust_kernel.INSTALL_STEP` is the single install instruction quoted by kernel
errors, the Ball Flight Simulator on open, and `verify_installation.py`, which
now fails on a missing or stale kernel (`--allow-missing-kernel` for lanes that
build no wheel). `scripts/ci/check_physics_revision.py` checks the Python and
crate revisions and requires a newer crate version for a new revision, using
`rust_core/upstream-physics/physics_revisions.json`. CI also compares the change
with its base commit (`--base-ref`), so rewriting the ledger cannot reuse a
wheel version.
