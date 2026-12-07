---
issue: 16371
summary: "Bumped rusqlite to 0.43 with the minimal bundled feature in ai_backend and upstream-codemap, which clears RUSTSEC-2026-0459 and removes the unused bundled-full attack surface. Added a blocking cargo audit job to ci-standard that is aggregated into the required quality-gate and is not conditioned on Rust files changing. That job found 12 pre-existing RustSec vulnerabilities across the 395-crate workspace that the rusqlite bump does not touch, so they are recorded as a dated, issue-tracked waiver baseline validated by a new checker that shares the pip-audit waiver rules; the gate stays green on the known baseline and still fails on any new advisory, any expired waiver, and any waiver for an advisory no longer reported, with clearing the baseline tracked in #16376. Switched every pip-audit invocation to the OSV advisory source, which surfaced mako 1.3.12 as the one real finding on both locks, and raised the Mako floor and lock pins to the patched 1.4.2 release. Extended the workflow silent-failure guard to cover cargo audit."
dl_state: "in_review"
next_step: "Independent exact-head review by another provider, then arm via automerge_guard."
title: "Phase 0 Dependency-Advisory Hardening"
branch: "lane/phase0-security-rm3193"
---
