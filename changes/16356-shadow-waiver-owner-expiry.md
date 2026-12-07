---
issue: 16356
summary: "scripts/config/shadow_modules.yaml now names a CODEOWNERS-backed owner for every shadow waiver, and tests/unit/repo_hygiene/test_no_shadow_of_tools_shared.py fails closed when a waiver is unowned, when its owner is not listed in .github/CODEOWNERS, or when its sunset_date sits more than 90 days out, so renewing a shadow waiver costs the same deliberate review as granting one (Repository_Management#3193 Phase 0)."
dl_state: "in_review"
next_step: "Independent exact-head review, then arm through the merge queue."
title: "Shadow-Module Ledger Waivers Are Now Owned and Time-Boxed"
owner: "@D-sorganization/core-maintainers"
branch: "chore/16356-shadow-waiver-owner-expiry"
paths: "docs/shared_tools/README.md"
---
