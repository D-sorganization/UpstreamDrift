---
issue: 15786
summary: "WP-1 (public half): pinned capture-O SubjectProfile seam with fail-closed lookup and de Leva body-mass closure; CMU Subject 64 profile stays open pending a stature measurement"
owner: "ogl-qwen-ud-15837"
branch: "feat/15786-subject-profile-registry"
---

Branch feat/15786-subject-profile-registry. Adds src/shared/python/motion_matching/subject_library.py plus 15 unit tests and a divergence-inventory shard fragment. Verified: pytest 15/15, ruff check+format, pre-commit mypy (pre-push), direct bandit, code_quality_check, divergence_inventory --check, 24 neighbouring capture-registry/hygiene tests. Not run locally: full unit-test-gate shards, bandit through the pre-commit env (exceeded a 10-minute ceiling on this host; direct bandit was clean). Remaining on #15786 WP-1: the CMU Subject 64 height/mass profile is deliberately NOT pinned - measured CMU ASF bone lengths disagree with marker-pair spans by 27x-88x across segments, so any stature typed here would be fabricated; the CMU 44-marker-to-Tour-label map is likewise left open because the Tour label semantics are not documented anywhere in-repo.
