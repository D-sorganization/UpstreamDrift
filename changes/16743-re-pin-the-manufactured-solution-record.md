---
issue: 16743
summary: "Re-pin the manufactured-solution record's governed source digest, which 3aa1595f12 committed against an uncommitted draft of `from_de_leva.py` and which kept CI Optional Stack red for ten consecutive scheduled runs (#16743), and move the pin-currency check into the unit lane so the pull request that breaks a pin fails instead of the schedule."
next_step: "Watch one scheduled CI Optional Stack run go green; CI Standard and Heavy Integration Tests stay under #16743 until their own lanes report."
branch: "fix/16743-manufactured-source-pin-currency"
paths: "docs/research/proximal_distal_energy_transfer/data/articulated_manufactured_solution.json,docs/research/proximal_distal_energy_transfer/CHECKSUMS.sha256,docs/research/proximal_distal_energy_transfer/release_manifest.json,docs/research/proximal_distal_energy_transfer/data/claim_evidence_manifest.json,tests/ci/test_articulated_manufactured_source_pin_currency_red.py"
---

`data/articulated_manufactured_solution.json` pins each governed input module by
SHA-256 so a reader can tie the published residuals to the source that produced
them. Commit `3aa1595f12` added `src/shared/python/anthropometrics/estimators/from_de_leva.py`
to that register and committed the record in the same change, but the pinned
digest matches no blob of that path in the repository's whole history — the
record was generated from a draft that a formatting pass rewrote before the
commit. No measurement is affected: the optional-stack rolling lane's own
comparison reported `source_sha256` as the only semantic difference from the
committed authority record, so the recorded residuals still describe the tree.

The repair re-points that one digest at the committed bytes and updates the three
release-bundle references that carry the record's digest
(`CHECKSUMS.sha256`, `release_manifest.json`, `data/claim_evidence_manifest.json`);
the record keeps its byte size.

The reason this festered for ten scheduled runs instead of failing once: the only
test that compared the pins with the tree lived in `tests/research`, which the
required PR lanes do not run. `tests/ci/test_articulated_manufactured_source_pin_currency_red.py`
is `unit`-marked and reuses `governed_source_sha256()`, so a future edit to any
governed input now reds the pull request that makes it.

