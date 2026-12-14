---
issue: 15920
summary: "Validate the twelve-golfer catalog contract before delivery export"
dl_state: "in_review"
next_step: "Open the PR and await independent review"
branch: "feat/15920-golfer-validation-harness"
paths: "src/shared/python/model_appearance/player_catalog_validation.py,tests/unit/model_appearance/test_player_catalog_validation.py,scripts/prepare_golfer_delivery.py,docs/development/golfer-delivery.md"
---

Harness validates the epic roster, public https receipts, uncertainty notes, schema-valid appearances, unique appearance names and the no-unsourced-mass-prior rule; prepare_golfer_delivery rejects invalid entries before export.
