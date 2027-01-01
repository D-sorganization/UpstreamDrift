---
issue: 18296
summary: "Record the grip posterior follow-up: noise-scaled held-out RMS margins, prior-independent gross-frame screening, optional independent reference verification, and exact shaft swing-twist face priors."
dl_state: "in_review"
next_step: "Independent exact-head review of PR #18424; only an independent reviewer may arm after acceptance and green checks."
branch: "agy/18296-grip-followup"
---

## Handoff

- PR: #18424. Branch: `agy/18296-grip-followup`.
- Modeling source commit: `ed0fcc60881bbedf765adf6ab9ea347bb06a7950`
  (`google/gemini`). The repair commit is recorded in the PR handoff comment.
- This repair adds the missing change fragment; the existing modeling source
  and synthetic tests are unchanged.
- Validation: the existing freshness gate returned `needs_update=true` before
  this fragment and `needs_update=false` afterward. The synthetic grip-posterior
  and freshness tests passed, as did the required unit scope in `tests/unit/dbc`,
  `tests/unit/core`, and `tests/unit/utils` (expected platform and collated-fragment
  skips). Ruff lint and format, scoped mypy, and design-manual governance passed.
- Validation environment: sparse checkout; Tools source extracted from the exact
  pinned local Git object `44c89cc67d41a9e1ed64788589e98a5244f7507f`. No physical
  or render acceptance is claimed. The required `scripts.pre_pr` module is absent
  from this branch; normal commit and push hooks remain mandatory.
- Blocker and next step: independent review at the final pushed head, followed
  by independent arming after green checks. Authoring and repair lanes must not
  review, arm, or merge.
