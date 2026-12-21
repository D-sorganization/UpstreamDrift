---
issue: 16925
summary: "Replace the private reusable PR body lint call with a vendored base-commit caller that reports one typed policy result and bounds its own diagnostics"
dl_state: "in_review"
next_step: "The closes-link modules are vendored in this PR; after merge a real pull_request run must report typed verdicts (including a negative case) from the base tree before #16925 closes, and the owner-gated flip to required follows the measured baseline."
branch: "feat/upstreamdrift-16925-slice-3044"
---
