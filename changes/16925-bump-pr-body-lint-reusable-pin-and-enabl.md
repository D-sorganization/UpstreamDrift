---
issue: 16925
summary: "Replace the private reusable PR body lint call with a vendored base-commit caller that reports one typed policy result and bounds its own diagnostics"
dl_state: "in_review"
next_step: "Vendor shared_scripts/pr_closing_ref.py and shared_scripts/pr_closes_check.py onto main, then a real run must report typed verdicts (including a negative case) before #16925 closes; the owner-gated flip to required follows the measured baseline."
branch: "feat/upstreamdrift-16925-slice-3044"
---
