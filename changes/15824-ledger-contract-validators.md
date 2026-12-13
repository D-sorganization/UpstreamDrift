---
issue: 15824
summary: "Land the #15824 counterfactual ledger contract kernel: strict finite float64 scalar, vector, matrix and SPD mass-matrix validators that reject booleans before coercion and return immutable defensive copies"
title: "Counterfactual Ledger Contract Validators"
owner: "@D-sorganization/core-maintainers"
branch: "qwen/16624-counterfactual-slice"
---

Slice 1 of the #15824 WP-0 split requested on PR #16624. Consumers (ledger, wrench, rollout and bundle dataclasses) land in the follow-up slices and import these helpers from src.shared.python.analysis.ledger_types.
