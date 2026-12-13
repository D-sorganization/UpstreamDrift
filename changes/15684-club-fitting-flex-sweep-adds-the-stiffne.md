---
issue: 15684
summary: "club-fitting flex sweep runs a stiffness-scale axis and keys every sweep row by its label"
---

The flex sweep now takes `stiffness_scales` (default `(1.0,)`, so a sweep given none writes the
same rows and the same `flex_sweep.json` keys as before). Each row's identity is its label: the
flex rating alone at unity scale, otherwise `Stiff x0.90`. The CLI, the shaft report and the flex
comparison key their bend traces, ball flights and impact shaft shapes by that label, so two
scales of one rating no longer overwrite each other. This makes the `club_fitting.flex_sweep`
feature-parity claim ("every flex rating and stiffness scale") true in code; the registry entry
and the #16492 freeze test already pinned it. A scale that is not finite and positive stays
refused by `club_shaft_chain.build_shaft_chain`, the boundary that already owns that rule.
