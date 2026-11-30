---
issue: 15849
summary: Deliver the regenerated sixteen-model legends bundle with tuned portraits, age-detail folds and period cap fit on current main.
dl_state: in_review
next_step: Independent non-Qwen exact-head review, then merge-queue auto-merge; owner inspects the head previews for likeness sign-off.
branch: qwen/15832-legends-final
paths:
  [
    src/config/player_appearance_presets.json,
    scripts/refresh_player_skins.py,
    src/shared/python/model_appearance,
    assets/player_models/legends,
    docs/development/legend-portrait-revision.tex,
  ]
---
