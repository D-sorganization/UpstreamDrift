---
issue: 16719
summary: "Head identity seals the neck: face_weights is zero on every vertex the exported head base (narrow_head_base) moves, the seal follows its sloped jaw line and flat floor, and HeadIdentity rejects any delta that carries a vertex into the seal; largest_safe_scale and IdentityBoundary.sealing_hold added."
next_step: "Wire the bounded identity into head_visual/build_head_parts and check the posed plus/minus 1.4 rad neck in MuJoCo; jaw-open stays blocked."
title: "Neck Seal for the Bounded Head Identity"
branch: "claude/16719-neck-seal"
---
