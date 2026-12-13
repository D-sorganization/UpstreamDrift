---
issue: 15776
summary: "WP-2 MuJoCo/MyoSuite adapter audit: derive the ground-reaction support-plane height from the model's plane geoms instead of assuming z=0, so a stance on a mat, block or lowered lie no longer reports its CoP on a plane it never touched (measured 0.31 m off for a 0.3 m deck under a 6 N shear, 154% of foot length); no height is claimed when the scene has no single horizontal support plane, an explicit height still overrides, and the contact-frame rotation, condim>=4 couple, geom-order sign and static-equilibrium behaviour are pinned by tests"
---
