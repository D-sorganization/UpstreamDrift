---
issue: 16054
summary: "Ghost force arrows and torque arcs hidden behind the body so MuJoCo exports stop blinking them"
---

The overlay data on `driver_v2_bundle.npz` was already smooth after #16061 and #16294; the remaining blink was depth occlusion. The MuJoCo worker now re-renders the frame's arrows and arcs alone and blends them over the frame at `occluded_glyph_alpha` (0.7, in `arrow_style_settings.json`; 0 turns the pass off).
