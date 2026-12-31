---
issue: 18074
summary: "MuJoCo inverse-dynamics validation now replays torques through constrained forward dynamics on a copied state, so weld and contact forces no longer appear as false acceleration errors. Stale actuator activations are ignored, and boolean, non-finite, non-unit-quaternion or overflowing cases fail explicitly."
---
