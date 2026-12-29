---
issue: 17900
summary: "Export marker positions, timestamps, units, frame and visibility in a model-independent NumPy archive for MuJoCo sites. The writer refuses non-metre calibrations and samples that collapse in float64, and publishes atomically without following symlinks."
next_step: "Use the registered mujoco_sites sink from the converter under #17898."
branch: "codex/17900-site-trajectories"
---
