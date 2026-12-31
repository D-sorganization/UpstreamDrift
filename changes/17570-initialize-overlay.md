---
issue: 17570
summary: "Initialize kinetic-energy scene arrows before drawing axes and plate outlines so reused slots cannot retain stale material or mesh references."
branch: "codex/17570-initialize-overlay"
paths: "src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/ke_globe_scene.py,tests/unit/engines/mujoco/test_ke_globe_connectors.py"
---
