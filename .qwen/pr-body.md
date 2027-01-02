## Summary

- **Sculpted folded polo collar.** The fold was a two-step corner; it is now a half turn of `fold_m` sampled in five steps, and the leaf stands `flare_m` off the chest midway down before easing back to the clearance at its hem, so the points settle over the clavicle instead of hugging the shirt.
- **The collar stays one piece when posed.** Its skin weights were the shirt's per station, whose neck share jumps around the ring; they are now evened along the ring (as the belt's already were). Its self-crossings at the top of the backswing drop from 68 to 0.
- **One self-intersection counter.** It moves from the hand audit into `mesh_penetration.count_self_intersections`, so the collar tests reuse it instead of duplicating the sweep.
- **Close-up stills** at `docs/development/full_body_models/evidence/golfer_attire/collar_closeups/` (front, three-quarter, side; address to finish) with a receipt, drawn by `render_collar_closeups.py`.

Changed lines: 12 files, +431 / -100 (including the render script and the stills' receipt).

## Verification

- `python -m pytest tests/unit/model_appearance/test_body_skin_trim.py tests/unit/model_appearance/test_body_skin_placket.py tests/unit/model_appearance/test_body_skin_attire.py -q -n 0` - pass (28 + 49)
- `python -m pytest tests/unit/motion_matching/test_mujoco_body_attire_17211.py -q -n 0` - pass
- `python -m pytest tests/unit/model_appearance/hand_backends/test_hand_backend_adversarial_15447.py -q -n 0` - pass (same XFAIL set before and after the counter move)
- `python -m ruff check` and `ruff format --check` on the touched files - pass
- mypy did not run locally: this host's numpy 2.x stubs need a target of 3.12 or later while the repo targets 3.11, and the 3.12 workaround hits a mypy internal error serialising its cache. The CI quality-gate is the authoritative mypy run.

## Visual QC

The stills are committed for the visual pass. A real MuJoCo 3D render is not available on this host (`MUJOCO_GL=egl` is not a value this Windows build accepts), and this agent cannot inspect images, so the `visual-qc-gate` verdict is left to a reviewer with vision. What is checked numerically: the collar is a watertight ring with outward faces, every vertex clears shirt and body at rest, it crosses neither itself at rest nor at any of the five swing keyframes, and no step of its fold turns by more than 45 degrees.

## Known limits

- At the extreme top-of-backswing pose the stand still overlaps the neck skin by about 1 mm (the hem overlaps the shirt by under 1 mm). The stand follows the shirt's weights, so it cannot follow the head's share; closing that needs the trim to take the neck's group weights, a separate change.
- A ribbed-knit normal map is not expressible in the MuJoCo export: a MuJoCo skin has no texture coordinates (see the `texture` source in `attire_settings.json`). The collar keeps the shirt's plain material; the rib belongs to the Blender showcase.

Spec: changes/17985-sculpted-folded-polo-collar-a-rolled-hal.md
Closes #17985
Model: subq/subq-savant-1.4
