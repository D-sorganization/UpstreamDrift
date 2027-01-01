# Posed Torso Drape

Process the `static_<key>.json` / `mesh_<key>.npz` export described in
[`scripts/golfer/README.md`](../golfer/README.md) before the Blender draw step.
This is an appearance pass in metres, not a refit or a dynamics calculation.

Save `rest.npz` from the same exporter model's bind geometry, preserving skin
vertex ordering and its x-forward, y-lateral, z-up coordinate frame:

```python
import numpy as np

rest = {}
for name in ("shirt", "skin"):
    index = model.skin("body_skin_" + name).id
    start, count = model.skin_vertadr[index], model.skin_vertnum[index]
    rest["rest_" + name] = model.skin_vert[start:start + count].copy()
np.savez("rest.npz", **rest)
```

Use a fresh output directory. Copy the matching static and timeline files into
it, then write the mesh there (the command refuses existing outputs):

```sh
python3 -m scripts.showcase_package INPUT/static_iron.json INPUT/mesh_iron.npz rest.npz OUTPUT/mesh_iron.npz
blender -b --factory-startup --python-exit-code 11 -P scripts/golfer/bl.py -- OUTPUT iron keys 36
```

All frames are processed, including driver exports. Only shirt, trim and bind-chest skin move;
forearms cannot follow cloth just because a posed arm approaches the chest.
The eligibility mask uses rest-shape proximity within 30 mm and the existing
chest weights. It assumes an anatomical bind pose with arms outside the chest.
Other archive arrays, including club transforms and recorded ROM, are preserved.
`mesh_iron.json` records input/output digests and maximum shirt movement with
status `appearance-only-unvalidated`. It grants no package promotion or approval.
Rerun evaluated wrist/forearm, grip/contact, penetration/gap and ROM gates on the
actual output and record private acceptance privately before morning rendering.

Synthetic regression: `python3 -m pytest tests/unit/showcase_package -q`.
The near-chest forearm fixture checks cuff, contact and ROM gates; it does not
qualify real meshes or private packages.
