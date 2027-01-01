# Golfer Rendering and Wrist Checks

Use the mirrored full-body model described in the
[frame map](../../docs/motion_pipeline/wrist_frame_map.md). Supply a kinematic
driver with MuJoCo model and data (`m`, `d`), address index `kn[0]`, integer
impact index `I`, world clubface positions `r["face"]` in metres, interpolation
`val(array, frame)` and `pose(frame)` that updates body, joint and geom transforms.
Pass fractional contact separately. Use a fresh directory per export because
Blender resumes existing PNGs. Keep model, timeline and outputs outside Git.

```python
import json
import numpy as np
from scripts.golfer.poses import Golfer

def export(driver, contact, timeline, directory, key):
    actor = Golfer(driver, contact)
    us = [f["u"] for f in timeline["frames"]]
    directory.mkdir(parents=True, exist_ok=True)
    actor.audit(directory / f"{key}.csv", us)
    v, x, r = zip(*(actor.at(u) for u in us), strict=True)
    np.savez(directory / f"mesh_{key}.npz", V=v, X=x, R=r, us=us, O=actor.O)
    (directory / f"static_{key}.json").write_text(json.dumps(actor.static()))
    (directory / f"tl_{key}.json").write_text(json.dumps(timeline))
```

Supply `frames` with sample index `u` and course-frame `ball` XYZ in metres,
`keys` as frame indices, and `cam` and `pane` keyed by `fo` and `dtl`. Cameras
take `eye`, `at` and `fov` in degrees. Panes take pixel width and height.
Run Blender 5.1 with Cycles OptiX in background mode.

```sh
blender -b --factory-startup --python-exit-code 11 -P scripts/golfer/bl.py -- DIRECTORY KEY keys 36
python -m pytest tests/unit/scripts/test_golfer_wrist.py
```

## Geometry and Interpretation

The old hand-section estimate made the pivot depend on mesh shape. Use the
hand bone bind origin and its posed body origin instead. From wrist toward
elbow, axial distance u and bind length L give twist fraction clip(1 − u/L, 0, 1).
Unwrap roll from address. Apply swing about the joint with cubic smoothstep
across ±14 mm. Blend the trail grip translation residual over the first 25 mm
toward the palm. Beyond that band the hand follows the rigid club transform.
These widths are visual choices. Separate mesh boundaries can remain visible.

Audit the transformed pivot against the wrist X anchor and the transformed
elbow distance against the model span for both sides at all input and output
samples. Stop above 5 mm or 0.5% absolute length error. This checks the
deformation axis, not local skin strain. Report flexion, radial deviation and
pronation as −WInputY, WInputX and −FInput in degrees. The shared #17982
engineering envelope flags any axis excess or coupled Q above one.
Outliers remain visible. No fitting, joint limits or dynamics are changed.

A renderer that subclasses `Golfer` must bind through `bind_hands()` and then call
`check_hands_seated()`. A pivot guessed from the hand mesh, instead of the hand
bone bind origin, shifts each whole hand off the grip by a different amount: the
fingers stop wrapping it and the hands separate.

The seating guard rejects nonfinite bind vertices, authored grip vertices,
wrists, axes, bind rotations and translations, posed transforms, and evaluated
positions before a corrupt vertex can disappear from the distal mask. Its
reference is the finite, positive bind elbow-to-wrist length. The maximum
distal placement residual divided by that length must not exceed `3.5e-4`
(99.05 micrometres for a synthetic 0.283 m forearm). This dimensionless
engineering screen preserves the verdict when rigid distal geometry and its
offset scale together; the fixed wrist-blend widths still define which
vertices are rigid. It does not qualify physical contact or anatomical fit.
Twist history is restored on both success and failure. Reproduce using the
synthetic NaN/infinity and scale cases in `test_golfer_wrist.py`; the former
absolute 0.1 mm cutoff gave inconsistent verdicts at different scales.
