---
issue: 18391
summary: "Add strand hair, brow strands and face tint with a tracked baked-scene consumer; production appearance acceptance remains blocked."
---

## Handoff

Branch: `feat/18391-golfer-hair`; PR: #18405. The PR head and validation receipt
are recorded in the PR repair comment after the normal push. The tracked default
consumer loads an explicitly supplied baked Cycles scene, resolves head/camera
role maps, installs hair before rendering and replaces stale frames. The custom
posed-NPZ script route remains explicit. The wholly synthetic fixture exercises
the actual Blender APIs and tracked command; it is not production qualification.

Blocked: #18390 point 5 requires a private defective-render regression and the
post-appearance evaluated-mesh gates on the actual production artifact. No such
inputs, gate runner or receipt were supplied to this synthetic-only repair.
The production baked-scene export, visual approval and morning-package timing
also remain input/acceptance dependencies. Next step: independent exact-head
review plus the authorized private acceptance lane; no self-arming.

Deadline repair: merge current main normally and retain both the baked-scene
consumer and newly tracked video helpers in the rendering inventory. This
conflict repair does not satisfy the private acceptance dependencies above.
