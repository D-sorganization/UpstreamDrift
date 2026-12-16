---
issue: 16730
summary: "Canonical capsule size[1] is a half-length; the URDF exporter now writes 2 * size[1] as the length of its substitute URDF cylinder, while MJCF passes the size through unchanged. The convention is documented on Geometry and in the canonical YAML header and pinned against the spec's limb offsets and inertias."
---
