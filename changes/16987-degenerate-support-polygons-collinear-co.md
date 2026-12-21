---
issue: 16987
summary: "degenerate support polygons (collinear/coincident/near-zero signed area) now read as unsupported, SupportPolygon vertices reject bool and non-real coordinates, and a Qhull-rejecting footprint degrades to the raw-point polygon instead of raising QhullError"
---
