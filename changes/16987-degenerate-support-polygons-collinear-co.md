---
issue: 16987
summary: "degenerate support polygons (collinear/coincident/near-zero signed area) now read as unsupported with an order-independent, overflow-safe span test; direct construction, footprint hulls and query points share one finite XY coordinate contract (bool/non-real/non-finite/malformed coordinates refused); contains is exactly distance_to_edge >= 0 with an explicit -1.0 outside sentinel; a failed convex hull is the named NO_VERIFIED_HULL state, distinct from a measured zero area, never raw unordered points or a QhullError; support geometry extracted to core/support_polygon.py"
---
