---
issue: 16987
summary: "degenerate support polygons (collinear/coincident/near-zero signed area) now read as unsupported with an order-independent, overflow-safe span test, SupportPolygon vertices and footprint points reject bool/non-real/non-finite/malformed coordinates before the hull sees them, and a failed convex hull degrades to an unsupported polygon instead of raw unordered points or a QhullError"
---
