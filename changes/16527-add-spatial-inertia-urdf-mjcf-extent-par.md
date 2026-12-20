---
issue: 16527
summary: "Add spatial inertia, URDF/MJCF extent parity, and SE(3) rigor gate with SHA-256 receipt"
---

The gate fails closed on cyclic or non-list containers, overflowed or
non-finite inertia spectra, origin-referenced tensors with an unrealizable
Huygens-Steiner shift, Windows-escaping asset paths (including NTFS
alternate-data-stream and trailing-dot/space aliases), non-string
kind/status/frame fields, and non-canonical pose DTOs (audit 3028). Extent
parity covers box, ellipsoid, sphere, and cylinder/capsule, including an
MJCF `fromto` axis whose span replaces the stored half-length.
