"""Single swept shell derived from the approved v4 sections (#16387).

Design in millimetres at address, with s increasing from heel to toe and
height measured vertically. Mirror the v4 toe coordinate and rotate into
the shaft frame only once, at export. The bore is blind.
"""

from __future__ import annotations

import math
import numpy as np

LIE = 58.0
LOFT = 10.5
RADIUS = 275.0
DEPTH = 0.4
SIN = math.sin(math.radians(LIE))
COS = math.cos(math.radians(LIE))
ADDRESS_TO_SHAFT = np.array([[1, 0, 0], [0, SIN, COS], [0, -COS, SIN]])
# Centre of the face in the address plane, from the fixed impact site.
CENTRE, HEIGHT = ADDRESS_TO_SHAFT[1:, 1:].T @ [36, -15]
TOE = 120.0
TAIL = 110.55
LINES = (-15, -9, -3, 3, 9, 15)
# Extra stations terminate the slots, round the toe and bound both sole patches.
STATIONS = [
    8,
    10,
    12,
    14,
    14.6,
    *range(16, 30, 2),
    29,
    29.6,
    32,
    35,
    CENTRE,
    41,
    44,
    47,
    47.6,
    *range(50, 86, 2),
    84.6,
    *range(86, 118, 2),
    117.6,
    118.8,
    119.6,
    119.92,
]
SOLE = np.linspace(0.94, 0.06, 23)
BODY, CROWN, GROOVE = range(3)


def _ease(t: float) -> float:
    u = min(1.0, max(0.0, t))
    return u**3 * (10 + u * (6 * u - 15))


def _sag(d: float) -> float:
    return RADIUS - math.sqrt(RADIUS**2 - d * d)


def face_x(s: float, z: float) -> float:
    """Circular vertical roll tangent at loft, with circular horizontal bulge."""
    loft = math.radians(LOFT)
    return (
        7.7
        - _sag(s - CENTRE)
        + RADIUS
        * (
            math.sqrt(1 - ((z - HEIGHT) / RADIUS + math.sin(loft)) ** 2)
            - math.cos(loft)
        )
    )


def _plan(s: float) -> tuple[float, float, float]:
    """Rear skirt, toe contraction and heel contraction at one station."""
    toe = math.sqrt(1 - max(0.0, (s - 87) / (TOE - 87)) ** 2)
    heel = _ease((s + 2) / 23)
    if s < 58:
        rear = -7.2 - (TAIL - 7.2) * (1 - ((58 - s) / 61) ** 2) ** 0.84
    else:
        rear = -29 - (TAIL - 29) * (1 - ((s - 58) / (TOE - 58)) ** 2) ** 0.46
    return rear, toe, heel


def _sole(s: float, u: float) -> float:
    """A shallow keel flanked by two swept channels and a rolled trailing lip."""
    _, toe, heel = _plan(s)
    span = s - 52
    channel = math.exp(-(((abs(span) - 10 - 29 * u) / 7.5) ** 2))
    rail = math.exp(-(((abs(span) - 20 - 29 * u) / 4.5) ** 2))
    relief = (4.2 * channel - 1.4 * rail + 0.00135 * span**2) * math.sin(
        math.pi * u
    ) ** 1.3
    floor = -26.5 + 0.0010 * span**2 + 8 * u**1.9 + relief
    return toe * floor * (0.27 + 0.73 * heel)


def _section(s: float) -> tuple[np.ndarray, np.ndarray]:
    rear, toe, heel = _plan(s)
    centre = HEIGHT * heel * toe
    scale = toe * (0.36 + 0.64 * heel)

    def x_at(z: float) -> float:
        return -29 + toe * (29 + 7.2 + _ease((s - 2) / 12) * (face_x(s, z) - 7.2))

    lead = x_at(centre - 20 * scale)

    def deck(u: float) -> float:
        return lead + (rear - lead) * u

    high = 2.5 * math.exp(-(((s - 70) / 28) ** 2))
    top = centre + (22 + high - 0.00093 * (s - 52) ** 2) * scale
    bottom = centre - (23 - 0.00094 * (s - 51) ** 2) * scale
    points: list[tuple[float, float]] = []
    materials: list[int] = []

    def add(x: float, z: float, mat: int = BODY) -> None:
        points.append((x, z))
        materials.append(mat)

    add(x_at(bottom), bottom)
    add(x_at(centre - 17 * scale), centre - 17 * scale)
    for line in LINES:
        bank = 14 <= s <= 29.6 or 47 <= s <= 84.6
        cut = 14 < s < 29.6 or 47 < s < 84.6
        for dz, floor in [(-0.58, False), (-0.32, True), (0.32, True), (0.58, False)]:
            z = centre + scale * (line + dz) if s < 14 or s > 87 else HEIGHT + line + dz
            add(
                x_at(z) - (DEPTH if floor and cut else 0),
                z,
                GROOVE if floor and dz < 0 and bank else BODY,
            )
        if line == -3:
            add(x_at(centre), centre)
    add(x_at(top), top)
    lip = x_at(top)
    add(lip - 0.8 * scale, top + 1.45 * scale)
    add(lip - 1.9 * scale, top + 2.5 * scale, CROWN)
    for u in (
        0.05,
        0.068,
        0.085,
        0.11,
        0.14,
        0.18,
        0.24,
        0.31,
        0.39,
        0.47,
        0.55,
        0.63,
        0.71,
        0.79,
        0.86,
        0.92,
        0.96,
        0.985,
    ):
        step = 0.85 * _ease((u - 0.05 - 0.072 * ((s - 55) / 55) ** 2) / 0.065)
        z = (top + scale * (2.5 + 4 * (1 - math.exp(-u * 14)) - step)) * (
            1 - u**1.90
        ) + 1.8 * u**3 * toe
        add(lip + (rear - lip) * u, z, CROWN)
    add(rear, 0.5 * toe)
    add(deck(0.996), _sole(s, 0.94) * 0.38)
    add(deck(0.98), _sole(s, 0.94) * 0.72)
    for u in SOLE:
        add(deck(u), _sole(s, u))

    add(deck(0.03), bottom * 0.25 + _sole(s, 0.06) * 0.75)
    add(deck(0.009), bottom * 0.65 + _sole(s, 0.06) * 0.35)

    x, zs = np.array(points).T
    # Wrap the crown seam down the inside shoulder of the pear.
    sweep = np.clip((lead - x) / (lead - rear), 0, 1)
    lateral = s + 4.2 * np.sin(np.pi * sweep) ** 2 * (1 - _ease((s - 7) / 25)) * (
        np.array(materials) == CROWN
    )
    return np.column_stack((x, lateral, zs)), np.array(materials)


def _neck() -> list[np.ndarray]:
    """Match both derivatives at each end of the quintic heel transition."""
    profile, _ = _section(8)
    # Match the face, crown, skirt and sole quadrants to a circular collar.
    angle = np.interp(
        np.arange(len(profile)),
        [0, 14, 28, 37, 47, 60, len(profile)],
        [-0.88, 0.0, 0.91, math.pi / 2, math.pi, 1.5 * math.pi, 2 * math.pi - 0.88],
    )
    radial = np.column_stack((np.cos(angle), SIN * np.sin(angle), COS * np.sin(angle)))
    axis = ADDRESS_TO_SHAFT[2]
    rings = []
    for t in np.linspace(0, 1, 15)[1:]:
        body, _ = _section(8 - 10 * t)
        collar = (3 + 15 * t) * axis + 7.2 * radial
        rings.append(body + _ease(t) * (collar - body))
    for distance, radius in (
        (20, 7.2),
        (23, 7.0),
        (25, 6.85),
        (25.5, 6.65),
        (31, 6.5),
        (35.4, 6.32),
        (36, 5.9),
        (36, 4.6),
        (35.6, 4.3),
        (19, 4.3),
    ):
        rings.append(distance * axis + radius * radial)
    return rings


def _port(boundary: np.ndarray, radius: float) -> list[np.ndarray]:
    """Turn a rectangular sole patch into a radiused circular counterbore."""
    centre = boundary.mean(axis=0)
    vectors = boundary[:, :2] - centre[:2]
    directions = vectors / np.linalg.norm(vectors, axis=1)[:, None]

    def ring(r: float, depth: float) -> np.ndarray:
        xy = centre[:2] + r * directions
        z = []
        for x, s in xy:
            rear, _, _ = _plan(s)
            lead = face_x(s, HEIGHT - 20)
            z.append(_sole(s, (x - lead) / (rear - lead)) + depth)
        return np.column_stack((xy, z))

    return [
        ring(r * radius, d)
        for r, d in (
            (1.12, 0),
            (1, 0.22),
            (0.93, 1.9),
            (0.84, 2.35),
            (0.70, 2.35),
            (0.62, 1.45),
            (0.53, 1.25),
            (0.32, 1.25),
        )
    ]


def build_shell() -> tuple[np.ndarray, np.ndarray]:
    """Loft v4-style rings, returning outward triangles in metres and finish IDs."""
    sections, tags = zip(*(_section(s) for s in STATIONS), strict=True)
    rings = np.array([*_neck()[::-1], *sections])
    count, width = rings.shape[:2]
    start = count - len(sections)
    masks = np.zeros((count, width), dtype=int)
    masks[start:] = tags
    # A dark floor ends where either side of its slot meets an uncut station.
    masks[start:-1] = np.where(tags[1:] == masks[start:-1], masks[start:-1], BODY)
    masks[:7] = CROWN
    masks[start - 2 : start] = tags[0]
    masks[-1] = BODY
    # Replace whole grid patches, sharing all perimeter edges with the sole.
    patches = []
    keep = np.ones((count - 1, width), dtype=bool)
    for u, radius in ((0.22, 6.8), (0.78, 7.25)):
        i = start + STATIONS.index(60)
        j = width - 2 - len(SOLE) + int(np.argmin(abs(SOLE - u)))
        keep[i - 5 : i + 5, j - 2 : j + 2] = False
        rim = np.vstack(
            (
                rings[i - 5 : i + 5, j - 2],
                rings[i + 5, j - 2 : j + 2],
                rings[i + 5 : i - 5 : -1, j + 2],
                rings[i - 5, j + 2 : j - 2 : -1],
            )
        )
        patches.append([rim, *_port(rim, radius)])
    triangles = []
    finishes = []

    def connect(
        a: np.ndarray, b: np.ndarray, mat: np.ndarray, mask: np.ndarray
    ) -> None:
        c, d = np.roll(b, -1, axis=-2), np.roll(a, -1, axis=-2)
        for tri in ((a, b, c), (a, c, d)):
            triangles.append(np.stack(tri, axis=-2)[mask])
            finishes.append(mat[mask])

    connect(rings[:-1], rings[1:], masks[:-1], keep)

    def cap(rim: np.ndarray, point: np.ndarray, mat: int) -> None:
        triangles.append(
            np.stack(
                (rim, np.roll(rim, -1, axis=0), np.tile(point, (len(rim), 1))), axis=1
            )
        )
        finishes.append(np.full(len(rim), mat))

    cap(rings[-1, ::-1], np.array([-29, TOE, 0]), BODY)
    cap(rings[0], 19 * ADDRESS_TO_SHAFT[2], CROWN)
    for patch in patches:
        p = np.array(patch)
        shape = p[:-1].shape[:2]
        connect(p[1:], p[:-1], np.zeros(shape, dtype=int), np.ones(shape, dtype=bool))
        cap(p[-1], p[-1].mean(axis=0), BODY)
    return np.concatenate(triangles) @ ADDRESS_TO_SHAFT.T / 1000, np.concatenate(
        finishes
    )
