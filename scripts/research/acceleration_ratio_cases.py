"""Six analytic fixed-state examples for the acceleration ratio showcase (#18158)."""

from __future__ import annotations

from math import hypot
from typing import Any


def cases() -> list[dict[str, Any]]:
    """Return JSON-ready normalized accelerations with unregularized ratios."""
    rows = []
    for name, command, radius, weights in (
        ("example", (-0.5, 0.5), 1.0, (1.0, 1.0)),
        ("light", (-0.125, 0.125), 1.0, (1.0, 1.0)),
        ("limit", (-1.0, 0.0), 1.0, (1.0, 1.0)),
        ("idle", (0.0, 0.0), 1.0, (1.0, 1.0)),
        ("unavailable", (0.0, 0.0), 0.0, (1.0, 1.0)),
        ("weighted", (-0.5, 0.5), 1.0, (1.0, 3.0)),
    ):
        drift = [2.0, 0.5]
        gain = [1.0, 0.5]
        effect = [gain[0] * command[0], gain[1] * command[1]]
        wx, wy = weights
        d = hypot(wx * drift[0], wy * drift[1])
        # On a closed L2 disk, diagonal WB attains its maximum along an axis.
        c = radius * max(abs(wx * gain[0]), abs(wy * gain[1]))
        r = hypot(wx * effect[0], wy * effect[1])
        rows.append(
            {
                "id": name,
                "drift": drift,
                "gain": gain,
                "weights": list(weights),
                "radius": radius,
                "command": list(command),
                "effect": effect,
                "total": [drift[0] + effect[0], drift[1] + effect[1]],
                "d": d,
                "c": c,
                "r": r,
                "dcr": d / c if c else None,
                "dir": d / r if r else None,
                "zero_capacity": c == 0,
                "zero_input": r == 0,
            }
        )
    return rows
