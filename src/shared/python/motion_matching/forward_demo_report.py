"""Self-contained HTML report of a forward demo: animation, charts and tables."""

from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.shared.python.motion_matching.forward_demo import ForwardRun, club_path
from src.shared.python.motion_matching.same_input.bundle import InputBundle
from src.shared.python.motion_matching.shooting_audit import plant

TEMPLATE = Path(__file__).with_name("forward_demo_report.html")
#: Every fifth 1 ms step: 200 frames a second of swing.
STRIDE = 5
WORST_JOINTS = 10


def _figures(bundle: InputBundle, states: Any) -> tuple[list[Any], list[list[int]]]:
    """Body origins (m, rounded to 0.1 mm) per state and the parent links."""
    sim = plant(bundle)
    adapter = sim.adapter
    model, data = adapter.model, adapter.data
    parents = np.asarray(model.body_parentid).tolist()
    club = len(parents) - 1  # the clubhead frame is appended after the bodies
    links = [[p - 1, i - 1] for i, p in enumerate(parents) if p > 0]
    links.append([model.body(adapter.specification["closure"]["body_b"]).id - 1, club])
    frames = []
    for q in states:
        head = sim.frame_poses(q)["Clubhead"][:3, 3]
        points = np.vstack([data.xpos[1:], head])
        frames.append(np.round(points, 4).tolist())
    return frames, links


def _table(rows: Mapping[str, Mapping[str, Any]]) -> list[list[Any]]:
    """Scalar metrics as ``[name, value per case...]`` rows."""
    first = next(iter(rows.values()))
    names = [
        key
        for key in first
        if any(type(row.get(key)) in (int, float, bool) for row in rows.values())
    ]
    return [[name, *(row.get(name) for row in rows.values())] for name in names]


def write_report(
    path: Path,
    runs: Mapping[str, ForwardRun],
    rows: Mapping[str, Mapping[str, Any]],
    bundle: InputBundle,
    note: str,
) -> Path:
    """Write the report of ``runs`` against the bundle target; return ``path``.

    ``rows`` holds the :func:`~.forward_demo.summarise` result of each run. A
    run that stopped early simply ends early in the animation and charts.
    """
    if not runs or runs.keys() != rows.keys() or bundle.target_q is None:
        raise ValueError("Report needs matching runs and metrics and a target")
    steps = max(run.expected for run in runs.values())
    target = np.asarray(bundle.target_q[: steps + 1], dtype=float)
    reference, links = _figures(bundle, target[::STRIDE])
    motions = {"reference": reference}
    path_goal = club_path(bundle, target)
    errors = {}
    for name, run in runs.items():
        motions[name] = _figures(bundle, run.q[::STRIDE])[0]
        gap = run.club - path_goal[: len(run.club)]
        errors[name] = np.round(np.linalg.norm(gap, axis=1)[::STRIDE], 5).tolist()
    use = {n: row.get("peak_use_of_population_limit", {}) for n, row in rows.items()}
    joints = next(iter(runs.values())).joints
    joints = sorted(joints, key=lambda j: -max(u.get(j, 0.0) for u in use.values()))
    assumed = next(iter(rows.values())).get("assumed_torque_limits", [])
    payload = {
        "note": note,
        "time_s": np.round(np.arange(0, steps + 1, STRIDE) * bundle.dt_s, 6).tolist(),
        "links": links,
        "motions": motions,
        "club_error_m": errors,
        "use": [
            [j + (" *" if j in assumed else ""), *(u.get(j) for u in use.values())]
            for j in joints[:WORST_JOINTS]
        ],
        "table": _table(rows),
        "cases": list(runs),
    }
    data = json.dumps(payload, allow_nan=False).replace("</", "<\\/")
    page = TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", data)
    path.write_text(page, encoding="utf-8")
    return path
