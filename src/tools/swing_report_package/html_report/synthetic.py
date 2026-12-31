"""An invented report document, to try the report and test it.

Every number comes from the formulas below. None was measured or simulated.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from .content import SCHEMA, Document, validate_document

EVENTS = {"Address": 0.0, "Top": 0.8, "Impact": 1.05, "Finish": 1.4}


def _line(values: np.ndarray) -> list[float | None]:
    return [round(float(v), 5) if np.isfinite(v) else None for v in values]


def _chart(title: str, unit: str, **series: np.ndarray) -> Document:
    lines = [
        {"name": name.replace("_", " "), "values": _line(values)}
        for name, values in series.items()
    ]
    return {"title": title, "unit": unit, "series": lines}


def _charts(t: np.ndarray) -> dict[str, list[Document]]:
    def bump(at: float, width: float, size: float) -> np.ndarray:
        return np.asarray(size * np.exp(-(((t - at) / width) ** 2)))

    drift = bump(0.99, 0.08, 230)
    control = bump(0.88, 0.07, 95) - bump(1.02, 0.04, 60)
    total = drift + control
    ratio = np.divide(
        drift, abs(control), out=np.full_like(t, np.nan), where=abs(control) > 8
    )
    gap = 48 * np.sin(np.clip(t / 0.86, 0, 1) * np.pi / 2) - bump(1.1, 0.16, 55)
    turn = 84 * np.sin(np.pi * t / 1.6)
    compared = _chart("Shoulder Turn", "deg", This_swing=turn * 1.07)
    compared["band"] = {
        "label": "Invented reference range",
        "low": _line(turn - 9),
        "high": _line(turn + 9),
    }
    return {
        "sway": [_chart("Pelvis Sway", "cm", Pelvis=bump(0.95, 0.3, 7) - 2 * t)],
        "x-factor": [_chart("Shoulder Turn Minus Pelvis Turn", "deg", Gap=gap)],
        "closure-rate": [
            _chart("Closure Rate", "deg/s", Clubface=bump(1.05, 0.05, 2400))
        ],
        "grip-impulse": [
            _chart("Net Force of Both Hands", "N", Force=total),
            _chart("Impulse Since the Start", "N s", Impulse=np.cumsum(total) * t[1]),
        ],
        "grf-impulse": [
            _chart(
                "Vertical Ground Force",
                "N",
                Lead_foot=400 + bump(0.95, 0.12, 700),
                Trail_foot=400 + bump(0.7, 0.2, 200) - bump(1.05, 0.2, 330),
            )
        ],
        "joint-power": [
            _chart(
                "Joint Power",
                "W",
                Hips=bump(0.86, 0.07, 900),
                Trunk=bump(0.9, 0.07, 1100),
                Shoulders=bump(0.95, 0.07, 700),
                Wrists=bump(1.0, 0.07, 260),
            )
        ],
        "ztcf-zvcf": [
            _chart(
                "Hand Force Along the Hand Path",
                "N",
                Total=total,
                ZTCF=drift,
                ZVCF=control,
            )
        ],
        "drift-control": [
            _chart("Size of Drift Over Size of Control", "ratio", Ratio=ratio)
        ],
        "tour-average": [compared],
    }


def _flag(title: str, severity: str, value: float, unit: str, **more: object) -> dict:
    return {
        "title": title,
        "severity": severity,
        "value": value,
        "unit": unit,
        **more,
    }


def synthetic_document(
    samples: int = 141, videos: Mapping[str, Sequence[Document]] | None = None
) -> Document:
    """A valid document; ``videos`` lists video entries by item id."""
    t = np.linspace(0, EVENTS["Finish"], samples)
    charts = _charts(t)
    items: Document = {name: {"charts": made} for name, made in charts.items()}
    for name, listed in (videos or {}).items():
        items.setdefault(name, {})["videos"] = list(listed)
    for name in ("swing-plane", "screw-axes", "energy-flow"):
        items[name] = {"unavailable": "The invented swing has no data for this item."}
    force = charts["ztcf-zvcf"][0]["series"]
    lowest = min(force[2]["values"])
    headline = [
        ("Peak Hand Force", max(force[0]["values"]), "N"),
        ("Largest X-Factor", max(charts["x-factor"][0]["series"][0]["values"]), "deg"),
        ("Downswing Time", EVENTS["Impact"] - EVENTS["Top"], "s"),
        ("Clubhead Speed", None, "m/s"),
    ]
    return validate_document(
        {
            "schema": SCHEMA,
            "title": "Example Swing Report",
            "subtitle": "Invented swing, driver",
            "synthetic": True,
            "time_s": _line(t),
            "events": [{"name": n, "time_s": s} for n, s in EVENTS.items()],
            "headline": [
                {"label": label, "value": value, "unit": unit}
                for label, value, unit in headline
            ],
            "flags": [
                _flag(
                    "Clubface closes quickly at impact",
                    "outlier",
                    2400,
                    "deg/s",
                    range=[1500, 2200],
                    reference_count=12,
                    basis="Invented range",
                    explanation="Small timing errors would change the face angle more.",
                    item="closure-rate",
                ),
                _flag(
                    "Control force turns negative before impact",
                    "watch",
                    lowest,
                    "N",
                    basis="Compared with zero, not with other players",
                    explanation="In this split the hands are held back before impact.",
                    item="ztcf-zvcf",
                ),
            ],
            "items": items,
            "assumptions": [
                {
                    "text": "Every curve is an invented formula.",
                    "effect": "Nothing here describes a real swing.",
                }
            ],
            "data_quality": [
                {"check": "Gaps in the motion", "status": "pass", "detail": "None."},
                {
                    "check": "Ground force source",
                    "status": "unknown",
                    "detail": "No force plate. The ground force is a formula.",
                },
            ],
        }
    )
