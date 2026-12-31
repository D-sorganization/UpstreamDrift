"""The What-If labs of a swing portfolio (#17826).

Two ``simulated`` labs hang off one swing of the portfolio: ball-flight
dispersion from shots the caller simulated, and grip/stance sensitivity from
scenarios the caller modelled. This module validates both documents and
summarises the shots (mean, sample standard deviation, and the 95% ellipse of
the shot covariance, ``sqrt(chi2_2(0.95))`` times the covariance axes). Every
number a lab shows is either copied from the caller's document or that summary
of it; outcome effects in a sensitivity scenario are model estimates and the
document must say so, one ``estimate: true`` per outcome.
"""

from __future__ import annotations

from collections.abc import Mapping
import math
import re
from typing import Any

import numpy as np

from src.shared.python.biomechanics.conventions import finite_scalar

from .capture_report import SWING, Document, SwingReading, object_with, text

BALL_FLIGHT_DISPERSION = "ball_flight_dispersion"
GRIP_STANCE_SENSITIVITY = "grip_stance_sensitivity"
LAB_KINDS = (BALL_FLIGHT_DISPERSION, GRIP_STANCE_SENSITIVITY)
SIMULATED = "simulated"
# A dispersion needs at least three shots to have a spread; 500 bounds the page.
MIN_SHOTS, MAX_SHOTS = 3, 500
MAX_SCENARIOS, MAX_OUTCOMES = 50, 20
# sqrt of the chi-square quantile for two degrees of freedom at 95% coverage.
_ELLIPSE_FACTOR = math.sqrt(5.991464547107979)
_ID = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")


def _list(value: Any, where: str, *, at_most: int) -> list[Any]:
    if type(value) is not list:
        raise ValueError(f"{where} must be a list")
    if len(value) > at_most:
        raise ValueError(f"{where} takes at most {at_most} entries")
    return value


def _lab_id(value: Any, where: str) -> str:
    if type(value) is not str or not _ID.fullmatch(value):
        raise ValueError(f"{where} must be lowercase letters, digits and hyphens")
    return value


def _based_on(value: Any, readings: Mapping[str, SwingReading]) -> Document:
    where = "labs/based_on"
    if type(value) is not str or value not in readings:
        raise ValueError(f"{where} must name a report of this portfolio")
    reading = readings[value]
    if reading.kind != SWING:
        raise ValueError(f"{where} must name a swing, not an averaged reference")
    return {"id": value, "label": reading.label}


def _shots(value: Any, where: str) -> tuple[list[Document], Document]:
    items = _list(value, where, at_most=MAX_SHOTS)
    if len(items) < MIN_SHOTS:
        raise ValueError(f"{where} needs at least {MIN_SHOTS} shots")
    shots: list[Document] = []
    for index, item in enumerate(items):
        doc = object_with(item, {"carry_m", "lateral_m"}, f"{where}/{index}")
        carry = finite_scalar(doc["carry_m"], f"{where}/{index}/carry_m")
        if carry < 0:
            raise ValueError(f"{where}/{index}/carry_m must not be negative")
        shots.append(
            {
                "carry_m": carry,
                "lateral_m": finite_scalar(
                    doc["lateral_m"], f"{where}/{index}/lateral_m"
                ),
            }
        )
    points = np.array(
        [[shot["carry_m"], shot["lateral_m"]] for shot in shots], dtype=float
    )
    mean = points.mean(axis=0)
    spread = points.std(axis=0, ddof=1)
    covariance = np.cov(points.T)
    axes, vectors = np.linalg.eigh(covariance)
    major = int(np.argmax(axes))
    ellipse = {
        "semi_major_m": float(
            _ELLIPSE_FACTOR * math.sqrt(max(float(axes[major]), 0.0))
        ),
        "semi_minor_m": float(
            _ELLIPSE_FACTOR * math.sqrt(max(float(axes[1 - major]), 0.0))
        ),
        "angle_deg": float(
            math.degrees(math.atan2(float(vectors[1, major]), float(vectors[0, major])))
        ),
    }
    summary = {
        "count": len(shots),
        "mean_carry_m": float(mean[0]),
        "mean_lateral_m": float(mean[1]),
        "sd_carry_m": float(spread[0]),
        "sd_lateral_m": float(spread[1]),
        "coverage": 0.95,
        "ellipse": ellipse,
    }
    return shots, summary


def _outcome(value: Any, where: str) -> Document:
    doc = object_with(value, {"name", "value", "units", "estimate"}, where)
    if doc["estimate"] is not True:
        raise ValueError(f"{where}/estimate must be true: outcomes are estimates")
    return {
        "name": text(doc["name"], f"{where}/name"),
        "value": finite_scalar(doc["value"], f"{where}/value"),
        "units": text(doc["units"], f"{where}/units"),
        "estimate": True,
    }


def _scenarios(value: Any, where: str) -> list[Document]:
    items = _list(value, where, at_most=MAX_SCENARIOS)
    if not items:
        raise ValueError(f"{where} needs at least one scenario")
    scenarios: list[Document] = []
    seen: set[str] = set()
    for index, item in enumerate(items):
        at = f"{where}/{index}"
        doc = object_with(
            item,
            {"id", "label", "grip_change_deg", "stance_width_m", "outcomes"},
            at,
        )
        scenario_id = _lab_id(doc["id"], f"{at}/id")
        if scenario_id in seen:
            raise ValueError(f"{where} repeats scenario {scenario_id!r}")
        seen.add(scenario_id)
        stance = finite_scalar(doc["stance_width_m"], f"{at}/stance_width_m")
        if stance <= 0:
            raise ValueError(f"{at}/stance_width_m must be positive")
        outcomes = _list(doc["outcomes"], f"{at}/outcomes", at_most=MAX_OUTCOMES)
        if not outcomes:
            raise ValueError(f"{at}/outcomes needs at least one outcome")
        scenarios.append(
            {
                "id": scenario_id,
                "label": text(doc["label"], f"{at}/label"),
                "grip_change_deg": finite_scalar(
                    doc["grip_change_deg"], f"{at}/grip_change_deg"
                ),
                "stance_width_m": stance,
                "outcomes": [
                    _outcome(outcome, f"{at}/outcomes/{number}")
                    for number, outcome in enumerate(outcomes)
                ],
            }
        )
    return scenarios


def build_labs(value: Any, readings: Mapping[str, SwingReading]) -> list[Document]:
    """Validate the portfolio ``labs`` list and return its page data.

    Raises:
        ValueError: If a lab breaks its contract or names no swing.
    """
    labs: list[Document] = []
    seen_ids: set[str] = set()
    seen_kinds: set[str] = set()
    for index, item in enumerate(_list(value, "labs", at_most=len(LAB_KINDS))):
        where = f"labs/{index}"
        if type(item) is not dict:
            raise ValueError(f"{where} must be a JSON object")
        kind = item.get("kind")
        if kind not in LAB_KINDS:
            raise ValueError(f"{where}/kind must be one of {LAB_KINDS}")
        payload = {"shots"} if kind == BALL_FLIGHT_DISPERSION else {"scenarios"}
        doc = object_with(item, {"id", "kind", "title", "based_on"} | payload, where)
        lab_id = _lab_id(doc["id"], f"{where}/id")
        if lab_id in seen_ids:
            raise ValueError(f"labs repeats lab id {lab_id!r}")
        if kind in seen_kinds:
            raise ValueError(f"{where} repeats the {kind} lab")
        seen_ids.add(lab_id)
        seen_kinds.add(kind)
        lab: Document = {
            "id": lab_id,
            "kind": kind,
            "title": text(doc["title"], f"{where}/title"),
            "provenance": SIMULATED,
            "based_on": _based_on(doc["based_on"], readings),
        }
        if kind == BALL_FLIGHT_DISPERSION:
            shots, summary = _shots(doc["shots"], f"{where}/shots")
            lab["shots"], lab["summary"] = shots, summary
        else:
            lab["scenarios"] = _scenarios(doc["scenarios"], f"{where}/scenarios")
        labs.append(lab)
    return labs
