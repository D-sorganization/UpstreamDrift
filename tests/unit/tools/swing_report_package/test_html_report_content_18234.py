"""Report document contract and explanations (#18234). Invented values only."""

from copy import deepcopy
import json
from typing import Any

import pytest

from src.tools.swing_report_package.html_report import content

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]
DOC: dict[str, Any] = {
    "schema": content.SCHEMA,
    "title": "Invented",
    "synthetic": True,
    "time_s": [0.0, 0.5, 1.0],
    "events": [{"name": "Impact", "time_s": 0.5}],
    "flags": [
        {
            "title": "High",
            "severity": "outlier",
            "value": 3,
            "unit": "cm",
            "range": [0, 2],
            "reference_count": 12,
            "basis": "Invented",
            "explanation": "Text.",
            "item": "sway",
        }
    ],
    "items": {
        "sway": {
            "charts": [
                {
                    "title": "Sway",
                    "unit": "cm",
                    "series": [{"name": "Pelvis", "values": [0, None, 3]}],
                }
            ],
            "videos": [{"label": "Clip", "file": "media/a.mp4", "speed": 0.25}],
        },
        "x-factor": {"unavailable": "Not computed."},
    },
    "assumptions": [{"text": "Rigid club.", "effect": "Loads."}],
    "data_quality": [{"check": "Gaps", "status": "pass", "detail": "None."}],
}


def test_a_valid_document_is_accepted_and_plain_json() -> None:
    assert content.validate_document(json.loads(json.dumps(DOC))) == DOC


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        ("schema", "other/1", "schema"),
        ("synthetic", 1, "true or false"),
        ("time_s", [0.0, 0.0, 1.0], "must increase"),
        ("title", " ", "must be text"),
        ("events/0/time_s", 2, "within time_s"),
        ("items/new-thing", {"unavailable": "x"}, "no explanation"),
        ("items/sway", {}, "something to show"),
        ("items/sway/unavailable", "x", "something to show"),
        ("items/sway/extra", 1, "unknown keys extra"),
        ("items/sway/charts/0/series", [], "must not be empty"),
        ("items/sway/charts/0/series/0/values", [1, 2], "list of 3"),
        ("items/sway/charts/0/series/0/values/0", float("nan"), "finite"),
        ("items/sway/videos/0/file", "../a.mp4", "inside"),
        ("items/sway/videos/0/file", "https://x.org/a.mp4", "inside"),
        ("items/sway/videos/0/file", "a.exe", "must end in"),
        ("items/sway/videos/0/speed", 0, "positive"),
        ("flags/0/value", 1, "outside its range"),
        ("flags/0/range", None, "needs a range"),
        ("flags/0/range", [2, 0], "low then high"),
        ("flags/0/reference_count", 0, "positive whole"),
        ("flags/0/item", "grip", "item of this report"),
        ("flags/0/severity", "bad", "one of"),
        ("data_quality/0/status", "ok", "one of"),
    ],
)
def test_a_broken_part_is_named(path: str, value: object, message: str) -> None:
    doc = deepcopy(DOC)
    *way, last = (int(k) if k.isdigit() else k for k in path.split("/"))
    owner: Any = doc
    for key in way:
        owner = owner[key]
    owner[last] = value
    with pytest.raises(ValueError, match=message):
        content.validate_document(doc)
