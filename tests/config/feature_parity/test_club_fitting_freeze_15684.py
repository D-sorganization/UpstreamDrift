"""Club-fitting shaft features are registered headless-only under the #16492 freeze.

The flexible-shaft default and the club-fitting sweep, comparison and report
are Python-core capabilities. The six-month PyQt6 feature freeze (#16492)
forbids widget, layout and UI PRs, so the registry must declare them as
headless contracts with PyQt6 widget PRs disallowed. The headless entry point
is the ``api`` module path (the club-fitting CLI lives in
``club_fitting.__main__``); the registry must not advertise an HTTP endpoint
that no route in ``src/api`` serves (``test_registry`` enforces that).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
PARITY_PATH = REPO_ROOT / "src" / "config" / "feature_parity.json"

#: feature id -> headless core module
EXPECTED = {
    "flexible_shaft_default": (
        "src/shared/python/motion_matching/execution/spec_revisions.py"
    ),
    "club_fitting.flex_sweep": "src/shared/python/club_fitting/flex_sweep.py",
    "club_fitting.flex_comparison": (
        "src/shared/python/club_fitting/flex_comparison.py"
    ),
    "club_fitting.shaft_report": "src/shared/python/club_fitting/shaft_report.py",
}

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def features() -> dict:
    return json.loads(PARITY_PATH.read_text(encoding="utf-8"))["features"]


@pytest.mark.parametrize("feature_id", sorted(EXPECTED))
def test_registered_as_headless_api_under_the_gui_freeze(
    features: dict, feature_id: str
) -> None:
    module = EXPECTED[feature_id]
    assert feature_id in features, f"Missing {feature_id} in feature_parity.json"
    entry = features[feature_id]
    assert entry["headless_supported"] is True
    assert entry["api"] == module
    assert "api_endpoint" not in entry
    assert "api_version" not in entry
    assert entry["pyqt6_freeze_issue"] == 16492
    assert entry["pyqt6_widget_pr_allowed"] is False
    assert entry["pyqt"] is None


@pytest.mark.parametrize("feature_id", sorted(EXPECTED))
def test_the_headless_module_exists_and_imports_no_pyqt(
    feature_id: str,
) -> None:
    module = EXPECTED[feature_id]
    path = REPO_ROOT / module
    assert path.is_file(), f"{feature_id} points at missing {module}"
    assert "PyQt6" not in path.read_text(encoding="utf-8")
