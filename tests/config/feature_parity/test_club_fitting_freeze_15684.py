"""Club-fitting shaft features are registered headless-only under the #16492 freeze.

The flexible-shaft default and the club-fitting sweep, comparison and report
are Python-core capabilities. The six-month PyQt6 feature freeze (#16492)
forbids widget, layout and UI PRs, so the registry must declare them as
headless/API contracts with PyQt6 widget PRs disallowed, and every declared
endpoint must be served by a real non-Qt module.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
PARITY_PATH = REPO_ROOT / "src" / "config" / "feature_parity.json"

#: feature id -> (api version, headless core module, versioned endpoint)
EXPECTED = {
    "flexible_shaft_default": (
        "2.0.0",
        "src/shared/python/motion_matching/execution/spec_revisions.py",
        "/api/v1/golfer/model-spec",
    ),
    "club_fitting.flex_sweep": (
        "1.0.0",
        "src/shared/python/club_fitting/flex_sweep.py",
        "/api/v1/club-fitting/flex-sweep",
    ),
    "club_fitting.flex_comparison": (
        "1.0.0",
        "src/shared/python/club_fitting/flex_comparison.py",
        "/api/v1/club-fitting/compare",
    ),
    "club_fitting.shaft_report": (
        "1.0.0",
        "src/shared/python/club_fitting/shaft_report.py",
        "/api/v1/club-fitting/shaft-report",
    ),
}

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def features() -> dict:
    return json.loads(PARITY_PATH.read_text(encoding="utf-8"))["features"]


@pytest.mark.parametrize("feature_id", sorted(EXPECTED))
def test_registered_as_headless_api_under_the_gui_freeze(
    features: dict, feature_id: str
) -> None:
    api_version, module, endpoint = EXPECTED[feature_id]
    assert feature_id in features, f"Missing {feature_id} in feature_parity.json"
    entry = features[feature_id]
    assert entry["headless_supported"] is True
    assert entry["api_version"] == api_version
    assert entry["api"] == module
    assert entry["api_endpoint"] == endpoint
    assert entry["pyqt6_freeze_issue"] == 16492
    assert entry["pyqt6_widget_pr_allowed"] is False
    assert entry["pyqt"] is None


@pytest.mark.parametrize("feature_id", sorted(EXPECTED))
def test_the_headless_module_exists_and_imports_no_pyqt(
    feature_id: str,
) -> None:
    module = EXPECTED[feature_id][1]
    path = REPO_ROOT / module
    assert path.is_file(), f"{feature_id} points at missing {module}"
    assert "PyQt6" not in path.read_text(encoding="utf-8")
