"""Law of Demeter guard for the golf-simulator route module (#16255).

``create_or_update_session`` reached through the per-app runtime to report the
session state (``runtime.service.current_state.value``), a chain three deep that
the repo-wide ``check_lod`` gate rejects. The route now holds the service in a
local, so every chain it writes stops at two hops.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SIMULATOR_ROUTES = ROOT / "src/api/routes/golf_simulator.py"


def _check_lod():
    spec = importlib.util.spec_from_file_location(
        "check_lod_under_test", ROOT / "scripts/ci/check_lod.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.unit
def test_golf_simulator_routes_have_no_deep_attribute_chain() -> None:
    assert _check_lod().check_file(SIMULATOR_ROUTES) == []
