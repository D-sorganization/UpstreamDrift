"""Tests for scripts/ci/check_anti_stub_gate.py (issue #16607)."""

from __future__ import annotations

import ast
import json
import pathlib
import textwrap

import pytest

from scripts.ci import check_anti_stub_gate as gate

pytestmark = pytest.mark.unit

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
ALLOWLIST_PATH = REPO_ROOT / "scripts" / "config" / "anti_stub_allowlist.json"
HAND_MOBILITY = (
    REPO_ROOT
    / "src"
    / "engines"
    / "physics_engines"
    / "mujoco"
    / "python"
    / "hand_mobility.py"
)


def _findings(source: str, path: str = "src/example.py"):
    """Parse ``source`` and return the gate's findings for it."""
    return gate.find_stub_fallbacks(ast.parse(textwrap.dedent(source)), path)


def _finding(qualname: str = "Backend.run") -> gate.StubFinding:
    """A finding with a constant placeholder kind."""
    return gate.StubFinding("src/a.py", qualname, 9, "None")


def test_flags_trailing_placeholder_after_try() -> None:
    findings = _findings(
        """
        class Outer:
            class Backend:
                def resolve(self):
                    try:
                        return self._lookup()
                    except KeyError as exc:
                        raise ValueError(str(exc)) from exc
                    return None

                def validate(self):
                    try:
                        return self._check()
                    except OSError:
                        raise
                    return "valid"

                def zeros(self):
                    try:
                        return self._x()
                    except OSError:
                        raise
                    return np.zeros((3, 2))
        """
    )
    assert [(f.qualname, f.kind) for f in findings] == [
        ("Outer.Backend.resolve", "None"),
        ("Outer.Backend.validate", "'valid'"),
        ("Outer.Backend.zeros", "np.zeros"),
    ]


@pytest.mark.parametrize(
    "source",
    [
        "class B:\n    def optional(self):\n        return None\n",
        "def helper():\n    try:\n        return 1\n    except ValueError:\n        pass\n    return None\n",
        "class B:\n    def r(self):\n        try:\n            return 1\n        except Exception:\n            raise NotImplementedError  # tracked: #16607\n        return None\n",
    ],
)
def test_non_findings(source: str) -> None:
    assert _findings(source) == []


def test_evaluate_ratchets() -> None:
    holds = (gate.Hold("src/a.py", "Backend.run"),)
    assert gate.evaluate([_finding()], gate.Allowlist(1, holds)) == []
    grown = gate.evaluate([_finding(), _finding("B.o")], gate.Allowlist(1))
    assert grown and "2" in grown[0]
    stale = gate.evaluate([_finding("B.o")], gate.Allowlist(1, holds))
    assert any("stale" in failure.lower() for failure in stale)


def test_update_allowlist_only_shrinks(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "allowlist.json"
    path.write_text(
        '{"counts": {"silent_placeholder_fallback": 2}, '
        '"holds": [{"path": "src/a.py", "symbol": "Backend.gone"}]}',
        encoding="utf-8",
    )
    allowlist = gate.load_allowlist(path)
    three = [_finding("A"), _finding("B"), _finding("C")]
    assert gate.update_allowlist(path, allowlist, three) is False
    assert gate.update_allowlist(path, allowlist, [_finding()]) is True
    updated = gate.load_allowlist(path)
    assert (updated.count, updated.holds) == (1, ())


def test_load_allowlist_rejects_missing_counts(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "allowlist.json"
    path.write_text(json.dumps({"holds": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="counts"):
        gate.load_allowlist(path)


def test_shipped_allowlist_holds_capsuled_hand_method() -> None:
    findings = gate.find_stub_fallbacks(
        ast.parse(HAND_MOBILITY.read_text(encoding="utf-8")),
        "src/engines/physics_engines/mujoco/python/hand_mobility.py",
    )
    assert any(
        f.qualname == "HandMobilitySource._resolve_torque_limits" for f in findings
    )
    hold = next(
        h
        for h in gate.load_allowlist(ALLOWLIST_PATH).holds
        if h.symbol == "HandMobilitySource._resolve_torque_limits"
    )
    assert hold.lines == "151-156"
    assert "capsuled-hand hold" in hold.reason.lower()
