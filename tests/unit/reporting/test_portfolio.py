"""Slice 1 core portfolio renderer tests (Refs #17826, split from #17864)."""

from __future__ import annotations

import base64
import hashlib
import json
import math
import re
from types import SimpleNamespace

import pytest

from src.shared.python.reporting.swing_report import portfolio as pf

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]
PAGE = {"kind": "portfolio_page", "title": "T", "reports": [], "value": 1.5}


def _embedded(html: str) -> dict:
    found = re.search(r'<script type="application/json"[^>]*>(.*?)</script>', html)
    assert found is not None
    return json.loads(found[1])


def _readings() -> dict:
    doc = {"id": "x"}
    return {
        "a": SimpleNamespace(kind="swing", document=doc),
        "b": SimpleNamespace(kind="swing", document={**doc, "id": "y"}),
    }


def test_render_offline_csp_hash_matches_script() -> None:
    html = pf.render_portfolio(dict(PAGE))
    assert (
        "default-src 'none'" in html
        and "http://" not in html
        and "https://" not in html
        and "@@" not in html
    )
    script = re.search(r'<script type="module">(.*?)</script>', html, re.DOTALL)
    assert script is not None
    digest = base64.b64encode(hashlib.sha256(script[1].encode()).digest()).decode()
    assert f"script-src 'sha256-{digest}'" in html and _embedded(html)["title"] == "T"


@pytest.mark.parametrize(
    ("kw", "payload", "match"),
    [
        ("script", "x</script>", "script"),
        ("script", "x</SCRIPT>", "script"),
        ("script", "a</ScRiPt >", "script"),
        ("style", "x</STYLE>", "style"),
        ("script", "fetch('https://evil.test/x')", "external"),
    ],
)
def test_injected_assets_rejected(kw: str, payload: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        pf.render_portfolio(dict(PAGE), **{kw: payload})  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_reject_nonfinite(bad: float) -> None:
    with pytest.raises(ValueError):
        pf.render_portfolio({**PAGE, "value": bad})
    with pytest.raises(ValueError):
        pf._finite(bad, "value")  # noqa: SLF001


@pytest.mark.parametrize("bad", [True, False])
def test_finite_rejects_bool(bad: bool) -> None:
    with pytest.raises(ValueError, match="bool"):
        pf._finite(bad, "value")  # noqa: SLF001
    with pytest.raises(ValueError):
        pf._video({"media": "data:video/mp4;base64,AAAA", "impact_s": bad}, "v")
    readings = _readings()
    base = {
        "report": "a",
        "label": "L",
        "provenance": "simulated",
        "shots_m": [[bad, 0.0], [0.0, 0.0]],
    }
    with pytest.raises(ValueError):
        pf._dispersion(base, readings)  # noqa: SLF001


def test_title_markup_is_escaped() -> None:
    attack = "</script><img src=x onerror=alert(1)>"
    html = pf.render_portfolio({**PAGE, "title": attack})
    assert "<img" not in html and _embedded(html)["title"] == attack


def test_duplicate_and_self_comparison_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pf, "compare_reports", lambda *a, **k: {})
    readings, one = _readings(), {"baseline": "a", "comparison": "b", "pairing": None}
    with pytest.raises(ValueError, match="duplicat"):
        pf._comparisons([one, dict(one)], readings)  # noqa: SLF001
    with pytest.raises(ValueError):
        pf._comparisons([{**one, "comparison": "a"}], readings)  # noqa: SLF001
    assert pf._comparisons([one], readings)[0]["baseline"] == "a"  # noqa: SLF001


def test_build_portfolio_rejects_empty_reports() -> None:
    doc = {
        "kind": pf.PORTFOLIO,
        "schema_version": "1.0.0",
        "title": "T",
        "reports": [],
        "comparisons": [],
        "what_if": {"dispersion": None, "sensitivity": None},
    }
    with pytest.raises(ValueError, match="swing"):
        pf.build_portfolio(doc)
    with pytest.raises(ValueError):
        pf.build_portfolio({**doc, "title": " "})
