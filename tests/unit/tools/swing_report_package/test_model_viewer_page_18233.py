"""The 3D model viewer page: one offline file that draws each layer (#18233)."""

import base64
import hashlib
from pathlib import Path
import re

import pytest

from src.tools.swing_report_package.model_viewer.build import render_viewer
from src.tools.swing_report_package.model_viewer.synthetic import synthetic_scene

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def test_page_is_repeatable_self_contained_and_inert_to_scene_text() -> None:
    scene = synthetic_scene(5)
    scene["point_names"] = scene["point_names"].astype("<U40")
    scene["point_names"][0] = "</script><script>x"
    page = render_viewer(scene)
    assert page == render_viewer(scene)
    assert set(re.findall(r"https?://[\w.]+", page)) <= {"http://www.w3.org"}
    assert "</script><script>x" not in page
    script = page.split('<script type="module">')[1].split("</script>")[0]
    digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    assert f"default-src 'none'; script-src 'sha256-{digest}'" in page


def test_viewer_draws_each_layer_at_both_widths(tmp_path: Path) -> None:
    api = pytest.importorskip("playwright.sync_api")
    (tmp_path / "v.html").write_bytes(render_viewer(synthetic_scene(15)).encode())
    picture = "document.getElementById('gl').toDataURL()"
    with api.sync_playwright() as playwright:
        try:
            browser = playwright.chromium.launch(channel="chrome")
        except api.Error as error:
            pytest.skip(f"no Chrome: {error}")
        for width in (1280, 390):
            page = browser.new_page(viewport={"width": width, "height": 844})
            problems: list[str] = []
            page.on("pageerror", lambda e, found=problems: found.append(str(e)))
            page.goto((tmp_path / "v.html").as_uri())
            page.wait_for_timeout(500)
            seen = {page.evaluate(picture)}
            for home in ("layers", "views"):
                for button in page.locator(f"#{home} button").all()[:4]:
                    button.click()
                    page.wait_for_timeout(150)
                    seen.add(page.evaluate(picture))
            # The opening view, then seven clicks that each change the picture.
            assert len(seen) >= 8
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            assert not problems
