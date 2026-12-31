"""Built report and viewer pages, offline in a real browser (#18233, #18234)."""

from collections.abc import Iterator
from pathlib import Path
import re
import shutil
from typing import Any

import pytest

from src.tools.swing_report_package.html_report import build
from src.tools.swing_report_package.html_report.__main__ import main
from src.tools.swing_report_package.html_report.synthetic import synthetic_document
from src.tools.swing_report_package.model_viewer.build import render_viewer
from src.tools.swing_report_package.model_viewer.synthetic import synthetic_scene

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]
VIDEO = {"ztcf-zvcf": [{"label": "Clip", "file": "a.mp4", "start_s": 0, "speed": 0.25}]}
CHROME = ("google-chrome", "chromium", "chrome")
INSTALLED = Path("C:/Program Files/Google/Chrome/Application/chrome.exe")


def test_equal_input_gives_equal_pages(tmp_path: Path) -> None:
    pages = [
        build.write_report(
            synthetic_document(15),
            tmp_path,
            tmp_path / name,
            single_file=True,
            viewer_html=render_viewer(synthetic_scene(5)),
        ).read_bytes()
        for name in ("a.html", "b.html")
    ]
    assert pages[0] == pages[1]


def test_text_cannot_become_markup(tmp_path: Path) -> None:
    doc = synthetic_document(15) | {"title": "</script><script>alert(1)</script>"}
    page = build.write_report(doc, tmp_path, tmp_path).read_text("utf-8")
    assert "alert(1)" in page
    assert "<script>alert" not in page


def test_page_names_no_network_source(tmp_path: Path) -> None:
    page = build.write_report(
        synthetic_document(15),
        tmp_path,
        tmp_path,
        viewer_html=render_viewer(synthetic_scene(5)),
    ).read_text("utf-8")
    assert "default-src 'none'" in page
    assert set(re.findall(r"https?://[\w.]+", page)) <= {"http://www.w3.org"}


def test_media_is_copied_embedded_or_left_out(tmp_path: Path) -> None:
    (tmp_path / "a.mp4").write_bytes(b"clip")
    doc = synthetic_document(15, VIDEO)
    folder = build.write_report(doc, tmp_path, tmp_path / "full")
    assert (folder.parent / "media/ztcf-zvcf-1.mp4").read_bytes() == b"clip"
    one = build.write_report(doc, tmp_path, tmp_path / "one.html", single_file=True)
    assert "data:video/mp4;base64,Y2xpcA==" in one.read_text("utf-8")
    fast = build.write_report(doc, tmp_path, tmp_path / "fast", profile="fast")
    assert list(fast.parent.iterdir()) == [fast]
    assert doc == synthetic_document(15, VIDEO), "the caller's document changed"


def test_bad_media_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    doc = synthetic_document(15, VIDEO)
    with pytest.raises(ValueError, match="no file a.mp4"):
        build.write_report(doc, tmp_path, tmp_path / "out")
    (tmp_path / "a.mp4").write_bytes(b"clip")
    monkeypatch.setattr(build, "MAX_EMBEDDED_BYTES", 3)
    with pytest.raises(ValueError, match="too large"):
        build.write_report(doc, tmp_path, tmp_path / "o.html", single_file=True)


def test_command_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--demo", "--profile", "fast", "--out", str(tmp_path)]) == 0
    assert "report.html" in capsys.readouterr().out
    with pytest.raises(SystemExit) as refused:
        main(["--out", str(tmp_path)])
    assert refused.value.code == 2


@pytest.fixture(scope="module")
def chrome() -> Iterator[Any]:
    api = pytest.importorskip("playwright.sync_api")
    with api.sync_playwright() as pw:
        found = next(filter(None, map(shutil.which, CHROME)), None)
        choices = [found or INSTALLED, pw.chromium.executable_path]
        path = next((p for p in choices if Path(p).is_file()), None)
        if path is None:
            pytest.skip("Install Chromium for offline browser checks")
        # Leaving the block above ends the browser. An explicit close() can hang with
        # an installed Chrome on Windows.
        yield pw.chromium.launch(
            executable_path=str(path), args=["--enable-unsafe-swiftshader"]
        )


@pytest.mark.parametrize("width", [1280, 390])
def test_report_works_offline(chrome: Any, tmp_path: Path, width: int) -> None:
    path = build.write_report(
        synthetic_document(),
        tmp_path,
        tmp_path,
        viewer_html=render_viewer(synthetic_scene(15)),
    )
    page = chrome.new_page(viewport={"width": width, "height": 844}, offline=True)
    page.set_default_timeout(8000)
    problems: list[str] = []
    page.on("pageerror", lambda e: problems.append(str(e)))

    def keep_error(message: Any) -> None:
        if message.type == "error":
            problems.append(message.text)

    def keep_network_request(request: Any) -> None:
        if request.url.startswith(("http", "ws")):
            problems.append(request.url)

    page.on("console", keep_error)
    page.on("request", keep_network_request)
    page.goto(path.as_uri())
    page.wait_for_selector(".sr-chart svg")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert page.locator(".sr-flag").count() == 2
    assert "Provisional: only 12 reference swings" in page.inner_text(".sr-outlier")
    frame = page.frame_locator("iframe")
    clock = frame.locator("#clock")
    # The report opens at impact. The model has 15 samples 0.1 s apart.
    # Browsers pause a frame that is off screen; it must catch up once in view.
    page.locator("iframe").scroll_into_view_if_needed()
    page.wait_for_timeout(1500)
    assert clock.inner_text() in ("1.000 s", "1.100 s")
    frame.locator("#events button", has_text="Top").click()
    page.wait_for_timeout(300)
    ends = page.locator(".sr-chart svg").evaluate_all(
        "all => all.map(s => [...s.querySelectorAll('line')].at(-1).getAttribute('x1') / s.viewBox.baseVal.width)"
    )
    assert max(ends) - min(ends) < 1e-6, "charts stand at different instants"
    page.locator(".sr-chart svg").first.press("ArrowRight")
    assert problems == []
    page.close()


def test_viewer_draws_each_layer(chrome: Any, tmp_path: Path) -> None:
    (tmp_path / "v.html").write_bytes(render_viewer(synthetic_scene(15)).encode())
    page = chrome.new_page(viewport={"width": 390, "height": 844}, offline=True)
    page.set_default_timeout(8000)
    page.goto((tmp_path / "v.html").as_uri())
    picture = "document.getElementById('gl').toDataURL()"
    page.wait_for_timeout(500)
    seen = {page.evaluate(picture)}
    for home in ("layers", "views"):
        for button in page.locator(f"#{home} button").all()[:4]:
            button.click()
            page.wait_for_timeout(150)
            seen.add(page.evaluate(picture))
    # Three-Quarter is the opening view; the other seven clicks change the picture.
    assert len(seen) >= 8
    page.close()
