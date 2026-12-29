"""Exercise the shareable RW3 artifact in isolation, with synthetic input only."""

import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]
VIEWER = Path(__file__).resolve().parents[3] / "src/motion_capture/rw3_viewer"
NODE_TESTS = (
    Path(__file__).resolve().with_name("rw3_viewer.test.mjs"),
    Path(__file__).resolve().with_name("rw3_viewer_traces_rail.test.mjs"),
)


def test_rw3_viewer_node_suite() -> None:
    """Run Node unit tests covering viewer guards, segmented traces, status rail, and core edges."""
    node = shutil.which("node")
    assert node, "Node is required to run rw3_viewer Node tests"
    proc = subprocess.run(
        [node, "--test", *(str(p) for p in NODE_TESTS)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"


@pytest.fixture()
def bundle(tmp_path: Path) -> Path:
    """Move only the built HTML to the browser's working directory."""
    node = shutil.which("node")
    assert node, "Node is required to package the viewer"
    target = tmp_path / "viewer.html"
    subprocess.run(
        [node, str(VIEWER / "build.mjs"), str(target)],
        check=True,
        cwd=tmp_path,
        timeout=15,
    )
    assert list(tmp_path.iterdir()) == [target]
    assert (VIEWER / "core.mjs").read_bytes() in target.read_bytes()
    return target


@pytest.mark.parametrize("width", [1280, 390])
def test_offline_inspection(bundle: Path, width: int) -> None:
    """Scrub, inspect and export locally at both required viewport sizes."""
    api = pytest.importorskip("playwright.sync_api")
    with api.sync_playwright() as pw:
        browser = (
            shutil.which("google-chrome")
            or shutil.which("chromium")
            or pw.chromium.executable_path
        )
        if not Path(browser).is_file():
            pytest.skip("Install Chromium for offline browser checks")
        with pw.chromium.launch(executable_path=browser) as chrome:
            page = chrome.new_page(
                viewport={"width": width, "height": 844}, offline=True
            )
            page.set_default_timeout(4000)
            problems: list[str] = []
            page.on(
                "request",
                lambda r: problems.append(r.url) if r.url != bundle.as_uri() else None,
            )
            page.on("pageerror", lambda e: problems.append(str(e)))
            page.on(
                "console",
                lambda m: problems.append(m.text) if m.type == "error" else None,
            )
            page.goto(bundle.as_uri())
            page.locator("#demo").click()
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            assert page.locator("canvas").count() == 2
            for canvas in page.locator("canvas").all():
                assert canvas.evaluate("""c => new Set(new Uint32Array(
                    c.getContext('2d').getImageData(0,0,c.width,c.height).data.buffer)).size > 20""")
            page.locator("#plot").click(position={"x": 100, "y": 40})
            assert 0 < int(page.locator("#frame").input_value()) < 239
            page.locator("#play").click()
            api.expect(page.locator("#frame")).to_have_value("239")
            page.locator("#item").select_option(label="Club")
            page.locator("#search").fill("|Z")
            assert "Club|Z" in page.locator("#data").inner_text()
            assert "Head|" not in page.locator("#data").inner_text()
            with page.expect_download() as download:
                page.locator("#full").click()
            csv = download.value.path().read_text().splitlines()
            assert len(csv) == 241 and csv[0].startswith("frame,time_s,Club|X")
            with page.expect_download() as plotted:
                page.locator("#subset").click()
            assert (
                "Club speed (m/s)" in plotted.value.path().read_text().splitlines()[0]
            )
            payload = b"[Samples]\n1\n[Data]\nA|X\tA|Y\t\n0\t2\n1\tNaN\n"
            page.locator("#file").set_input_files(
                {"name": "test.rw3", "mimeType": "text/plain", "buffer": payload}
            )
            api.expect(page.locator("#summary")).to_contain_text("1 malformed")
            assert page.locator("#frame").get_attribute("max") == "1"
            page.locator("#stats").click()
            assert "A|Y" in page.locator("#data").inner_text()
            with page.expect_download() as meta:
                page.locator("#meta").click()
            metadata = meta.value.path().read_text()
            assert "test.rw3" not in metadata and '"sample_count_delta": 1' in metadata
            assert not problems


@pytest.mark.parametrize("width", [1280, 390])
def test_offline_traces_rail_and_diagnostics(bundle: Path, width: int) -> None:
    """Status rail ticks, next-gap jump, and hover diagnostics work offline at 1280 and 390."""
    api = pytest.importorskip("playwright.sync_api")
    header = (
        "[Units]\ncms\n[Sample Rate]\n200\n[Samples]\n40\n[Items]\n2\n[Subitems]\n3\n"
        "[Data]\nClub|X\tClub|Y\tClub|Z\tLHand|X\tLHand|Y\tLHand|Z\t"
    )
    rows = [
        f"NaN\tNaN\tNaN\t{f}\t5\t50"
        if 10 <= f <= 12
        else (
            "NaN\tNaN\tNaN\tNaN\tNaN\tNaN"
            if 22 <= f <= 28
            else f"{f * 2}\t{f}\t{20 + f * 0.5}\t{f}\t5\t50"
        )
        for f in range(40)
    ]
    payload = "\n".join([header, *rows]).encode("utf-8")
    with api.sync_playwright() as pw:
        browser = (
            shutil.which("google-chrome")
            or shutil.which("chromium")
            or pw.chromium.executable_path
        )
        if not Path(browser).is_file():
            pytest.skip("Install Chromium for offline browser checks")
        with pw.chromium.launch(executable_path=browser) as chrome:
            page = chrome.new_page(
                viewport={"width": width, "height": 844}, offline=True
            )
            page.set_default_timeout(4000)
            problems: list[str] = []
            page.on(
                "request",
                lambda r: problems.append(r.url) if r.url != bundle.as_uri() else None,
            )
            page.on("pageerror", lambda e: problems.append(str(e)))
            page.on(
                "console",
                lambda m: problems.append(m.text) if m.type == "error" else None,
            )
            page.goto(bundle.as_uri())
            page.locator("#file").set_input_files(
                {"name": "gap.rw3", "mimeType": "text/plain", "buffer": payload}
            )
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            assert page.locator("#rail [data-state='tracked']").count() >= 1
            assert page.locator("#rail [data-state='interpolated']").count() == 1
            assert page.locator("#rail [data-state='dropout']").count() == 1
            assert not page.locator("#next-gap").is_disabled()
            page.locator("#next-gap").click()
            assert page.locator("#frame").input_value() == "10"
            page.locator("#next-gap").click()
            assert page.locator("#frame").input_value() == "22"
            page.locator("#rail [data-state='dropout']").first.hover()
            diag = page.locator("#diag").inner_text()
            assert "dropout" in diag.lower() and "22" in diag
            assert not problems
