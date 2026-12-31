"""Write a report document as an offline HTML page: a folder, or one file."""

from __future__ import annotations

import base64
from collections.abc import Callable
import hashlib
from importlib.resources import files
import json
from pathlib import Path
import re
import shutil

from .content import ENOUGH_REFERENCES, Document, validate_document
from .explanations import load_explanations

PROFILES = ("full", "fast")
#: Largest total of videos and pictures inside a one-file report.
MAX_EMBEDDED_BYTES = 200 * 10**6
_TYPES = {".mp4": "video/mp4", ".webm": "video/webm", ".jpg": "image/jpeg"}
_EXPORT = re.compile(r"^export (?=function|const)", re.MULTILINE)
_IMPORT = re.compile(r"^import [^;]*;$", re.MULTILINE)
_TOKEN = re.compile(r"@@([a-z]+)@@")
_POLICY = re.compile(r"script-src '(sha256-[A-Za-z0-9+/=]+)'")


def _data_uri(path: Path) -> str:
    kind = _TYPES.get(path.suffix.lower(), f"image/{path.suffix.lower()[1:]}")
    return f"data:{kind};base64,{base64.b64encode(path.read_bytes()).decode()}"


def _place_media(doc: Document, source: Path, place: Callable[[Path, str], str]) -> int:
    """Point every video and picture at its copy; return the bytes placed."""
    root, placed = source.resolve(), []
    for name, item in doc["items"].items():
        for kind in ("videos", "images"):
            for number, entry in enumerate(item.get(kind, []), start=1):
                path = (root / entry["file"]).resolve()
                if not path.is_relative_to(root) or not path.is_file():
                    raise ValueError(f"items/{name}: no file {entry['file']}")
                placed.append((path, f"{name}-{number}{path.suffix.lower()}", entry))
    size = sum(path.stat().st_size for path, _, _ in placed)
    if place is _embed and size > MAX_EMBEDDED_BYTES:
        raise ValueError("the media is too large for one file; write a folder")
    for path, label, entry in placed:
        entry["file"] = place(path, label)
    return size


def _embed(path: Path, _label: str) -> str:
    return _data_uri(path)


def _without_video(doc: Document) -> None:
    for item in doc["items"].values():
        if item.pop("videos", None) and not (item.get("charts") or item.get("images")):
            item["unavailable"] = "Video left out by the fast profile."


def render_page(doc: Document, viewer_html: str | None = None) -> str:
    """The page of a checked document whose files are already placed.

    ``viewer_html`` is a page of the 3D model viewer. It runs in a sandboxed frame.
    Postcondition: the page asks for nothing on a network, and only the scripts it
    carries may run.
    """
    here = files(__package__)
    # From the top package: importing the reporting package itself takes seconds.
    shared = files("src").joinpath("shared/python/reporting/swing_report")
    parts = (shared / "portfolio_parts.mjs").read_text("utf-8")
    program = (here / "page.mjs").read_text("utf-8")
    script = _EXPORT.sub("", _IMPORT.sub("", f"{parts}\n{program}"))
    digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    policy = [f"sha256-{digest}"]
    if viewer_html is not None:
        found = _POLICY.search(viewer_html)
        if not found:
            raise ValueError("the 3D viewer page has no content policy")
        policy.append(found[1])  # a srcdoc frame also obeys this page's policy
    data = {
        "report": doc,
        "explanations": load_explanations(),
        "enough_references": ENOUGH_REFERENCES,
        "viewer": viewer_html,
    }
    text = json.dumps(data, allow_nan=False, separators=(",", ":"))
    styles = [shared / "portfolio.css", here / "page.css"]
    tokens = {
        "policy": " ".join(f"'{entry}'" for entry in policy),
        "style": "\n".join(style.read_text("utf-8") for style in styles),
        "script": script,
        "data": text.replace("<", "\\u003c"),
    }
    template = (here / "page.html").read_text("utf-8")
    return _TOKEN.sub(lambda match: tokens[match[1]], template)


def write_report(
    document: Document,
    source: Path,
    out: Path,
    *,
    profile: str = "full",
    single_file: bool = False,
    viewer_html: str | None = None,
) -> Path:
    """Write the report and return its HTML file.

    ``source`` is the folder the document's file names start from. ``out`` is a
    folder, or the HTML file itself with ``single_file``.

    Raises:
        ValueError: If the document breaks its contract, a file is missing, or the
            media is too large for one file.
    """
    if profile not in PROFILES:
        raise ValueError(f"profile must be one of {', '.join(PROFILES)}")
    doc = json.loads(json.dumps(validate_document(document)))  # own copy
    if profile == "fast":
        _without_video(doc)

    def copy(path: Path, label: str) -> str:
        target = out / "media" / label
        target.parent.mkdir(parents=True, exist_ok=True)
        if path != target.resolve():
            shutil.copyfile(path, target)
        return f"media/{label}"

    _place_media(doc, source, _embed if single_file else copy)
    page = out if single_file else out / "report.html"
    page.parent.mkdir(parents=True, exist_ok=True)
    page.write_bytes(render_page(doc, viewer_html).encode())
    return page
