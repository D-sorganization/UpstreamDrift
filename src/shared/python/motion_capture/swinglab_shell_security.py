"""Offline HTML shell CSP, XSS escaping, and zero-alloc playback guards (#17920)."""

from __future__ import annotations

import base64
import gc
import hashlib
import json
import math
import re
import tracemalloc
from collections.abc import Callable
from dataclasses import dataclass
from html import escape as _html_escape
from html.parser import HTMLParser
from typing import Any, Final

STRICT_OFFLINE_CSP: Final[str] = (
    "default-src 'none'; script-src 'self' 'unsafe-inline'; "
    "style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
    "font-src 'self' data:; connect-src 'none'; object-src 'none'; "
    "base-uri 'none'; form-action 'none'"
)
VENDORED_SCRIPT_SHA256_ALLOWLIST: Final[frozenset[str]] = frozenset(
    {
        # src/apps/putting_studio/vendor/three.min.js (Three.js r128, raw & stripped)
        "9274bbcec8d96168626c732b5d31c775aa8cfb7eaa0599bec0c175908a2c1ce2",
        "e88777b710dc240de9ae99424dae9b140f708f11ec8bc39440f7fcfae3ffd601",
    }
)
_EXPECTED_CSP = frozenset(" ".join(p.split()) for p in STRICT_OFFLINE_CSP.split(";"))
_ESC_DST = (r"\u003c", r"\u003e", r"\u0026", r"\/", r"\u2028", r"\u2029")
_JSON_TRANS = str.maketrans(dict(zip("<>&/\u2028\u2029", _ESC_DST, strict=True)))
_IC, _IS = re.IGNORECASE, re.IGNORECASE | re.DOTALL
_URL_ATTRS: Final[frozenset[str]] = frozenset(
    {
        "src",
        "href",
        "data",
        "poster",
        "action",
        "formaction",
        "xlink:href",
        "ping",
        "srcset",
        "background",
    }
)
_PRE_CSP_ALLOWED_TAGS: Final[frozenset[str]] = frozenset(
    {"html", "head", "meta", "title"}
)
_DISALLOWED_TAGS: Final[frozenset[str]] = frozenset(
    {
        "base",
        "iframe",
        "math",
        "noembed",
        "noframes",
        "noscript",
        "plaintext",
        "svg",
        "template",
        "textarea",
        "xmp",
    }
)
_SELF_CLOSING_DISALLOWED_TAGS: Final[frozenset[str]] = frozenset(
    {"script", "style", "title"}
)
_ASCII_WS = r"[ \t\n\r\f]"
_ASCII_WS_RE = re.compile(rf"{_ASCII_WS}+")
_CANONICAL_PREFIX_RE = re.compile(
    rf"\A{_ASCII_WS}*<!DOCTYPE{_ASCII_WS}+html>"
    rf"{_ASCII_WS}*<html(?:{_ASCII_WS}+lang=(?:\"[A-Za-z0-9-]+\"|'[A-Za-z0-9-]+'))?>"
    rf"{_ASCII_WS}*<head>"
    rf"(?:{_ASCII_WS}*(?:<meta{_ASCII_WS}+charset=(?:\"utf-8\"|'utf-8')>"
    rf"|<title>[^<]*</title>))*"
    rf"{_ASCII_WS}*<meta{_ASCII_WS}+"
    rf"http-equiv=(?:\"Content-Security-Policy\"|'Content-Security-Policy')"
    rf"{_ASCII_WS}+content=(?:\"([^\"]*)\"|'([^']*)')>",
    _IC,
)
_JS_NET_RE = re.compile(
    r"""(?:\bfetch\s*\(|\bXMLHttpRequest\b|\bWebSocket\b|\bEventSource\b"""
    r"""|\bnavigator\s*\.\s*sendBeacon\s*\("""
    r"""|\b(?:import|export)\b[^;\n]*?["']\s*(?:https?:|//)"""
    r"""|\bimport\s*\(\s*["']\s*(?:https?:|//)|\bimportScripts\s*\(\s*["']\s*(?:https?:|//))""",
    _IS,
)
_JS_SINK_RE = re.compile(
    r"""(?:\b(?:innerHTML|outerHTML|insertAdjacentHTML)\b|\beval\s*\("""
    r"""|\bdocument\s*\.\s*write(?:ln)?\s*\(|\bnew\s+Function\s*\()""",
    re.DOTALL,
)
_CSS_URL_RE = re.compile(
    r"""url\(\s*(?:"([^"]*)"|'([^']*)'|([^)\s"']+))\s*\)""",
    _IS,
)
_PNG_DATA_RE = re.compile(r"data:image/png;base64,([A-Za-z0-9+/]+={0,2})", _IC)
_SVG_DATA_RE = re.compile(r"data:image/svg\+xml(;[^,]*)?,(.*)", _IS)
_SVG_BAD_RE = re.compile(
    r"(?:<\s*(?:script|foreignobject)\b|javascript\s*:|\bon[a-z]+\s*=)",
    _IC,
)
_PCT_RE = re.compile(r"%([0-9a-fA-F]{2})")
_SCRIPT_BREAKOUT_RE = re.compile(r"""<\s*/?\s*script\b|<!--""", _IC)


class ShellSecurityError(ValueError):
    """Base error for SwingLab offline shell security and allocation checks."""


class CspViolationError(ShellSecurityError):
    """Raised on CSP, external-network, or data-URI allowlist violations."""


class XssPayloadError(ShellSecurityError):
    """Raised on hostile labels, unsafe JSON payloads, or forbidden DOM sinks."""


class PlaybackAllocationError(ShellSecurityError):
    """Raised on per-frame JS or Python playback allocation regressions."""


@dataclass(frozen=True, slots=True)
class ShellAuditReport:
    """Audit result for an offline SwingLab HTML shell document."""

    csp_verified: bool
    checked_bytes: int
    violations: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class AllocationReport:
    """Steady-state Python playback allocation measurement result."""

    warmup_frames: int
    measured_frames: int
    net_alloc_bytes: int
    alloc_blocks: int
    passed: bool


def _req_int(val: Any, name: str, lo: int, hi: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < lo:
        raise ShellSecurityError(f"{name} must be an int >= {lo}")
    if hi is not None and val > hi:
        raise ShellSecurityError(f"{name} exceeds max {hi}")
    return val


def _validate_data_uri(uri: str) -> None:
    try:
        if png := _PNG_DATA_RE.fullmatch(uri):
            base64.b64decode(png[1], validate=True)
            return
        if svg := _SVG_DATA_RE.fullmatch(uri):
            if ";base64" in (svg[1] or "").lower():
                text = base64.b64decode(svg[2], validate=True).decode()
            else:
                text = _PCT_RE.sub(lambda x: chr(int(x[1], 16)), svg[2])
            if not _SVG_BAD_RE.search(text):
                return
    except (ValueError, UnicodeDecodeError) as exc:
        raise CspViolationError(f"Invalid data URI: {exc}") from exc
    raise CspViolationError("Disallowed or unsafe data: URI")


def _audit_url_value(value: str, *, tag: str, attr: str) -> None:
    v = value.strip()
    if not v:
        return
    if re.match(r"^(?:https?|wss?|ftp)\s*:|^//", v, _IC):
        raise CspViolationError(f"Disallowed external URL in <{tag} {attr}>")
    if re.match(r"^(?:javascript|vbscript)\s*:", v, _IC):
        raise XssPayloadError(f"Disallowed script URI in <{tag} {attr}>")
    if re.match(r"^data\s*:", v, _IC):
        if tag in {"script", "iframe"}:
            raise CspViolationError(f"Disallowed data: URI in <{tag} {attr}>")
        _validate_data_uri(v)


def _audit_srcset(value: str, *, tag: str) -> None:
    if re.search(r"(?:https?|wss?|ftp)\s*:|//", value, _IC):
        raise CspViolationError(f"Disallowed external URL in <{tag} srcset>")
    if re.search(r"(?:javascript|vbscript)\s*:", value, _IC):
        raise XssPayloadError(f"Disallowed script URI in <{tag} srcset>")
    for m in re.finditer(r"data:[^\s,]+(?:,[^\s]+)?", value, _IC):
        _validate_data_uri(m.group(0))


def _audit_css_text(css: str) -> None:
    if re.search(r"@import\b", css, _IC):
        raise CspViolationError("Disallowed CSS @import in offline shell")
    for m in _CSS_URL_RE.finditer(css):
        _audit_url_value(m[1] or m[2] or m[3] or "", tag="style", attr="url")
    if re.search(r"""url\(\s*["']?\s*(?:https?:)?//""", css, _IS):
        raise CspViolationError("Disallowed external CSS url() in offline shell")


def _validate_csp_content(raw_content: str) -> None:
    if "&" in raw_content:
        raise CspViolationError("HTML character references are disallowed in CSP")
    dirs = [
        _ASCII_WS_RE.sub(" ", stripped)
        for part in raw_content.split(";")
        if (stripped := part.strip(" \t\n\r\f"))
    ]
    if len(dirs) != len(_EXPECTED_CSP) or frozenset(dirs) != _EXPECTED_CSP:
        raise CspViolationError("CSP mismatch with STRICT_OFFLINE_CSP")


def _verify_canonical_csp_prefix(html: str) -> None:
    match = _CANONICAL_PREFIX_RE.match(html)
    if match is None:
        raise CspViolationError(
            "HTML shell must start with canonical doctype, <html>, <head>, "
            "and literal CSP <meta> tag"
        )
    raw_content = match.group(1) if match.group(1) is not None else match.group(2)
    _validate_csp_content(raw_content or "")


def _audit_script_text(script_type: str, text: str) -> None:
    h_raw = hashlib.sha256(text.encode("utf-8")).hexdigest()
    h_strip = hashlib.sha256(text.strip().encode("utf-8")).hexdigest()
    is_vendored = (
        h_raw in VENDORED_SCRIPT_SHA256_ALLOWLIST
        or h_strip in VENDORED_SCRIPT_SHA256_ALLOWLIST
    )
    if not is_vendored and "<!--" in text:
        raise XssPayloadError("HTML comment opener '<!--' disallowed in script")
    if script_type == "application/json":
        return
    if script_type == "importmap":
        if re.search(r"(?:https?:)?//", text, _IC):
            raise CspViolationError("Disallowed remote URL in importmap")
        return
    if not is_vendored and _JS_NET_RE.search(text):
        raise CspViolationError("Disallowed external network reference in script")
    if _JS_SINK_RE.search(text):
        raise XssPayloadError("Forbidden DOM sink or eval in script")


class _OfflineShellParser(HTMLParser):
    """HTML parser enforcing strict offline CSP placement and attribute hygiene."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.in_head = False
        self.head_closed = False
        self.in_body = False
        self._in_title = False
        self.seen_pre_csp_disallowed = False
        self.csp_verified = False
        self._raw_tag: str | None = None
        self._script_type = ""
        self._raw_chunks: list[str] = []
        self.scripts: list[tuple[str, str]] = []
        self.styles: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Audit element attributes, CSP placement, and raw script/style opening tags."""
        t = tag.lower()
        attr_map: dict[str, str] = {}
        for name, value in attrs:
            aname = name.lower()
            aval = "" if value is None else value
            if aname.startswith("on"):
                raise XssPayloadError(f"Inline event handler disallowed: {aname}")
            if aname == "style":
                _audit_css_text(aval)
            elif aname == "srcset":
                _audit_srcset(aval, tag=t)
            elif aname in _URL_ATTRS:
                _audit_url_value(aval, tag=t, attr=aname)
            attr_map.setdefault(aname, aval)

        if t in _DISALLOWED_TAGS:
            raise CspViolationError(f"Disallowed <{t}> element in offline shell")

        if not self.csp_verified and t not in _PRE_CSP_ALLOWED_TAGS:
            self.seen_pre_csp_disallowed = True

        if t == "head":
            if not self.head_closed and not self.in_body:
                self.in_head = True
        elif t == "body":
            self.in_head = False
            self.head_closed = True
            self.in_body = True
        elif t == "title":
            self._in_title = True
        elif t == "meta":
            raw_http_equiv = attr_map.get("http-equiv", "")
            if raw_http_equiv.strip().lower() == "refresh":
                raise CspViolationError("Meta refresh navigation is disallowed")
            if raw_http_equiv.lower() == "content-security-policy":
                if (
                    not self.in_head
                    or self.in_body
                    or self.head_closed
                    or self._in_title
                ):
                    raise CspViolationError("CSP meta tag must appear inside <head>")
                if self.seen_pre_csp_disallowed:
                    raise CspViolationError(
                        "CSP meta tag must precede non-metadata tags and text in <head>"
                    )
                _validate_csp_content(attr_map.get("content", ""))
                self.csp_verified = True

        if t == "script":
            self._raw_tag = "script"
            self._script_type = (
                attr_map.get("type", "").split(";", 1)[0].strip().lower()
            )
            self._raw_chunks = []
        elif t == "style":
            self._raw_tag = "style"
            self._raw_chunks = []

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Reject self-closing rawtext/RCDATA tags and audit void elements."""
        t = tag.lower()
        if t in _SELF_CLOSING_DISALLOWED_TAGS:
            raise CspViolationError(f"Self-closing <{t}/> tag is disallowed")
        super().handle_startendtag(tag, attrs)

    def handle_comment(self, data: str) -> None:
        """Reject HTML comments to prevent parser-differential bypasses."""
        raise CspViolationError("HTML comments are disallowed in offline shell")

    def unknown_decl(self, data: str) -> None:
        """Reject CDATA and unknown HTML declarations."""
        raise CspViolationError(
            "HTML declarations and CDATA are disallowed in offline shell"
        )

    def handle_pi(self, data: str) -> None:
        """Reject HTML processing instructions."""
        raise CspViolationError(
            "HTML processing instructions are disallowed in offline shell"
        )

    def handle_data(self, data: str) -> None:
        """Buffer raw script/style text and flag pre-CSP text outside ``<title>``."""
        if self._raw_tag is not None:
            self._raw_chunks.append(data)
        elif not self.csp_verified and not self._in_title and data.strip(" \t\n\r\f"):
            self.seen_pre_csp_disallowed = True

    def handle_endtag(self, tag: str) -> None:
        """Close ``<head>``/``<title>`` state and flush buffered ``<script>``/``<style>`` content."""
        t = tag.lower()
        if t == "head":
            self.in_head = False
            self.head_closed = True
        elif t == "title":
            self._in_title = False
        if t == self._raw_tag:
            self._flush_raw()

    def _flush_raw(self) -> None:
        text = "".join(self._raw_chunks)
        if self._raw_tag == "script":
            self.scripts.append((self._script_type, text))
        elif self._raw_tag == "style":
            self.styles.append(text)
        self._raw_tag = None
        self._script_type = ""
        self._raw_chunks = []

    def finalize(self) -> None:
        """Close the HTML parser and flush any unterminated raw script/style buffer."""
        self.close()
        if self._raw_tag is not None:
            self._flush_raw()


def safe_json_for_script_tag(
    payload: Any, *, max_depth: int = 32, max_bytes: int = 10_485_760
) -> str:
    """Serialize *payload* safely for embedding inside an HTML ``<script>`` tag."""
    d_cap = _req_int(max_depth, "max_depth", 1, 32)
    b_cap = _req_int(max_bytes, "max_bytes", 1)
    stack: list[tuple[Any, int, bool]] = [(payload, 0, False)]
    ancestors: set[int] = set()
    vals: list[Any] = []
    while stack:
        node, depth, exiting = stack.pop()
        if exiting:
            ancestors.remove(id(node))
            cut = len(vals) - len(node)
            items = vals[cut:]
            vals[cut:] = [
                dict(zip(node, items, strict=True)) if isinstance(node, dict) else items
            ]
        elif isinstance(node, (dict, list, tuple)):
            if depth + 1 > d_cap or id(node) in ancestors:
                raise XssPayloadError("JSON depth exceeded or cyclic payload")
            ancestors.add(id(node))
            stack.append((node, depth + 1, True))
            kids = tuple(node.values()) if isinstance(node, dict) else tuple(node)
            stack.extend((c, depth + 1, False) for c in reversed(kids))
        elif isinstance(node, float) and not math.isfinite(node):
            raise XssPayloadError("Non-finite float in JSON payload")
        else:
            vals.append(0.0 if isinstance(node, float) and node == 0.0 else node)
    try:
        out = json.dumps(
            vals[0], ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).translate(_JSON_TRANS)
    except (TypeError, ValueError) as exc:
        raise ShellSecurityError(f"JSON serialization failed: {exc}") from exc
    if len(out.encode("utf-8")) > b_cap:
        raise ShellSecurityError("Serialized JSON payload exceeds max_bytes")
    return out


def sanitize_display_label(raw: Any, *, max_len: int = 128) -> str:
    """Validate and HTML-escape an untrusted display label for HTML interpolation.

    Returns HTML-escaped text suitable for direct HTML text/attribute embedding
    (not for JavaScript ``textContent`` assignment, which does not decode entities).
    """
    limit = _req_int(max_len, "max_len", 1)
    if type(raw) is not str or re.search(r"[\x00-\x1f\x7f/\\]|\.\.", raw):
        raise XssPayloadError("Display label contains disallowed chars or path tokens")
    cleaned = raw.strip()
    xss = r"(?:<\s*(?:script|svg|img)\b|\bon[a-z]+\s*=|javascript\s*:)"
    if not cleaned or len(cleaned) > limit or re.search(xss, cleaned, _IC):
        raise XssPayloadError("Display label failed sanitization contract")
    return _html_escape(cleaned, quote=True)


def audit_offline_html_shell(html: str) -> ShellAuditReport:
    """Verify strict offline CSP, zero external network egress, and safe DOM sinks."""
    if type(html) is not str or not html.strip():
        raise CspViolationError("HTML shell must be a non-empty str")
    _verify_canonical_csp_prefix(html)
    parser = _OfflineShellParser()
    parser.feed(html)
    parser.finalize()
    if not parser.csp_verified:
        raise CspViolationError("Missing valid CSP meta tag in <head>")
    for css in parser.styles:
        _audit_css_text(css)
    for script_type, script_text in parser.scripts:
        _audit_script_text(script_type, script_text)
    return ShellAuditReport(True, len(html.encode("utf-8")), ())


def audit_playback_js_loop(
    js_source: str, *, loop_fn_name: str = "stepPlayback"
) -> None:
    """Statically audit JS playback loop function bodies for Three.js scene/object churn.

    Checks the target loop function body (and ``advanceFrame``, if defined) for
    ``new THREE.*``, ``.dispose()``, and ``scene.add``/``scene.remove`` calls.
    This is a local syntactic guard and does not perform interprocedural analysis.
    """
    id_p = r"[A-Za-z_$][\w$]*"
    if type(js_source) is not str or not js_source.strip():
        raise ShellSecurityError("js_source must be a non-empty str")
    if type(loop_fn_name) is not str or not re.fullmatch(id_p, loop_fn_name):
        raise ShellSecurityError("loop_fn_name must be a valid JS identifier")
    if _SCRIPT_BREAKOUT_RE.search(js_source):
        raise XssPayloadError("script_body contains HTML script/comment breakout")

    def _bal(txt: str, start: int, lo: str, hi: str) -> tuple[str, int]:
        depth = 0
        for i in range(start, len(txt)):
            depth += (txt[i] == lo) - (txt[i] == hi)
            if depth == 0:
                return txt[start + 1 : i], i + 1
        raise PlaybackAllocationError(f"Unbalanced '{lo}{hi}' in JS loop")

    strip_p = r"""//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`"""
    alloc_p = r"\bnew\s+THREE\.|\.\s*dispose\s*\(|\bscene\s*\.\s*(?:add|remove)\s*\("
    clean = re.sub(strip_p, " ", js_source)
    for fn in {loop_fn_name, "advanceFrame"}:
        hits = list(re.finditer(rf"\bfunction\s+{re.escape(fn)}\s*\(", clean))
        if not hits and fn == loop_fn_name:
            raise PlaybackAllocationError(f"Missing playback loop function: {fn}")
        for m in hits:
            _, pos = _bal(clean, m.end() - 1, "(", ")")
            brace = clean.find("{", pos)
            if brace < 0 or clean[pos:brace].strip():
                raise PlaybackAllocationError(f"Malformed JS function body: {fn}")
            if re.search(alloc_p, _bal(clean, brace, "{", "}")[0]):
                raise PlaybackAllocationError(f"Per-frame allocation in {fn}")


def measure_playback_allocations(
    step_fn: Callable[[int], Any],
    *,
    frames: int = 300,
    warmup: int = 16,
    max_net_alloc_bytes: int = 0,
    max_alloc_blocks: int = 0,
) -> AllocationReport:
    """Measure net retained Python heap growth across repeated playback frames.

    Uses ``tracemalloc`` snapshot diffs around the measured loop with gc
    disabled during measurement, so cyclic per-frame garbage stays traced
    instead of being collected before the end snapshot (which would mask
    per-frame allocations). Snapshot filtering happens outside the traced
    window so filter machinery does not pollute the diff.
    """
    if not callable(step_fn):
        raise ShellSecurityError("step_fn must be callable")
    n_f, n_w = _req_int(frames, "frames", 1), _req_int(warmup, "warmup", 0)
    b_cap = _req_int(max_net_alloc_bytes, "max_net_alloc_bytes", 0)
    k_cap = _req_int(max_alloc_blocks, "max_alloc_blocks", 0)
    for i in range(n_w):
        step_fn(i)
    was_on = tracemalloc.is_tracing()
    gc_was_on = gc.isenabled()
    flts = [
        tracemalloc.Filter(False, p)
        for p in (tracemalloc.__file__, __file__, "<frozen *>")
    ]
    try:
        if was_on:
            tracemalloc.clear_traces()
        else:
            tracemalloc.start()
        gc.disable()
        raw_before = tracemalloc.take_snapshot()
        for i in range(n_f):
            step_fn(i)
        raw_after = tracemalloc.take_snapshot()
    finally:
        if gc_was_on:
            gc.enable()
        if not was_on and tracemalloc.is_tracing():
            tracemalloc.stop()
    before = raw_before.filter_traces(flts)
    after = raw_after.filter_traces(flts)
    diff = after.compare_to(before, "lineno")
    net_b = max(0, sum(s.size_diff for s in diff if s.size_diff > 0))
    blocks = max(0, sum(s.count_diff for s in diff if s.count_diff > 0))
    if net_b > b_cap or blocks > k_cap:
        raise PlaybackAllocationError(f"Allocated {net_b} bytes in {blocks} blocks")
    return AllocationReport(n_w, n_f, net_b, blocks, True)


def build_offline_shell_html(
    title: str,
    payload: Any,
    script_body: str,
    *,
    max_payload_bytes: int = 10_485_760,
    loop_fn_name: str = "stepPlayback",
) -> str:
    """Build and self-audit a strict offline SwingLab HTML shell document."""
    t = sanitize_display_label(title)
    p = safe_json_for_script_tag(payload, max_bytes=max_payload_bytes)
    audit_playback_js_loop(script_body, loop_fn_name=loop_fn_name)
    if re.search(r"</\s*script\b", script_body, _IC):
        raise XssPayloadError("script_body must not contain a closing </script> tag")
    doc = (
        f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        f'<meta http-equiv="Content-Security-Policy" content="{STRICT_OFFLINE_CSP}">'
        f'<title>{t}</title></head><body><h1 id="swinglab-title">{t}</h1>'
        f'<div id="hud"></div><script id="swinglab-payload" type="application/json">'
        f"{p}</script><script>{script_body}</script></body></html>"
    )
    audit_offline_html_shell(doc)
    return doc
