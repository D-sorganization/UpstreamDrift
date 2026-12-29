"""Offline HTML shell CSP, XSS escaping, and zero-alloc playback guards (#17920)."""

from __future__ import annotations

import base64
import gc
import json
import math
import re
import tracemalloc
from collections.abc import Callable
from dataclasses import dataclass
from html import escape as _html_escape
from typing import Any, Final

STRICT_OFFLINE_CSP: Final[str] = (
    "default-src 'none'; script-src 'self' 'unsafe-inline'; "
    "style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
    "font-src 'self' data:; connect-src 'none'; object-src 'none'; "
    "base-uri 'none'; form-action 'none'"
)
_EXPECTED_CSP = frozenset(" ".join(p.split()) for p in STRICT_OFFLINE_CSP.split(";"))
_ESC_DST = (r"\u003c", r"\u003e", r"\u0026", r"\/", r"\u2028", r"\u2029")
_JSON_TRANS = str.maketrans(dict(zip("<>&/\u2028\u2029", _ESC_DST, strict=True)))
_IC, _IS = re.IGNORECASE, re.IGNORECASE | re.DOTALL
_EXT_RE = re.compile(
    r"""(?:<(?:script\b[^>]*\bsrc|link\b[^>]*\bhref)\s*=\s*["']?\s*(?:https?:)?//"""
    r"""|@import\b|url\(\s*["']?\s*(?:https?:)?//|\bfetch\s*\(|\bXMLHttpRequest\b"""
    r"""|\bWebSocket\b|\bEventSource\b|\bnavigator\s*\.\s*sendBeacon\s*\()""",
    _IS,
)
_SINK_RE = re.compile(
    r"""(?:\b(?:innerHTML|outerHTML|insertAdjacentHTML)\b|\beval\s*\("""
    r"""|\bdocument\s*\.\s*write(?:ln)?\s*\(|\bnew\s+Function\s*\("""
    r"""|<[a-zA-Z][^>]*?[\s/]on[a-z]+\s*=)""",
    _IS,
)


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
    """Validate and HTML-escape an untrusted display label or filename."""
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
    attr_p = r"""([\w:.-]+)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+))"""
    spans: list[tuple[int, int]] = []
    for tag in re.finditer(r"<meta\b[^>]*>", html, _IS):
        kv = {m[1].lower(): m[2] or m[3] or m[4] for m in re.finditer(attr_p, tag[0])}
        if kv.get("http-equiv", "").strip().lower() == "content-security-policy":
            raw_c = kv.get("content", "")
            dirs = [" ".join(p.split()) for p in raw_c.split(";") if p.strip()]
            if len(dirs) != len(_EXPECTED_CSP) or frozenset(dirs) != _EXPECTED_CSP:
                raise CspViolationError("CSP mismatch with STRICT_OFFLINE_CSP")
            spans.append(tag.span())
    if not spans or _EXT_RE.search(html):
        raise CspViolationError("Missing CSP or disallowed external network reference")
    scrubbed = html
    for s, e in reversed(spans):
        scrubbed = scrubbed[:s] + scrubbed[e:]
    data_p = r"""(?P<q>["'])(?P<a>data:.*?)(?P=q)|(?P<b>data:[^\s"'<>)]*)"""
    png_p = r"data:image/png;base64,([A-Za-z0-9+/]+={0,2})"
    svg_p = r"data:image/svg\+xml(;[^,]*)?,(.*)"
    svg_bad = r"(?:<\s*(?:script|foreignobject)\b|javascript\s*:|\bon[a-z]+\s*=)"
    pct_p = r"%([0-9a-fA-F]{2})"
    for m in re.finditer(data_p, scrubbed, _IS):
        uri = (m.group("a") or m.group("b") or "").strip()
        try:
            if png := re.fullmatch(png_p, uri, _IC):
                base64.b64decode(png[1], validate=True)
                continue
            if svg := re.fullmatch(svg_p, uri, _IS):
                if ";base64" in (svg[1] or "").lower():
                    text = base64.b64decode(svg[2], validate=True).decode()
                else:
                    text = re.sub(pct_p, lambda x: chr(int(x[1], 16)), svg[2])
                if not re.search(svg_bad, text, _IC):
                    continue
        except (ValueError, UnicodeDecodeError) as exc:
            raise CspViolationError(f"Invalid data URI: {exc}") from exc
        raise CspViolationError("Disallowed or unsafe data: URI")
    if _SINK_RE.search(scrubbed):
        raise XssPayloadError("Forbidden DOM sink, eval, or inline event handler")
    return ShellAuditReport(True, len(html.encode("utf-8")), ())


def audit_playback_js_loop(
    js_source: str, *, loop_fn_name: str = "stepPlayback"
) -> None:
    """Verify JS frame playback loops perform zero per-frame Three.js allocations."""
    id_p = r"[A-Za-z_$][\w$]*"
    if type(js_source) is not str or not js_source.strip():
        raise ShellSecurityError("js_source must be a non-empty str")
    if type(loop_fn_name) is not str or not re.fullmatch(id_p, loop_fn_name):
        raise ShellSecurityError("loop_fn_name must be a valid JS identifier")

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
    """Measure steady-state Python heap allocations across repeated playback frames."""
    if not callable(step_fn):
        raise ShellSecurityError("step_fn must be callable")
    n_f, n_w = _req_int(frames, "frames", 1), _req_int(warmup, "warmup", 0)
    b_cap = _req_int(max_net_alloc_bytes, "max_net_alloc_bytes", 0)
    k_cap = _req_int(max_alloc_blocks, "max_alloc_blocks", 0)
    for i in range(n_w):
        step_fn(i)
    i = 0
    gc.collect()
    was_on = tracemalloc.is_tracing()
    flts = [tracemalloc.Filter(False, p) for p in (tracemalloc.__file__, "<frozen *>")]
    try:
        tracemalloc.clear_traces() if was_on else tracemalloc.start()
        gc.collect()
        before = tracemalloc.take_snapshot().filter_traces(flts)
        for i in range(n_f):
            step_fn(i)
        i = 0
        gc.collect()
        after = tracemalloc.take_snapshot().filter_traces(flts)
    finally:
        if not was_on and tracemalloc.is_tracing():
            tracemalloc.stop()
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
    doc = (
        f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        f'<meta http-equiv="Content-Security-Policy" content="{STRICT_OFFLINE_CSP}">'
        f'<title>{t}</title></head><body><h1 id="swinglab-title">{t}</h1>'
        f'<div id="hud"></div><script id="swinglab-payload" type="application/json">'
        f"{p}</script><script>{script_body}</script></body></html>"
    )
    audit_offline_html_shell(doc)
    return doc
