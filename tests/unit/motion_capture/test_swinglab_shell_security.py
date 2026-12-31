"""Offline security, XSS, CSP, and zero-alloc tests for SwingLab shell (#17920)."""

from __future__ import annotations

import base64
import json
import math
from pathlib import Path
import tracemalloc
from collections.abc import Callable, Iterable
from typing import Any

import pytest

from src.shared.python.motion_capture import swinglab_shell_security as mod

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]
_REPO_ROOT = Path(__file__).resolve().parents[3]
_THREE_VENDOR_JS = (
    _REPO_ROOT / "src" / "apps" / "putting_studio" / "vendor" / "three.min.js"
)
_VALID_JS = (
    "const s = new Float32Array(9);\n// new THREE.Vector3() ignored\n"
    "function stepPlayback(i) { s[0] = i * 0.01; "
    "document.getElementById('hud').textContent = String(i); }\n"
)


def _shell(body: str, csp: str = mod.STRICT_OFFLINE_CSP) -> str:
    m = f'<meta http-equiv="Content-Security-Policy" content="{csp}">'
    return f"<!DOCTYPE html><html><head>{m}</head><body>{body}</body></html>"


def _rejects(
    exc: type[BaseException], fn: Callable[..., Any], xs: Iterable[Any]
) -> None:
    for item in xs:
        with pytest.raises(exc):
            fn(item)


def test_safe_json_and_label_sanitization() -> None:
    raw_t = "</script><script>alert(1)</script><!-- -->\u2028\u2029&"
    enc = mod.safe_json_for_script_tag({"title": raw_t, "z": -0.0})
    assert "</script>" not in enc.lower() and "-0.0" not in enc
    assert "<!--" not in enc and "-->" not in enc
    assert "\u2028" not in enc and "\u2029" not in enc
    assert "\\u003c" in enc and "\\u003e" in enc and "\\u0026" in enc
    parsed = json.loads(enc)
    assert parsed["title"] == raw_t and math.copysign(1.0, parsed["z"]) == 1.0
    hostile: list[object] = (
        '<svg onload=alert(1)>\n<img src=x onerror=alert(1)>\n" onclick="alert(1)\n'
        '"><script>alert(1)</script>.c3d\n../../etc/passwd\nswing\x00file.c3d\n'
        "bad\x07bell.c3d\njavascript:alert(1)\n   "
    ).splitlines() + ["a" * 129, 123]
    _rejects(mod.XssPayloadError, mod.sanitize_display_label, hostile)
    assert mod.sanitize_display_label(' A "B" & C ') == "A &quot;B&quot; &amp; C"


def test_build_and_audit_offline_shell_csp_network_and_sinks() -> None:
    audit = mod.audit_offline_html_shell
    doc = mod.build_offline_shell_html("Driver Trial 01", {"frames": [0.0]}, _VALID_JS)
    rep = audit(doc)
    assert rep.csp_verified and rep.violations == () and mod.STRICT_OFFLINE_CSP in doc
    png = "data:image/png;base64," + base64.b64encode(b"\x89PNG").decode()
    svg = "data:image/svg+xml;base64," + base64.b64encode(b"<svg/>").decode()
    assert audit(_shell(f'<img src="{png}"><img src="{svg}">')).csp_verified
    bad_net = (
        '<script src="https://cdn.example.com/three.min.js"></script>\n'
        '<link rel="stylesheet" href="//cdn.example.com/app.css">\n'
        '<img src="https://cdn.example.com/pixel.png">\n'
        '<iframe src="https://evil.example/frame"></iframe>\n'
        '<script type=module>import "https://cdn.example.com/m.js";</script>\n'
        '<meta http-equiv="refresh" content="0;url=https://e.example/">\n'
        "<style>@import url(https://fonts.example.com/a.css);</style>\n"
        "<style>body{background:url(http://cdn.example.com/bg.png)}</style>\n"
        "<script>fetch('https://example.com/x')</script>\n"
        "<script>new WebSocket('wss://example.com')</script>\n"
        "<script>navigator.sendBeacon('/x')</script>\n"
        '<img src="data:image/svg+xml,<svg onload=alert(1)>">\n'
        '<img src="data:image/svg+xml;base64,PHN2Zz48c2NyaXB0PjE8L3NjcmlwdD48L3N2Zz4=">\n'
        '<iframe src="data:text/html,<script>alert(1)</script>"></iframe>\n'
        '<img src="data:image/png;base64,not_valid_b64!">'
    ).splitlines()
    _rejects(mod.CspViolationError, lambda s: audit(_shell(s)), bad_net)
    rel = mod.STRICT_OFFLINE_CSP.replace("connect-src 'none'", "connect-src 'self'")
    meta_csp = f'<meta http-equiv="Content-Security-Policy" content="{mod.STRICT_OFFLINE_CSP}">'
    bad_csp = (
        "",
        "<html></html>",
        _shell("", "default-src *"),
        _shell("", rel),
        f"<!DOCTYPE html><html><head><!-- {meta_csp} --></head><body></body></html>",
        f"<!DOCTYPE html><html><head></head><body>{meta_csp}</body></html>",
        f"<!DOCTYPE html><html><head><script>const x = '{meta_csp}';</script></head><body></body></html>",
        f"<!DOCTYPE html><html><head><script>const a = 1;</script>{meta_csp}</head><body></body></html>",
        f'<!DOCTYPE html><html><head>{meta_csp}<meta http-equiv="refresh" content="0;url=https://e.example/"></head><body></body></html>',
    )
    _rejects(mod.CspViolationError, audit, bad_csp)
    sinks = (
        "<script>el.innerHTML=x;</script>\n<script>el.outerHTML=x;</script>\n"
        "<script>el.insertAdjacentHTML('beforeend',x);</script>\n"
        "<script>document.write(x);</script>\n<script>eval(x);</script>\n"
        "<script>new Function('return 1')();</script>\n"
        '<button onclick="alert(1)">x</button>'
    ).splitlines()
    _rejects(mod.XssPayloadError, lambda s: audit(_shell(s)), sinks)
    with pytest.raises(mod.XssPayloadError):
        mod.build_offline_shell_html(
            "Breakout",
            {"ok": True},
            f"{_VALID_JS}\n// </script><script>alert(1)</script>",
        )


def test_audit_accepts_safe_js_json_and_vendored_threejs() -> None:
    safe_js = (
        "const o = {data: 1};\n"
        "function stepPlayback(n) {\n"
        "  for (let i = 0; i < n; i++) { let onset = i; o.data = onset; }\n"
        "}\n"
    )
    doc = mod.build_offline_shell_html(
        "Safe Viewer",
        {"note": "raw data: ok", "doc": "mentions innerHTML safely"},
        safe_js,
    )
    assert mod.audit_offline_html_shell(doc).csp_verified

    three_src = _THREE_VENDOR_JS.read_text(encoding="utf-8")
    with_three = _shell(f"<script>{three_src}</script><script>{safe_js}</script>")
    assert mod.audit_offline_html_shell(with_three).csp_verified

    tampered = _shell(f"<script>{three_src}\nfetch('https://evil.example');</script>")
    with pytest.raises(mod.CspViolationError):
        mod.audit_offline_html_shell(tampered)


def test_playback_js_loop_allocations_and_edge_cases() -> None:
    enc_fn, alloc = mod.safe_json_for_script_tag, mod.measure_playback_allocations
    mod.audit_playback_js_loop(_VALID_JS)
    bad_js = (
        "function stepPlayback(i){const g=new THREE.BufferGeometry();g.dispose();}\n"
        "function stepPlayback(i){scene.add(m);}\nconst x = 1;"
    ).splitlines() + [
        "function stepPlayback(i){}\nfunction advanceFrame(i){scene.remove(m);}"
    ]
    _rejects(mod.PlaybackAllocationError, mod.audit_playback_js_loop, bad_js)
    pool, was_on = [0.0] * 32, tracemalloc.is_tracing()
    rep = alloc(lambda i: pool.__setitem__(i & 31, 1.0), frames=300)
    assert rep.passed and rep.net_alloc_bytes == 0 and rep.alloc_blocks == 0
    assert tracemalloc.is_tracing() is was_on
    retained: list[bytes] = []
    with pytest.raises(mod.PlaybackAllocationError):
        alloc(lambda _: retained.append(bytes(256)))
    bad_lim = (
        lambda: enc_fn({}, max_depth=True),  # type: ignore[arg-type]
        lambda: alloc(lambda _: None, frames=True),  # type: ignore[arg-type]
        lambda: enc_fn({"blob": "a" * 2048}, max_bytes=128),
    )
    _rejects(mod.ShellSecurityError, lambda fn: fn(), bad_lim)
    cyclic: dict[str, object] = {}
    cyclic["self"] = cyclic
    deep: object = 0
    for _ in range(35):
        deep = [deep]
    vals = ({"x": math.nan}, {"x": math.inf}, {"x": -math.inf}, cyclic, deep)
    _rejects(mod.XssPayloadError, lambda x: enc_fn(x, max_depth=32), vals)


def test_audit_rejects_additional_external_network_refs() -> None:
    audit = mod.audit_offline_html_shell
    bad_ext = (
        "<style>body{background:url(https:cdn.example.com/bg.png)}</style>\n"
        "<style>body{background:url(https:/\\cdn.example.com/bg.png)}</style>\n"
        '<img src="https://cdn.example.com/x.png">\n'
        "<img src='//cdn.example.com/x.png'>\n"
        '<iframe src="https://cdn.example.com/frame.html"></iframe>\n'
        "<iframe src='//cdn.example.com/frame.html'></iframe>\n"
        '<a href="/local" ping="https://cdn.example.com/beacon">x</a>\n'
        "<script>import('https://cdn.example.com/m.js');</script>\n"
        "<script>import ( 'https://cdn.example.com/m.js' );</script>\n"
        "<script>importScripts('https://cdn.example.com/w.js');</script>"
    ).splitlines()
    _rejects(mod.CspViolationError, lambda s: audit(_shell(s)), bad_ext)


def test_build_rejects_script_body_breakout() -> None:
    hostile_bodies = (
        "function stepPlayback(i){}</script><script>alert(1)</script>",
        "function stepPlayback(i){ return '<!--'; }",
        "function stepPlayback(i){}<!--<script>alert(1)</script>-->",
        "function stepPlayback(i){ return '</ScRiPt>'; }",
    )
    _rejects(
        mod.XssPayloadError,
        lambda js: mod.build_offline_shell_html("Trial", {"f": 0.0}, js),
        hostile_bodies,
    )


def test_measure_does_not_gc_mask_cyclic_per_frame_allocations() -> None:
    def cyclic_leak(_i: int) -> None:
        a: list[object] = []
        b: list[object] = [a]
        a.append(b)

    with pytest.raises(mod.PlaybackAllocationError):
        mod.measure_playback_allocations(cyclic_leak, frames=20, warmup=0)


def test_audit_rejects_chromium_csp_placement_and_duplicate_attr_bypasses() -> None:
    audit = mod.audit_offline_html_shell
    csp = mod.STRICT_OFFLINE_CSP
    meta_csp = f'<meta http-equiv="Content-Security-Policy" content="{csp}">'
    bypasses = (
        f"<!DOCTYPE html><html><head><noscript>{meta_csp}</noscript></head><body></body></html>",
        f"<!DOCTYPE html><html><head><template>{meta_csp}</template></head><body></body></html>",
        f"<!DOCTYPE html><html><head><svg>{meta_csp}</svg></head><body></body></html>",
        f"<!DOCTYPE html><html><head><div></div>{meta_csp}</head><body></body></html>",
        f"<!DOCTYPE html><html><head>hello{meta_csp}</head><body></body></html>",
        f"<!DOCTYPE html><html><head>&nbsp;{meta_csp}</head><body></body></html>",
        f"<!DOCTYPE html><html><head><title>{meta_csp}</title></head><body></body></html>",
        f"<!DOCTYPE html><html><p>x</p><head>{meta_csp}</head><body></body></html>",
        f'<!DOCTYPE html><html><head><meta http-equiv="x-foo" http-equiv="Content-Security-Policy" content="{csp}"></head><body></body></html>',
        f'<!DOCTYPE html><html><head><meta content="x" http-equiv="Content-Security-Policy" content="{csp}"></head><body></body></html>',
    )
    _rejects(mod.CspViolationError, audit, bypasses)

    valid_with_title = (
        f"<!DOCTYPE html><html>\n<head>\n<title>SwingLab Viewer</title>\n"
        f'<meta charset="utf-8">{meta_csp}</head><body></body></html>'
    )
    assert audit(valid_with_title).csp_verified


def test_audit_rejects_duplicate_attr_refresh_and_script_type_bypasses() -> None:
    audit = mod.audit_offline_html_shell
    dup_refresh = _shell(
        '<meta http-equiv="refresh" http-equiv="x" content="0;url=https://e.example/">'
    )
    with pytest.raises(mod.CspViolationError):
        audit(dup_refresh)

    dup_script_sink = _shell(
        '<script type="text/javascript" type="application/json">'
        'document.body.innerHTML="x"</script>'
    )
    with pytest.raises(mod.XssPayloadError):
        audit(dup_script_sink)

    dup_script_net = _shell(
        '<script type="text/javascript" type="application/json">'
        "fetch('https://evil.example/x')</script>"
    )
    with pytest.raises(mod.CspViolationError):
        audit(dup_script_net)


def test_audit_rejects_head_breakout_and_whitespace_csp_bypasses() -> None:
    audit = mod.audit_offline_html_shell
    csp = mod.STRICT_OFFLINE_CSP
    meta_csp = f'<meta http-equiv="Content-Security-Policy" content="{csp}">'
    bypasses = (
        f"<!DOCTYPE html><html><head></br>{meta_csp}</head><body></body></html>",
        f"<!DOCTYPE html><html><head></body>{meta_csp}</head><body></body></html>",
        f"<!DOCTYPE html><html><head></html>{meta_csp}</head><body></body></html>",
        f"<!DOCTYPE html><html></br><head>{meta_csp}</head><body></body></html>",
        f"<!DOCTYPE html><html><head><title/>{meta_csp}</title></head><body></body></html>",
        f"<!DOCTYPE html><html><head><![CDATA[><script>fetch('https://evil.example/x.png')</script>]]>{meta_csp}</head><body></body></html>",
        f"<!DOCTYPE html><html><head><!--><script>fetch('https://evil.example/x.png')</script><!-- -->{meta_csp}</head><body></body></html>",
        f'<!DOCTYPE html><html><head><meta http-equiv=" Content-Security-Policy" content="{csp}"></head><body></body></html>',
        f'<!DOCTYPE html><html><head><meta http-equiv="&nbsp;Content-Security-Policy" content="{csp}"></head><body></body></html>',
        f'<!DOCTYPE html><html><head><meta http-equiv\u00a0="Content-Security-Policy" content="{csp}"></head><body></body></html>',
        f'<!DOCTYPE html><html><head><meta http-equiv="Content-Security-Policy" content="{csp.replace(" ", "&nbsp;")}"></head><body></body></html>',
        f'<!DOCTYPE html><html><head><meta http-equiv="Content-Security-Policy" content="{csp.replace(" ", chr(0x00A0))}"></head><body></body></html>',
        f'<!DOCTYPE html><html><head><meta http-equiv="Content-Security-Policy" content="{csp.replace(" ", chr(0x000B))}"></head><body></body></html>',
    )
    _rejects(mod.CspViolationError, audit, bypasses)


def test_audit_rejects_parser_differential_refresh_and_script_bypasses() -> None:
    audit = mod.audit_offline_html_shell
    refresh = '<meta http-equiv="refresh" content="0;url=https://evil.example/">'
    csp_bypasses = (
        f"<noscript><!--</noscript>{refresh}--></noscript>",
        f"<svg><title>{refresh}</title></svg>",
        f"<![CDATA[>{refresh}]]>",
        '<script/>document.body.innerHTML="x"</script>',
        "<style/>body{background:url(https://evil.example/x.png)}</style>",
        '<svg><style><script>document.body.innerHTML="x"</script></style></svg>',
        "<math><mtext>x</mtext></math>",
        "<xmp><script>document.body.innerHTML='x'</script></xmp>",
        "<noembed>x</noembed>",
        "<noframes>x</noframes>",
        "<plaintext>x",
        "<?xml version='1.0'?>",
        "<!-- comment -->",
    )
    _rejects(mod.CspViolationError, lambda body: audit(_shell(body)), csp_bypasses)

    script_comment_escape = _shell(
        '<script>/*<!--<script></script>*/document.body.innerHTML="x"//--></script>'
    )
    with pytest.raises(mod.XssPayloadError):
        audit(script_comment_escape)


def test_audit_rejects_textarea_parser_differential_bypasses() -> None:
    audit = mod.audit_offline_html_shell
    bypasses = (
        "<textarea/><p title='</textarea>"
        '<meta http-equiv="refresh" content="0;url=https://evil.example/nav">\'>'
        "</p>",
        "<textarea/><script type=application/json></textarea>"
        '<script>document.body.innerHTML="x"</script>',
        "<textarea/><p title='</textarea>"
        '<script>document.body.innerHTML="x"</script>\'></p>',
        "<textarea>plain</textarea>",
    )
    _rejects(mod.CspViolationError, lambda body: audit(_shell(body)), bypasses)
