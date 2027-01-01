"""Read the WP4a showcase package as an offline shaft section for a template.

No simulation, rendering or directory discovery. The caller supplies a trusted
package digest and the canonical shaft preset ID. Each URL is relative to the
package root, where the host should place the completed report.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
from html import escape
import io
import json
from pathlib import Path
import re
from typing import Any, Literal, NoReturn
import unicodedata
from urllib.parse import quote

_RUNS = ("L", "A", "R", "S", "rigid_twin")
_TENTH = "10_ZTCF_ZVCF_Hand_Forces"
_MAX_MANIFEST = 8 * 1024 * 1024
_MAX_TABLE = 2 * 1024 * 1024
_SHA = re.compile("[0-9a-f]{64}")
_IMAGES = {".png", ".jpg", ".jpeg", ".webp"}
_CLIPS = {".mp4", ".webm"}
Kind = Literal["plot", "table", "still", "clip"]
# The longer clip names take precedence over the stills' camera prefixes.
_ROLES: dict[str, tuple[Kind, set[str]]] = {
    "FO_clip": ("clip", _CLIPS),
    "DTL_clip": ("clip", _CLIPS),
    "FO": ("still", _IMAGES),
    "DTL": ("still", _IMAGES),
    "plot": ("plot", _IMAGES),
    "table": ("table", {".csv"}),
}


class ShaftReportAdapterError(ValueError):
    """An untrusted, incomplete or internally inconsistent package."""


@dataclass(frozen=True, slots=True)
class ShaftReportAsset:
    run_id: str
    view: str
    rel_path: str
    sha256: str
    byte_size: int
    kind: Kind


@dataclass(frozen=True, slots=True)
class ShaftReportSection:
    manifest_sha256: str
    preset_id: str
    commit_sha: str
    assets: tuple[ShaftReportAsset, ...]
    html_fragment: str


def _require(ok: object, message: str) -> None:
    if not ok:
        raise ShaftReportAdapterError(message)


def _text(value: Any) -> str:
    if not isinstance(value, str) or not value.strip() or not value.isprintable():
        raise ShaftReportAdapterError("Expected a printable package identifier")
    return value


def _names(values: Any) -> set[str]:
    _require(isinstance(values, list), "Expected a list of IDs")
    ids = {_text(v) for v in values}
    _require(len(ids) == len(values), "Repeated package ID")
    return ids


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    _require(len(result) == len(pairs), "Duplicate JSON field")
    return result


def _nonfinite(_: str) -> NoReturn:
    raise ShaftReportAdapterError("Non-finite manifest value")


def _inside(root: Path, path: Path) -> Path:
    _require(
        path.is_relative_to(root)
        and path.resolve() == path
        and path.is_file()
        and not path.is_symlink(),
        "Missing or redirected package file",
    )
    return path


def _read(path: Path, limit: int) -> bytes:
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    _require(0 < len(data) <= limit, "Empty or oversized input")
    return data


def _load(path: Path, pin: str, selected: str) -> dict[str, Any]:
    _require(_SHA.fullmatch(_text(pin)), "Expected a trusted package SHA-256")
    body = json.loads(
        _read(path, _MAX_MANIFEST).decode("utf-8"),
        object_pairs_hook=_object,
        parse_constant=_nonfinite,
    )
    _require(isinstance(body, dict), "Expected a package object")
    _require(body.pop("manifest_sha256", None) == pin, "Unexpected manifest SHA-256")
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
    _require(hashlib.sha256(canonical.encode()).hexdigest() == pin, "Manifest changed")
    stack = [(body, 0)]
    while stack:
        node, depth = stack.pop()
        if isinstance(node, (dict, list)):
            _require(depth <= 16, "Manifest too deeply nested")
            children = node.values() if isinstance(node, dict) else node
            stack.extend((child, depth + 1) for child in children)
    _require(
        body.get("schema_version") == "1.0"
        and re.fullmatch("[0-9a-f]{40}", _text(body["commit_sha"]))
        and isinstance(body["assets"], list),
        "Invalid WP4a manifest",
    )
    ids = _names(body["preset_ids"])
    extra = _names(body.get("comparison_ids", []))
    base = ids - extra - {_TENTH}
    _require(
        extra <= ids and _TENTH not in extra and len(base) == 9 and selected in base,
        "Expected a canonical shaft preset among the nine base presets",
    )
    return body


def _kind(view: str, suffix: str) -> tuple[Kind, str]:
    """WP4a uses view names rather than a separate media-type field."""
    for role, (kind, extensions) in _ROLES.items():
        if view == role or view.startswith(role + "_"):
            _require(suffix in extensions, "File type does not match shaft view")
            return kind, role
    raise ShaftReportAdapterError("Unsupported shaft view")


def _table(data: bytes, url: str, title: str) -> str:
    source = io.StringIO(data.decode("utf-8-sig"), newline="")
    reader = csv.reader(source, strict=True)
    headers = next(reader, [])
    names = {h.strip().casefold() for h in headers}
    _require(
        headers and "" not in names and len(names) == len(headers), "Invalid CSV header"
    )
    head = "".join(f'<th scope="col">{escape(h)}</th>' for h in headers)
    rows = []
    for values in reader:
        _require(len(values) == len(headers), "Inconsistent CSV row")
        rows.append("<tr>" + "".join(f"<td>{escape(v)}</td>" for v in values) + "</tr>")
    _require(rows and "\x00" not in source.getvalue(), "Empty or invalid CSV table")
    return (
        f'<table><caption><a href="{url}">{title}</a></caption>'
        f"<thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>"
    )


def _html(asset: ShaftReportAsset, content: bytes) -> str:
    url = quote(asset.rel_path, safe="/")
    title = escape(f"{asset.run_id} · {asset.view.replace('_', ' ')}")
    if asset.kind == "table":
        element = _table(content, url, title)
    elif asset.kind == "clip":
        element = (
            f'<video controls preload="none" src="{url}" aria-label="{title}"></video>'
        )
    else:
        element = f'<img src="{url}" alt="{title}">'
    return (
        f'<figure data-kind="{asset.kind}" data-run-id="{escape(asset.run_id)}" '
        f'data-sha256="{asset.sha256}">{element}<figcaption>{title}</figcaption></figure>'
    )


def _verify_file(path: Path, size: int, digest: str, *, table: bool) -> bytes:
    _require(
        type(size) is int
        and size > 0
        and path.stat().st_size == size
        and _SHA.fullmatch(_text(digest)),
        "Invalid asset length or digest",
    )
    data = b""
    if table:
        data = _read(path, _MAX_TABLE)
        actual = hashlib.sha256(data)
    else:
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256")
    _require(actual.hexdigest() == digest, "Package asset changed")
    return data


def _section(
    root: Path, manifest: Path, body: dict[str, Any], pin: str, selected: str
) -> ShaftReportSection:
    assets = []
    fragments = []
    seen_paths: set[str] = set()
    keys: set[tuple[str, str, str]] = set()
    covered = {run: set[str]() for run in _RUNS}
    for row in body["assets"]:
        _require(
            isinstance(row, dict)
            and set(row)
            == {"preset_id", "run_id", "view", "rel_path", "sha256", "byte_size"},
            "Invalid asset record",
        )
        preset, run, view, rel = (
            _text(row[k]) for k in ("preset_id", "run_id", "view", "rel_path")
        )
        key = preset, run, view
        name = unicodedata.normalize("NFC", rel).casefold()
        _require(
            key not in keys
            and name not in seen_paths
            and "\\" not in rel
            and ":" not in rel
            and all(
                s not in {"", ".", ".."} and not s.endswith((" ", "."))
                for s in rel.split("/")
            ),
            "Ambiguous or invalid package asset",
        )
        keys.add(key)
        seen_paths.add(name)
        path = _inside(root, root / rel)
        _require(path != manifest, "Manifest cannot be an asset")
        size, digest = row["byte_size"], row["sha256"]
        data = _verify_file(
            path,
            size,
            digest,
            table=preset == selected and path.suffix.lower() == ".csv",
        )
        if preset == selected:
            _require(run in covered, "Unknown shaft run")
            kind, role = _kind(view, path.suffix.lower())
            covered[run].add(role)
            asset = ShaftReportAsset(run, view, rel, digest, size, kind)
            assets.append(asset)
            fragments.append(_html(asset, data))

    _require(
        {p for p, _, _ in keys} == set(body["preset_ids"]), "Preset coverage mismatch"
    )
    _require(
        all(roles == _ROLES.keys() for roles in covered.values()),
        "Incomplete shaft views",
    )
    html = (
        f'<section data-manifest-sha256="{pin}" data-preset-id="{escape(selected)}">'
        f"<h2>Shaft Deflection</h2>{''.join(fragments)}</section>"
    )
    return ShaftReportSection(pin, selected, body["commit_sha"], tuple(assets), html)


def load_shaft_report_section(
    manifest_path: Path,
    package_root: Path,
    *,
    expected_manifest_sha256: str,
    preset_id: str,
) -> ShaftReportSection:
    """Verify every package byte before returning one embeddable shaft section.

    Select one base preset by its trusted ID. Each of L, A, R, S and rigid_twin
    must have a plot, table, FO/DTL stills and both clips. Underscore suffixes
    may distinguish additional views such as FO_peak_load and plot_curvature.
    """
    try:
        _require(
            isinstance(package_root, Path) and isinstance(manifest_path, Path),
            "Expected package paths",
        )
        root = package_root.resolve(strict=True)
        manifest = _inside(root, manifest_path.absolute())
        body = _load(manifest, expected_manifest_sha256, _text(preset_id))
        return _section(root, manifest, body, expected_manifest_sha256, preset_id)
    except ShaftReportAdapterError:
        raise
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, csv.Error) as exc:
        raise ShaftReportAdapterError("Malformed showcase package") from exc
