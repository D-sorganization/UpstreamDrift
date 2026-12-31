"""Resumable showcase jobs. Only run trusted local adapter configurations."""

from __future__ import annotations

from collections.abc import Mapping
import errno
from html import escape
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import Any

from .catalog import CATALOG_PATH
from .runner import content_hash

Row = dict[str, Any]
ADAPTER_TIMEOUT = 3600
STAGES = ("ingest", "fit", "gates", "dynamics", "checks")
VERDICT_STAGES = ("gates", "checks")
WIDTH = {"axis_direction": 3, "axis_point_m": 3, "cop_xy_m": 2, "com_xy_m": 2}
KINEMATIC = {
    "sway",
    "x-factor",
    "closure-rate",
    "screw-axes",
    "instantaneous-centre",
    "tour-average",
}


def _save(path: Path, data: Row) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temporary.replace(path)


def _valid(root: Path, row: Row) -> bool:
    files = row.get("hashes", {})
    return bool(files) and all(
        (root / name).is_file() and content_hash(root / name) == digest
        for name, digest in files.items()
    )


def _module_file(options: list[str], module: str) -> Path:
    """Resolve a module or package under the adapter's interpreter options."""
    if not module:
        raise ValueError("missing adapter module name")
    probe = (
        "import importlib.util as u, sys; name = sys.argv[1]; "
        "spec = u.find_spec(name); "
        "print(u.find_spec(name + '.__main__').origin "
        "if spec.submodule_search_locations is not None else spec.origin)"
    )
    try:
        result = subprocess.run(
            [sys.executable, *options, "-c", probe, module],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
    except subprocess.SubprocessError as exc:
        raise ValueError(f"cannot resolve adapter module {module}") from exc
    return Path(result.stdout.strip())


def _program_file(command: list[str]) -> Path | None:
    """Find Python's entry point. Inline code is covered by the job hash."""
    options: list[str] = []
    args = iter(command)
    for arg in args:
        if arg == "--":
            arg = next(args, "")
            break
        if not arg.startswith("-") or arg == "-":
            break
        # The first value-taking short option consumes the rest of its bundle
        # or the next argument. In particular, -X and -W values can contain m.
        flag = None if arg.startswith("--") else re.search("[cmWX]", arg)
        if flag and flag[0] == "c":
            return None
        if flag and flag[0] == "m":
            if flag.start() > 1:
                options.append(arg[: flag.start()])
            return _module_file(options, arg[flag.end() :] or next(args, ""))
        options.append(arg)
        if arg == "--check-hash-based-pycs" or (flag and flag.end() == len(arg)):
            options.append(next(args, ""))
    else:
        raise ValueError("missing adapter program")
    path = Path(arg)
    if path.is_dir():
        path /= "__main__.py"
    if not arg or arg == "-" or not path.is_file():
        raise ValueError(f"cannot resolve adapter program {arg!r}")
    return path


def _adapter_hashes(config: Mapping[str, list[str]]) -> dict[str, str]:
    """Hash file arguments and Python entry points for every stage."""
    files: set[Path] = set()
    for command in config.values():
        for arg in command:
            path = Path(arg)
            try:
                if path.is_file():
                    files.add(path)
            except OSError as exc:
                if exc.errno != errno.ENAMETOOLONG:  # Long inline -c programs
                    raise
        if program := _program_file(command):
            files.add(program)
    return {str(path): content_hash(path) for path in files}


def _stage(name: str, command: list[str], source: Path, target: Path) -> Row:
    gate = name in VERDICT_STAGES
    target.unlink(missing_ok=True)
    args = [*command, str(source)]
    if not gate:
        args.append(str(target))
    with TemporaryDirectory() as cache, target.with_suffix(".log").open("wb") as log:
        # Even -B reads stale bytecode after an equal-size, same-timestamp edit.
        result = subprocess.run(
            [sys.executable, "-X", f"pycache_prefix={cache}", *args],
            stdout=subprocess.PIPE if gate else log,
            stderr=log,
            check=True,
            timeout=ADAPTER_TIMEOUT,
        )
    if gate:
        evidence = json.loads(result.stdout)
        if not isinstance(evidence, dict):
            raise ValueError("expected a JSON verdict")
        _save(target, evidence)
        for key in ("verdict",) if name == "gates" else ("inertia", "force_balance"):
            if evidence.get(key) != "pass":
                raise ValueError(f"{key}: {evidence.get(key, 'missing')}")
    if not target.is_file() or not target.stat().st_size:
        raise ValueError(f"missing or empty {target.name}")
    return {"status": "ok", "hashes": {target.name: content_hash(target)}}


def _resume_stage(
    name: str, command: list[str], source: Path, target: Path, old: Row, reuse: bool
) -> tuple[Row, bool]:
    """Only reuse downstream artifacts when the entire evidence chain matches."""
    reuse = reuse and old.get("status") == "ok" and _valid(target.parent, old)
    if reuse and name not in VERDICT_STAGES:
        return old, True
    current = _stage(name, command, source, target)
    return current, reuse and current["hashes"] == old["hashes"]


def _panels(slug: str, spec: Row, source: Path) -> tuple:
    import numpy as np

    from scripts.kinetics_showcase.inputs import load_arrays
    from scripts.kinetics_showcase.videos import VIDEOS, Panel

    if slug in VIDEOS:
        video = VIDEOS[slug]
        data = load_arrays(source, video.fields)
        for check in video.checks(data):
            if not check.passes:
                raise ValueError(check.describe())
        return video.title, data["t"], video.panels(data)
    t = load_arrays(source, ["t"])["t"]
    panels = []
    with np.load(source, allow_pickle=False) as arrays:
        for label, fields in spec.items():
            series = {}
            for field in fields:
                if field not in arrays:
                    raise ValueError(f"missing {field}")
                a = arrays[field]
                if (
                    a.ndim not in (1, 2)
                    or len(a) != len(t)
                    or (field in WIDTH and a.shape != (len(t), WIDTH[field]))
                    or not a.size
                    or a.dtype.kind not in "fiu"
                    or not np.isfinite(a).all()
                ):
                    raise ValueError(f"invalid {field}")
                for i, values in enumerate(a.reshape(len(t), -1).T):
                    series[f"{field} [{i}]"] = values
            panels.append(Panel(label, "", series))
    return slug.replace("-", " ").title(), t, panels


def _draw(root: Path, slug: str, spec: Row, source: Path, cached: Row) -> Row:
    """Validate current inputs and closure limits even for intact media."""
    try:
        title, t, panels = _panels(slug, spec, source)
    except ValueError as exc:
        return {"status": "unavailable", "reason": str(exc)}
    if cached.get("status") == "rendered" and _valid(root, cached):
        return cached

    from PIL import Image

    from scripts.kinetics_showcase.render import frames, render

    chart, movie = root / f"{slug}.png", root / f"{slug}.mp4"
    Image.fromarray(next(frames(title, t, panels, t[-1:]))).save(chart)
    movie.unlink(missing_ok=True)
    if not render(title, t, panels, movie, 1.0) or not movie.stat().st_size:
        raise ValueError("no frames written")
    return {
        "status": "rendered",
        "chart": chart.name,
        "video": movie.name,
        "hashes": {p.name: content_hash(p) for p in (chart, movie)},
    }


def _report(root: Path, items: Row) -> Row:
    report = root / "report.html"
    lines = [
        '<!doctype html><meta charset="utf-8"><title>Swing Report</title>',
        "<h1>Swing Report</h1><p>Model estimates. Ground forces are not validation.</p>",
    ]
    for slug, row in items.items():
        lines.append(f"<h2>{escape(slug.replace('-', ' ').title())}</h2>")
        if row["status"] == "rendered":
            lines.append(
                f'<a href="{slug}.mp4"><img width="640" alt="Play Video" src="{slug}.png"></a>'
            )
        else:
            lines.append(escape(row["status"] + ": " + row["reason"]))
    report.write_text("\n".join(lines), encoding="utf-8")
    return {"status": "ok", "hashes": {report.name: content_hash(report)}}


def _load_commands(job: Path) -> dict[str, list[str]]:
    """Read and validate the Python arguments for every capture stage."""
    config = json.loads(job.read_text(encoding="utf-8"))
    if (
        not isinstance(config, dict)
        or set(config) != set(STAGES)
        or any(
            not isinstance(cmd, list)
            or not cmd
            or not all(isinstance(x, str) for x in cmd)
            for cmd in config.values()
        )
    ):
        raise ValueError(f"expected Python argument lists for {STAGES}")
    return config


def run_capture(
    capture: Path, job: Path, root: Path, catalog: Mapping[str, Any], include: list[str]
) -> int:
    """Run a capture package. Return nonzero on any incomplete selection."""
    config = _load_commands(job)
    if unknown := set(include).difference(catalog):
        raise ValueError(f"unknown showcase items: {sorted(unknown)}")
    identity = {
        "input": content_hash(capture),
        "settings": content_hash(job),
        "catalog": content_hash(CATALOG_PATH),
        "scripts": _adapter_hashes(config),
    }
    if root.resolve() in (capture.resolve().parent, job.resolve().parent):
        raise ValueError("inputs must be outside the output folder")
    root.mkdir(parents=True, exist_ok=True)
    path = root / "manifest.json"
    prior = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if any(root.iterdir()) and "capture_job" not in prior:
        raise ValueError("use a dedicated capture output folder")
    reuse = prior.get("capture_job") == identity
    steps: Row = {}
    items: Row = {}
    state = {"capture_job": identity, "steps": steps, "items": items}
    _save(path, state)
    (root / "report.html").unlink(missing_ok=True)
    source = capture.resolve()
    fit_reuse = False
    reason = ""
    for name in STAGES:
        target = root / (name + (".json" if name in VERDICT_STAGES else ".npz"))
        old = prior.get("steps", {}).get(name, {})
        if reason:
            steps[name] = {"status": "unavailable", "reason": reason}
            continue
        try:
            steps[name], reuse = _resume_stage(
                name, config[name], source, target, old, reuse
            )
            if target.suffix == ".npz":
                source = target.resolve()
            if name == "gates":
                fit_reuse = reuse
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            detail = (
                f"exit {exc.returncode}, see {name}.log"
                if isinstance(exc, subprocess.CalledProcessError)
                else str(exc)
            )
            reason = f"{name}: {detail}"
            steps[name] = {"status": "failed", "reason": reason}
        _save(path, state)

    for slug in dict.fromkeys(include or catalog):
        old = prior.get("items", {}).get(slug, {})
        kinetic = slug not in KINEMATIC
        if reason and (kinetic or steps["gates"]["status"] != "ok"):
            items[slug] = {"status": "unavailable", "reason": reason}
        else:
            can_reuse = reuse if kinetic else fit_reuse
            try:
                items[slug] = _draw(
                    root,
                    slug,
                    catalog[slug],
                    source if kinetic else root / "fit.npz",
                    old if can_reuse else {},
                )
            except (
                ImportError,
                OSError,
                RuntimeError,
                ValueError,
                subprocess.SubprocessError,
            ) as exc:
                items[slug] = {
                    "status": "failed",
                    "reason": f"{type(exc).__name__}: {exc}",
                }
        _save(path, state)
    try:
        steps["report"] = _report(root, items)
    except OSError as exc:
        reason = str(exc)
        steps["report"] = {"status": "failed", "reason": reason}
    _save(path, state)
    return int(
        bool(reason) or any(row["status"] != "rendered" for row in items.values())
    )
