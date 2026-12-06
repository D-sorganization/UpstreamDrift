"""Swing report package executor (#15724, SRP-5).

Runs a planned package (:func:`~.catalog.plan_package`): each video job is
one ``native_viewer_export`` subprocess with its own temporary folder (wiped
after the run) and a free-disk check first; then the grids and phase sheets
are composed from those clips. Chart and summary jobs run only when the
caller passes a built swing report; otherwise they stay unavailable.
``manifest.json`` records every job, its settings, its inputs hash, its
status and its outputs. A rerun skips a
finished output only when its recorded settings and inputs hash still match,
so a long package resumes after a failure and re-renders when anything it was
made from changed. Before any render, every video's options are parsed by the
exporter's own command line: a job it rejects (an option it does not support
yet) is ``unavailable`` and its composites are ``blocked``. Settings live in
``runner_settings.json``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
import contextlib
from dataclasses import dataclass, field, replace
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any

from src.shared.python.video_timing.frame_schedule import speed_suffix
from src.tools.native_viewer_export.frame_times import frame_times_path
from src.tools.swing_report_package.catalog import COMPOSITE_KINDS, Job

__all__ = [
    "RUNNER_SETTINGS_PATH",
    "content_hash",
    "DiskSpaceError",
    "exporter_command",
    "job_dir",
    "load_runner_settings",
    "PackageSources",
    "plan_manifest",
    "planned_outputs",
    "run_package",
    "RenderError",
    "stamp_inputs",
    "subprocess_render",
    "unavailable_jobs",
]

RUNNER_SETTINGS_PATH = Path(__file__).with_name("runner_settings.json")
MANIFEST = "manifest.json"
_HEADLESS_ENV = {
    "MUJOCO_GL": "egl",
    "QT_QPA_PLATFORM": "offscreen",
    "MPLBACKEND": "Agg",
}
Render = Callable[[Job, Path, Path], None]
Preflight = Callable[[Sequence[Job]], Mapping[str, str]]


@dataclass(frozen=True)
class PackageSources:
    """Qualifiers for one package run.

    ``preflight`` names the videos that cannot run (default
    :func:`unavailable_jobs`). ``report`` is the built swing report for
    chart and summary jobs. They share one argument so :func:`run_package`
    stays within the parameter budget.
    """

    preflight: Preflight | None = None
    report: Any = None


class DiskSpaceError(RuntimeError):
    """Too little free disk to start a render."""


class RenderError(subprocess.SubprocessError):
    """The exporter stopped; the message carries its exit status and the
    error lines it wrote (the full stderr is in the job's render log)."""


def load_runner_settings(path: Path | None = None) -> dict[str, Any]:
    """The runner settings; ``ValueError`` when a required key is missing."""
    doc = json.loads((path or RUNNER_SETTINGS_PATH).read_text(encoding="utf-8"))
    missing = [
        k
        for k in (
            "exporter_module",
            "min_free_gb",
            "render_timeout_s",
            "render_log",
            "error_tail_lines",
        )
        if k not in doc
    ]
    if missing:
        raise ValueError(f"runner settings miss {missing}")
    return dict(doc)


def job_dir(root: Path, job: Job) -> Path:
    """Folder of a job's outputs (a video job: the exporter's ``--out``)."""
    if job.kind == "video":
        return root / job.item / job.view
    return root / job.item / f"{job.view}{speed_suffix(job.speed)}"


def content_hash(path: Path) -> str:
    """``sha256:<hex>`` of a file's bytes, streamed (bundles are GB-sized).

    Raises:
        OSError: the file cannot be read.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return f"sha256:{digest.hexdigest()}"


def stamp_inputs(
    jobs: Iterable[Job], bundle: Path, results: Path | None = None
) -> list[Job]:
    """``jobs`` with each video's bundle, and report jobs' results file.

    ``results`` is the swing-report results document. Report jobs keep empty
    inputs when it is omitted, so a run without one cannot claim a hash.
    """
    stamped: list[Job] = []
    for job in jobs:
        if job.kind == "video":
            stamped.append(replace(job, inputs=(bundle,)))
        elif results is not None and job.kind in ("chart_set", "summary"):
            stamped.append(replace(job, inputs=(results,)))
        else:
            stamped.append(job)
    return stamped


def planned_outputs(job: Job, swing: str, *, report: Any = None) -> list[str]:
    """Where ``job``'s files land under the package root, as run names them.

    The one naming source for the dry-run plan (:func:`plan_manifest`), the
    video clip path and the composite outputs. A phase sheet also gains one
    still per case and phase when it runs; its primary file is listed here.
    Chart names need ``report``; without it a chart lists nothing.
    """
    if job.kind in ("chart_set", "summary"):
        from src.tools.swing_report_package.report_jobs import output_names

        return output_names(job, swing, report)
    if job.kind == "video":
        engine = str(job.args.get("engines", "mujoco"))
        name = f"{swing}_{engine}_{job.view}{speed_suffix(job.speed)}.mp4"
        return [str(Path(job.item) / job.view / name)]
    if job.kind in COMPOSITE_KINDS:
        sub = f"{job.view}{speed_suffix(job.speed)}"
        ext = "mp4" if job.kind == "grid" else "png"
        return [str(Path(job.item) / sub / f"{job.item}.{ext}")]
    return []


def _clip(root: Path, job: Job, swing: str) -> Path:
    return root / planned_outputs(job, swing)[0]


def exporter_command(
    job: Job,
    bundle: Path,
    out_dir: Path,
    swing: str,
    club: str,
    *,
    impact_time_s: float | None = None,
    settings: Mapping[str, Any] | None = None,
) -> list[str]:
    """The ``native_viewer_export`` command line of video ``job``.

    Raises:
        ValueError: ``job`` is not a video job.
    """
    if job.kind != "video":
        raise ValueError(f"{job.key} is a {job.kind}, not a video job")
    module = (settings or load_runner_settings())["exporter_module"]
    argv = [sys.executable, "-m", module, "--bundle", str(bundle)]
    argv += ["--out", str(out_dir), "--swing", swing, "--club", club]
    if impact_time_s is not None:
        argv += ["--impact-time", f"{impact_time_s:.6f}"]
    return argv + job.exporter_argv()


def unavailable_jobs(jobs: Sequence[Job]) -> dict[str, str]:
    """Video jobs the exporter's command line rejects, by key, with why.

    Postcondition: every other video job's options parse in the exporter.
    Kinds the runner cannot compose yet (chart sets, summaries) are listed
    unavailable too, so a selection never crashes on them.
    """
    from src.tools.native_viewer_export.cli import build_parser

    parser = build_parser()
    reasons: dict[str, str] = {}
    for job in jobs:
        if job.kind not in ("video", *COMPOSITE_KINDS):
            reasons[job.key] = f"not available yet: no executor for kind {job.kind!r}"
        elif job.kind != "video":
            continue
        else:
            err = io.StringIO()
            argv = ["--bundle", "b", "--out", "o", "--swing", "s", *job.exporter_argv()]
            try:
                with contextlib.redirect_stderr(err):
                    parser.parse_args(argv)
            except SystemExit:
                why = err.getvalue().strip().splitlines()[-1:] or ["rejected"]
                reasons[job.key] = f"not available yet: the exporter says {why[0]}"
    return reasons


def subprocess_render(
    bundle: Path,
    swing: str,
    club: str,
    *,
    impact_time_s: float | None = None,
    settings: Mapping[str, Any] | None = None,
) -> Render:
    """A render that runs the exporter headless with ``TMPDIR`` = the job's
    temporary folder. Raises :class:`RenderError` (the exporter's error lines)
    on failure; its stderr is kept in the job folder's render log."""
    s = settings or load_runner_settings()
    opts: dict[str, Any] = {"impact_time_s": impact_time_s, "settings": s}

    def render(job: Job, clip: Path, tmp_dir: Path) -> None:
        argv = exporter_command(job, bundle, clip.parent, swing, club, **opts)
        env = {**os.environ, **_HEADLESS_ENV, "TMPDIR": str(tmp_dir)}
        log = clip.parent / s["render_log"]
        with log.open("w", encoding="utf-8") as err:
            done = subprocess.run(
                argv, stderr=err, env=env, timeout=s["render_timeout_s"]
            )
        if done.returncode != 0:
            why = _error_lines(log, int(s["error_tail_lines"]))
            raise RenderError(
                f"{job.key}: exporter exit {done.returncode}: {why} (log: {log})"
            )

    return render


def _error_lines(log: Path, tail: int) -> str:
    """The ``error:`` lines of ``log``, else its last ``tail`` lines."""
    lines = [ln.strip() for ln in log.read_text(encoding="utf-8").splitlines()]
    lines = [ln for ln in lines if ln]
    errors = [ln for ln in lines if ln.lower().startswith("error")]
    return " | ".join(errors or lines[-tail:]) or "no stderr"


def _check_disk(root: Path, min_free_gb: float) -> None:
    free_gb = shutil.disk_usage(root).free / 1e9
    if free_gb < min_free_gb:
        raise DiskSpaceError(
            f"{free_gb:.1f} GB free under {root}; a render needs {min_free_gb} GB"
        )


@dataclass
class _Run:
    """State shared by the jobs of one package run."""

    root: Path
    swing: str
    render: Render | None
    phases_of: Callable[[str], Sequence[Any]] | None
    composite: Any
    min_free_gb: float
    manifest: dict[str, Any]
    report: Any = None
    by_key: dict[str, Job] = field(default_factory=dict)
    clips: dict[str, Path] = field(default_factory=dict)
    #: manifest entries of an earlier run into the same folder, by job key
    prev: dict[str, Any] = field(default_factory=dict)
    digests: dict[str, str] = field(default_factory=dict)

    def digest(self, path: Path) -> str:
        """The file's content hash, computed once per run."""
        if str(path) not in self.digests:
            self.digests[str(path)] = content_hash(path)
        return self.digests[str(path)]

    def inputs_hash(self, job: Job) -> str | None:
        """Hash of the files ``job`` is made from: its bundle, or its clips."""
        lines: list[str] = []
        for src in job.inputs:
            if not src.is_file():
                return None
            lines.append(f"{src.name}\t{self.digest(src)}")
        if len(job.inputs) == 1:
            return self.digest(job.inputs[0])
        for key in job.needs:
            clip = self.clips.get(key) or (
                _clip(self.root, self.by_key[key], self.swing)
                if key in self.by_key
                else None
            )
            if clip is None or not clip.is_file():
                return None
            lines.append(f"{clip.name}\t{self.digest(clip)}")
            side = frame_times_path(clip)
            if side.is_file():
                lines.append(f"{side.name}\t{self.digest(side)}")
        if not lines:
            return None
        joined = "\n".join(sorted(lines)).encode("utf-8")
        return f"sha256:{hashlib.sha256(joined).hexdigest()}"

    def unchanged(self, job: Job, recorded: Mapping[str, Any]) -> bool:
        """Whether ``job`` still matches what an earlier run recorded."""
        return recorded.get("settings") == dict(job.args) and recorded.get(
            "inputs_hash"
        ) == self.inputs_hash(job)

    def phases(self) -> list[Any]:
        """Key phases, detected once per run (none without a detector)."""
        from src.tools.swing_report_package.phases import KeyPhase

        if self.phases_of is not None and not self.manifest["phases"]:
            found = self.phases_of(self.swing)
            self.manifest["phases"] = [p.to_dict() for p in found]
        return [KeyPhase(**p) for p in self.manifest["phases"]]

    def case_clips(self, job: Job) -> dict[str, Path]:
        """The clips ``job`` is built from, by their ZTCF/ZVCF case."""
        return {
            str(self.by_key[n].args["force_part"]): self.clips[n] for n in job.needs
        }

    def render_clip(self, job: Job) -> Path:
        """Render the clip of video ``job`` (reusing it is decided upstream)."""
        if self.render is None:
            raise ValueError(f"{job.key}: no renderer")
        clip = _clip(self.root, job, self.swing)
        clip.parent.mkdir(parents=True, exist_ok=True)
        _check_disk(self.root, self.min_free_gb)
        tmp_root = self.root / ".tmp"
        tmp_root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=tmp_root) as tmp:
            self.render(job, clip, Path(tmp))
        if not clip.is_file():
            raise FileNotFoundError(f"{job.key}: the exporter wrote no {clip.name}")
        return clip


def _compose_job(job: Job, run: _Run) -> list[Path]:
    from src.tools.swing_report_package import composite as comp

    cases = run.case_clips(job)
    folder = job_dir(run.root, job)
    folder.mkdir(parents=True, exist_ok=True)
    phases = run.phases()
    out = run.root / planned_outputs(job, run.swing)[0]
    if job.kind == "grid":
        info = (job.title, f"{job.view.replace('_', ' ')}, {job.speed:g}x speed")
        comp.compose_grid_video(
            cases, out, run.composite, info_lines=info, phases=phases
        )
        return [out]
    return [out, *comp.phase_sheet(cases, phases, out, run.composite)]


def _entry(
    job: Job, reason: str | None, swing: str, report: Any = None
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "key": job.key,
        "item": job.item,
        "kind": job.kind,
        "title": job.title,
        "status": "planned" if reason is None else "unavailable",
        "settings": dict(job.args),
        "inputs_hash": None,
        "outputs": planned_outputs(job, swing, report=report) if reason is None else [],
    }
    if reason is not None:
        entry["error"] = reason
    return entry


def _merged(path: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    """``manifest`` plus the jobs of an earlier run into the same folder."""
    if not path.is_file():
        return manifest
    old = json.loads(path.read_text(encoding="utf-8"))
    keys = {j["key"] for j in manifest["jobs"]}
    kept = [j for j in old.get("jobs", ()) if j["key"] not in keys]
    phases = manifest["phases"] or old.get("phases", [])
    return {**manifest, "jobs": [*kept, *manifest["jobs"]], "phases": phases}


def plan_manifest(
    jobs: Sequence[Job],
    *,
    swing: str,
    preflight: Preflight | None = None,
    report: Any = None,
) -> dict[str, Any]:
    """The manifest of ``jobs`` before any render (a dry run); writes nothing.

    Each job is ``planned`` (with its output names as a run will record
    them), or ``unavailable`` with the reason ``preflight`` (default
    :func:`unavailable_jobs`) gives. ``report`` names chart files when a
    chart job is planned.
    """
    reasons = (preflight or unavailable_jobs)(jobs)
    entries = [_entry(j, reasons.get(j.key), swing, report) for j in jobs]
    return {"swing": swing, "jobs": entries, "phases": []}


def _prior_entries(path: Path) -> dict[str, Any]:
    """The earlier run's entries by job key; empty when absent or unreadable."""
    if not path.is_file():
        return {}
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    jobs = doc.get("jobs") if isinstance(doc, Mapping) else None
    return {
        str(j["key"]): j for j in jobs or () if isinstance(j, Mapping) and "key" in j
    }


def run_package(
    jobs: Sequence[Job],
    root: Path,
    *,
    swing: str,
    render: Render | None,
    phases_of: Callable[[str], Sequence[Any]] | None,
    composite: Any = None,
    min_free_gb: float | None = None,
    sources: PackageSources | None = None,
) -> dict[str, Any]:
    """Run ``jobs`` into ``root`` and write ``root/manifest.json``.

    A video the exporter rejects is ``unavailable``; a job whose input did
    not finish is ``blocked``; a failed render is ``failed`` and the rest
    still run (:func:`plan_manifest` is the dry run). Jobs recorded by an
    earlier run into ``root`` (another view, say) stay in the manifest, and
    an output of an earlier run is reused only while its recorded settings
    and inputs hash still match the job's. ``sources`` carries the preflight
    (default :func:`unavailable_jobs`) and the built swing report for chart
    and summary jobs.

    Raises:
        DiskSpaceError: less than ``min_free_gb`` free before a render.
        TypeError: ``sources`` is not a :class:`PackageSources`.
    """
    if sources is not None and not isinstance(sources, PackageSources):
        raise TypeError("sources must be a PackageSources or None")
    chosen = sources or PackageSources()
    manifest = plan_manifest(
        jobs, swing=swing, preflight=chosen.preflight, report=chosen.report
    )
    entries = manifest["jobs"]
    root.mkdir(parents=True, exist_ok=True)
    gb = load_runner_settings()["min_free_gb"] if min_free_gb is None else min_free_gb
    run = _Run(
        root,
        swing,
        render,
        phases_of,
        composite,
        float(gb),
        manifest,
        chosen.report,
    )
    run.by_key = {j.key: j for j in jobs}
    run.prev = _prior_entries(root / MANIFEST)
    try:
        for job, entry in zip(jobs, entries, strict=True):
            if entry["status"] == "planned":
                _run_one(job, entry, run)
    finally:
        shutil.rmtree(root / ".tmp", ignore_errors=True)
        manifest = _merged(root / MANIFEST, manifest)
        (root / MANIFEST).write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


def _resumed(job: Job, entry: dict[str, Any], run: _Run) -> bool:
    """Record ``entry`` as done from an earlier run, if it is still current.

    An output is reused only when its files exist, its recorded settings
    equal the job's and its recorded inputs hash still matches (#15724).
    """
    recorded = run.prev.get(job.key)
    if not isinstance(recorded, Mapping) or recorded.get("status") != "done":
        return False
    outs = [str(o) for o in recorded.get("outputs", ())]
    if not outs or not all((run.root / o).is_file() for o in outs):
        return False
    if job.kind == "video" and not frame_times_path(run.root / outs[0]).is_file():
        return False
    if not run.unchanged(job, recorded):
        return False
    entry.update(status="done", inputs_hash=recorded.get("inputs_hash"), outputs=outs)
    if job.kind == "video":
        run.clips[job.key] = run.root / outs[0]
    return True


def _report_outputs(job: Job, entry: dict[str, Any], run: _Run) -> list[Path] | None:
    """Write a chart or summary. ``None`` means ``entry`` is already final.

    A missing report leaves the job unavailable (the same reason as a run
    that never grew an executor). A chart with no renderable plot is
    unavailable and writes nothing.
    """
    from src.tools.swing_report_package.report_jobs import (
        chart_unavailable_reason,
        write_report_job,
    )

    if run.report is None:
        entry.update(
            status="unavailable",
            error=f"not available yet: no executor for kind {job.kind!r}",
            outputs=[],
        )
        return None
    outs = write_report_job(job, run.root, run.swing, run.report)
    if outs is None:
        entry.update(
            status="unavailable",
            error=chart_unavailable_reason(run.report),
            outputs=[],
        )
        return None
    return outs


def _run_one(job: Job, entry: dict[str, Any], run: _Run) -> None:
    if _resumed(job, entry, run):
        return
    if any(n not in run.clips for n in job.needs):
        entry.update(status="blocked", outputs=[])
        return
    try:
        if job.kind == "video":
            outs = [run.render_clip(job)]
            run.clips[job.key] = outs[0]
        elif job.kind in ("chart_set", "summary"):
            written = _report_outputs(job, entry, run)
            if written is None:
                return
            outs = written
        else:
            outs = _compose_job(job, run)
    except (subprocess.SubprocessError, OSError, ValueError) as exc:
        entry.update(status="failed", error=str(exc), outputs=[])
        return
    entry.update(
        status="done",
        inputs_hash=run.inputs_hash(job),
        outputs=[str(p.relative_to(run.root)) for p in outs],
    )
