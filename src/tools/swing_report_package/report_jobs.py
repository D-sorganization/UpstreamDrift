"""Chart set and summary jobs for the swing report package (#15724).

These two catalog kinds call the existing swing report. The caller passes a
report already built from a results document (capture plus engine results).
A chart is written only when that report has a renderable plot. One engine
has no cross-engine spread, so its chart stays unavailable and is never
marked done. The summary is the report's own markdown either way.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from src.shared.python.reporting.swing_report.contract import SwingReport
from src.shared.python.reporting.swing_report.plot_render import plot_path, values_plots
from src.shared.python.reporting.swing_report.summary_md import render_summary
from src.shared.python.video_timing.frame_schedule import speed_suffix
from src.tools.swing_report_package.catalog import Job

__all__ = [
    "REPORT_KINDS",
    "chart_unavailable_reason",
    "output_names",
    "report_preflight",
    "write_report_job",
]

REPORT_KINDS = ("chart_set", "summary")


def chart_unavailable_reason(report: SwingReport) -> str:
    """Why ``report`` has no chart to write.

    Postcondition: the text names the report's own note when it has one.
    """
    notes = next((section.notes for section in report.sections if section.notes), None)
    detail = notes or "fewer than two comparable engines"
    return f"no renderable chart ({detail})"


def output_names(job: Job, _swing: str, report: SwingReport | None) -> list[str]:
    """Relative output paths of report ``job``.

    Raises:
        ValueError: ``job`` is not a chart set or a summary. ``_swing`` is
            accepted so callers share one signature with video outputs; the
            report files are not named after the swing.
    """
    if job.kind not in REPORT_KINDS:
        raise ValueError(f"{job.key} is a {job.kind}, not a report job")
    folder = Path(job.item) / f"{job.view}{speed_suffix(job.speed)}"
    if job.kind == "summary":
        return [str(folder / "summary.md")]
    if report is None:
        return []
    return [str(folder / plot_path(plot)) for plot in values_plots(report)]


def report_preflight(jobs: Sequence[Job], report: SwingReport | None) -> dict[str, str]:
    """Jobs that cannot run, by key, with why.

    Without ``report``, chart and summary jobs stay unavailable. With a
    report, a chart that has no renderable plot is unavailable and a summary
    still runs. Video refusals are kept.

    Postcondition: no chart key is absent from the result when ``report``
    has no renderable plot.
    """
    from src.tools.swing_report_package.runner import unavailable_jobs

    reasons = dict(unavailable_jobs(jobs))
    if report is None:
        return reasons
    kinds = {job.key: job.kind for job in jobs}
    kept = {
        key: why for key, why in reasons.items() if kinds.get(key) not in REPORT_KINDS
    }
    if not values_plots(report):
        why = chart_unavailable_reason(report)
        for job in jobs:
            if job.kind == "chart_set":
                kept[job.key] = why
    return kept


def write_report_job(
    job: Job, root: Path, swing: str, report: SwingReport
) -> list[Path] | None:
    """Write ``job`` under ``root``. ``None`` when a chart has no plot.

    Preconditions: ``job`` is a chart set or a summary, and ``report`` is a
    built swing report. Postcondition: every returned path exists and matches
    :func:`output_names`.

    Raises:
        ValueError: ``job`` is not a report job.
    """
    if job.kind == "chart_set" and not values_plots(report):
        return None
    from src.shared.python.reporting.swing_report.plot_render import render_plot_png

    names = output_names(job, swing, report)
    paths = [root / name for name in names]
    if job.kind == "summary":
        paths[0].parent.mkdir(parents=True, exist_ok=True)
        paths[0].write_text(render_summary(report), encoding="utf-8")
        return paths
    quantities = {item.quantity_id: item for item in report.quantities}
    for plot, path in zip(values_plots(report), paths, strict=True):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(render_plot_png(plot, quantities[plot.quantity_id]))
    return paths
