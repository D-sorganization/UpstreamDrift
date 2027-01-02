"""Shaft report: one page per sweep row and a table across rows (#15150 C12).

From a sweep result (``flex_sweep.json``), per row (a flex rating at a stiffness
scale): a page of the tip's lead and droop against time up to impact, over the
impact and flight values; plus
``<stem>.json``/``<stem>.md`` tables. Each page states whether the single-mode
bend-rate check (C18) clears the run or flags it, and when flagged notes that
the peak bend includes rotation-driven loading. Matplotlib Agg, no Qt; styling
and wording from ``src/config/shaft_report.json``. Same hand motion for every flex (the golfer
does not adapt). The sweep CLI writes it with ``--report``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
import json
import logging
import math
from pathlib import Path
import re
from typing import Any

from src.shared.python.club_fitting.bend_rate_check import (
    BendRateCheck,
    BendRateSettings,
    check_bend_trace,
    load_bend_rate_settings,
)
from src.shared.python.club_fitting.bend_trace import BendTrace
from src.shared.python.club_fitting.flex_sweep import (
    DISCLOSURES,
    LEAD_IN_ALLOWANCE_MPS,
    ei_disclosure,
)
from src.shared.python.club_fitting.flight_trace import FlightTrace
from src.shared.python.club_fitting.shaft_flex_comparison_gate import (
    verify_ei_provenance,
)
from src.shared.python.club_fitting.grip_motion import _positive
from src.shared.python.club_fitting.shaft_shape import ShaftShape

logger = logging.getLogger(__name__)
SETTINGS_PATH = Path(__file__).resolve().parents[3] / "config" / "shaft_report.json"
_UNSAFE = re.compile(r"[^A-Za-z0-9_.-]")


@dataclass(frozen=True)
class Metric:
    """One table entry: a sweep-row key, its label and a format string."""

    key: str
    label: str
    format: str


@dataclass(frozen=True)
class BendRateText:
    """Wording, colours and figure positions of the bend-rate line (C18).

    ``clear_text``/``flagged_text`` take ``{rate}``, ``{limit}`` (m/s) and
    ``{ratio}``; ``flagged_note`` is added on a flagged run.
    """

    clear_text: str
    flagged_text: str
    flagged_note: str
    missing_text: str
    clear_color: str
    flagged_color: str
    line_xy: tuple[float, float]
    note_xy: tuple[float, float]

    def __post_init__(self) -> None:
        for name in ("clear_text", "flagged_text"):
            try:
                getattr(self, name).format(rate=1.0, limit=1.0, ratio=1.0)
            except (KeyError, IndexError, ValueError) as exc:
                raise ValueError(f"{name} must use only rate, limit, ratio") from exc
        for name in ("line_xy", "note_xy"):
            xy = tuple(getattr(self, name))
            if len(xy) != 2 or not all(0.0 <= v <= 1.0 for v in xy):
                raise ValueError(f"{name} must be two figure fractions in [0, 1]")
            object.__setattr__(self, name, xy)


@dataclass(frozen=True)
class ReportSettings:
    """Validated styling and layout of the shaft report."""

    page_stem: str
    page_size_in: tuple[float, float]
    dpi: int
    font_size: float
    title_font_size: float
    grid_alpha: float
    height_ratios: tuple[float, float]
    lead_color: str
    droop_color: str
    impact_color: str
    line_width: float
    time_scale: float
    time_label: str
    bend_label: str
    missing_text: str
    metrics: tuple[Metric, ...]
    bend_rate: BendRateText

    def __post_init__(self) -> None:
        for name in ("dpi", "font_size", "title_font_size", "line_width",
                     "time_scale", "grid_alpha"):  # fmt: skip
            _positive(name, getattr(self, name))
        for name in ("page_size_in", "height_ratios"):
            if len(getattr(self, name)) != 2:
                raise ValueError(f"{name} must hold two numbers")
            for value in getattr(self, name):
                _positive(name, value)
        if not self.page_stem or _UNSAFE.search(self.page_stem):
            raise ValueError("page_stem must be a non-empty file-safe name")
        if not self.metrics:
            raise ValueError("metrics must list at least one entry")


def load_settings_json(
    path: Path,
    cls: type,
    tuple_keys: tuple[str, ...],
    nested: Mapping[str, type] | None = None,
) -> Any:
    """``cls`` built from the JSON at ``path``: ``_``-keys dropped, ``metrics``
    as :class:`Metric` entries, ``tuple_keys`` as tuples and each ``nested``
    key as an instance of its class.

    Raises:
        ValueError: a missing or unknown key, or a value ``cls`` rejects.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    data = {k: v for k, v in data.items() if not k.startswith("_")}
    schema = {f.name for f in fields(cls)}
    if set(data) != schema:
        diff = sorted(set(data) ^ schema)
        raise ValueError(f"{path.name} keys differ from the schema: {diff}")
    data["metrics"] = tuple(Metric(**m) for m in data["metrics"])
    data |= {k: tuple(data[k]) for k in tuple_keys}
    for key, sub in (nested or {}).items():
        data[key] = sub(**{k: v for k, v in data[key].items() if k[0] != "_"})
    return cls(**data)


def load_report_settings(path: Path | None = None) -> ReportSettings:
    """Settings from ``path`` (default ``src/config/shaft_report.json``)."""
    keys = ("page_size_in", "height_ratios")
    nested = {"bend_rate": BendRateText}
    return load_settings_json(path or SETTINGS_PATH, ReportSettings, keys, nested)


@dataclass(frozen=True)
class SweepResult:
    """Sweep rows (flat records, one per flex), their bend traces, ball
    flights and impact shaft shapes, where the sweep has them."""

    rows: tuple[dict[str, Any], ...]
    traces: dict[str, BendTrace]
    flights: dict[str, FlightTrace] = field(default_factory=dict)
    shapes: dict[str, ShaftShape] = field(default_factory=dict)
    ei_profile_provenance: str = ""
    disclosures: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.rows:
            raise ValueError("the sweep result has no rows")
        if any("flex" not in r for r in self.rows):
            raise ValueError("every sweep row needs a 'flex'")


def load_sweep_result(path: Path) -> SweepResult:
    """Read ``flex_sweep.json``; ``traces``, ``flights``, ``shapes``,
    ``ei_profile_provenance`` and ``disclosures`` (absent from sweeps written
    before #15684's provenance contract) are optional."""
    data = json.loads(path.read_text(encoding="utf-8"))
    provenance = data.get("ei_profile_provenance", "")
    disclosures = data.get("disclosures", {})
    if "ei_profile_provenance" in data:
        verify_ei_provenance(provenance)
    if not isinstance(disclosures, dict):
        raise ValueError("disclosures must be a mapping")
    if "ei_profile_disclosure" in data and (
        not provenance or data["ei_profile_disclosure"] != ei_disclosure(provenance)
    ):
        raise ValueError("EI disclosure contradicts the sweep provenance")
    traces = {k: BendTrace.from_dict(v) for k, v in data.get("traces", {}).items()}
    flights = {k: FlightTrace.from_dict(v) for k, v in data.get("flights", {}).items()}
    shapes = {k: ShaftShape.from_dict(v) for k, v in data.get("shapes", {}).items()}
    return SweepResult(
        tuple(data.get("rows", ())),
        traces,
        flights,
        shapes,
        provenance,
        disclosures,
    )


def row_key(record: Mapping[str, Any]) -> str:
    """Identity of a sweep row in the ``traces``, ``flights`` and ``shapes`` maps.

    A stiffness-scale sweep writes one row per flex-and-scale pair under its
    label (#15684); a sweep written before that axis carries only the rating.
    """
    return str(record.get("label") or record["flex"])


def summary_rows(result: SweepResult, settings: ReportSettings) -> list[dict]:
    """One record per sweep row: its label and every settings metric (``None``
    if the sweep does not provide it)."""
    return metric_rows(result, settings.metrics)


def metric_rows(result: SweepResult, metrics: tuple[Metric, ...]) -> list[dict]:
    """:func:`summary_rows` for any metric list."""
    out = []
    for row in result.rows:
        key = row_key(row)
        trace = result.traces.get(key)
        lead, droop = (None, None) if trace is None else trace.at_impact()
        known = {**row, "lead_at_impact_mm": lead, "droop_at_impact_mm": droop}
        out.append({"flex": key, **{m.key: known.get(m.key) for m in metrics}})
    return out


def bend_rate_checks(
    result: SweepResult, settings: BendRateSettings | None = None
) -> dict[str, BendRateCheck | None]:
    """Single-mode bend-rate check per sweep row; ``None`` where the sweep lacks
    a trace or ``flex_cpm``, or the trace cannot be checked (logged).

    A row run at a non-unity ``stiffness_scale`` bends at the rated frequency
    scaled by ``sqrt(stiffness_scale)`` (every spring scaled, as in
    ``club_shaft_chain.build_shaft_chain``), so the rated ``flex_cpm`` is
    scaled the same way; rows without a scale keep the rated frequency.
    """
    s = settings or load_bend_rate_settings()
    checks: dict[str, BendRateCheck | None] = {}
    for row in result.rows:
        key = row_key(row)
        trace, cpm = result.traces.get(key), row.get("flex_cpm")
        checks[key] = None
        if trace is None or cpm is None:
            continue
        try:
            scale = float(row.get("stiffness_scale", 1.0))
            if not math.isfinite(scale) or scale <= 0.0:
                raise ValueError(
                    f"stiffness_scale must be positive and finite, got {scale!r}"
                )
            checks[key] = check_bend_trace(trace, float(cpm) * math.sqrt(scale), s)
        except (TypeError, ValueError) as exc:
            logger.warning("No bend-rate check for %s: %s", key, exc)
    return checks


def bend_rate_lines(
    check: BendRateCheck | None, text: BendRateText
) -> tuple[list[str], str | None]:
    """Report lines of ``check`` and their colour: the clear or flagged line
    (rate, single-mode limit, ratio), plus the note when flagged."""
    if check is None:
        return [text.missing_text], None
    template = text.flagged_text if check.flagged else text.clear_text
    values = {"rate": check.peak_rate_mps, "limit": check.single_mode_bound_mps,
              "ratio": check.ratio}  # fmt: skip
    lines = [template.format(**values)]
    if check.flagged:
        lines.append(text.flagged_note)
    color = text.flagged_color if check.flagged else text.clear_color
    return lines, color


def _draw_bend_rate(fig: Any, check: BendRateCheck | None, s: ReportSettings) -> None:
    lines, color = bend_rate_lines(check, s.bend_rate)
    positions = (s.bend_rate.line_xy, s.bend_rate.note_xy)
    for xy, line in zip(positions, lines, strict=False):
        fig.text(*xy, line, ha="center", fontsize=s.font_size, color=color, wrap=True)


def metric_text(value: Any, metric: Metric, missing: str) -> str:
    """``value`` in the metric's format, ``missing`` for ``None``."""
    return missing if value is None else metric.format.format(value)


def _plot_trace(ax: Any, trace: BendTrace | None, settings: ReportSettings) -> None:
    s = settings
    if trace is None:
        ax.text(0.5, 0.5, "No bend trace in this sweep", ha="center", va="center")
        return
    t = trace.time_s * s.time_scale
    ax.plot(t, trace.lead_mm, color=s.lead_color, lw=s.line_width, label="Lead")
    ax.plot(t, trace.droop_mm, color=s.droop_color, lw=s.line_width, label="Droop")
    ax.axvline(0.0, color=s.impact_color, ls="--", lw=s.line_width, label="Impact")
    ax.set(xlabel=s.time_label, ylabel=s.bend_label)
    ax.grid(True, alpha=s.grid_alpha)
    ax.legend(loc="best")


def render_page(
    record: dict,
    trace: BendTrace | None,
    settings: ReportSettings,
    check: BendRateCheck | None = None,
):
    """Agg figure for one flex: bend against time over a table of values and
    the bend-rate line (with its note when flagged)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    s = settings
    fig = Figure(figsize=s.page_size_in, dpi=s.dpi)
    FigureCanvasAgg(fig)
    top, bottom = fig.subplots(2, 1, gridspec_kw={"height_ratios": s.height_ratios})
    fig.suptitle(f"{record['flex']} Shaft", fontsize=s.title_font_size)
    _plot_trace(top, trace, s)
    bottom.axis("off")
    cells = [[m.label, metric_text(record.get(m.key), m, s.missing_text)]
             for m in s.metrics]  # fmt: skip
    table = bottom.table(cellText=cells, colLabels=["Quantity", "Value"], loc="center")
    table.set_fontsize(s.font_size)
    for ax in (top, bottom):
        ax.tick_params(labelsize=s.font_size)
    _draw_bend_rate(fig, check, s)
    return fig


def markdown_table(
    records: list[dict], metrics: tuple[Metric, ...], missing: str
) -> str:
    """Markdown table: a flex column then one column per metric."""
    head = ["Flex", *(m.label for m in metrics)]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in records:
        cells = [metric_text(r[m.key], m, missing) for m in metrics]
        lines.append("| " + " | ".join([str(r["flex"]), *cells]) + " |")
    return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class ReportLimits:
    """Short visible caption and complete notes for each detached export."""

    caption: str
    notes: str


def report_limits(result: SweepResult, *, allow_legacy: bool = False) -> ReportLimits:
    """Require the CLI's limits before publication, preserving legacy previews."""
    provenance = result.ei_profile_provenance
    if (
        allow_legacy
        and provenance == ""
        and result.disclosures == {}
        and all("ei_profile_provenance" not in row for row in result.rows)
    ):
        warning = "Legacy sweep. EI source and modeling limits unknown. Regenerate before use."
        return ReportLimits(warning, f"\n\n{warning}\n")
    if any(
        row["ei_profile_provenance"] != provenance
        for row in result.rows
        if "ei_profile_provenance" in row
    ):
        raise ValueError(
            "all rows must share one ei_profile_provenance with the sweep "
            "before a single sweep-level EI note can be published"
        )
    verify_ei_provenance(provenance)
    for row in result.rows:
        if "ei_profile_provenance" in row:
            verify_ei_provenance(row["ei_profile_provenance"])
    if not isinstance(result.disclosures, dict) or any(
        result.disclosures.get(key) != text for key, text in DISCLOSURES.items()
    ):
        raise ValueError(
            "Missing or inconsistent sweep disclosures. Regenerate with the fitting CLI."
        )
    caption = (
        "Open-loop replay fixes hand motion. The golfer cannot adapt.\n"
        "Captured bend can overstate the flex-versus-rigid difference.\n"
        f"EI {provenance} (generic). Reference lead-in allowance {LEAD_IN_ALLOWANCE_MPS:.3f} m/s."
    )
    notes = f"\n\nEI Profile Provenance: `{provenance}`\n{ei_disclosure(provenance)}\n"
    notes += "".join(f"- {key}: {text}\n" for key, text in result.disclosures.items())
    return ReportLimits(caption, notes)


def write_report(
    result: SweepResult, out_dir: Path, settings: ReportSettings | None = None
) -> list[Path]:
    """Write one PNG page per flex, then ``<stem>.json`` and ``<stem>.md``.

    The EI provenance and the owner's disclosures are written beside the table;
    a sweep without a provenance is refused, so no report can omit them.

    Raises:
        ValueError: missing or inconsistent EI provenance or disclosures.
    """
    limits = report_limits(result)
    s = settings or load_report_settings()
    out_dir.mkdir(parents=True, exist_ok=True)
    records = summary_rows(result, s)
    checks = bend_rate_checks(result)
    paths = []
    for record in records:
        flex = record["flex"]
        fig = render_page(record, result.traces.get(flex), s, checks[flex])
        path = out_dir / f"{s.page_stem}_{_UNSAFE.sub('_', str(record['flex']))}.png"
        fig.text(
            0.5, 0.945, limits.caption, ha="center", va="top", fontsize=s.font_size
        )
        fig.savefig(path, metadata={"Description": limits.notes})
        paths.append(path)
    lines = {f: bend_rate_lines(c, s.bend_rate)[0] for f, c in checks.items()}
    rate = {f: {"flagged": None if c is None else c.flagged, "lines": lines[f]}
            for f, c in checks.items()}  # fmt: skip
    table = {"columns": ["flex", *(m.key for m in s.metrics)], "rows": records,
             "ei_profile_provenance": result.ei_profile_provenance,
             "ei_profile_disclosure": ei_disclosure(result.ei_profile_provenance),
             "disclosures": result.disclosures,
             "bend_rate": rate}  # fmt: skip
    json_path, md_path = out_dir / f"{s.page_stem}.json", out_dir / f"{s.page_stem}.md"
    json_path.write_text(json.dumps(table, indent=2), encoding="utf-8")
    notes = "".join(f"\n- {f}: " + " ".join(t) for f, t in lines.items())
    md_path.write_text(
        markdown_table(records, s.metrics, s.missing_text) + notes + limits.notes,
        encoding="utf-8",
    )
    return [*paths, json_path, md_path]
