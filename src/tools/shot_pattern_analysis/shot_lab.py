"""Embeddable, headless Shot Lab distribution comparison."""

from base64 import b64encode
from collections.abc import Sequence
from io import BytesIO
from threading import Lock

from matplotlib.axes import Axes
from matplotlib.figure import Figure

from src.shared.python.physics.shot_lab import Flight, Scenario, deliver, simulate
from src.shared.python.physics.shot_presets import preset, retention
from src.shared.python.physics.shot_sampling import Spreads, sample

from .figure_style import PUBLICATION_PATTERN_COLORS
from .shot_lab_preview import LabGroup, LabPlot

# Agg shares font state across threads. Serialize plotting, never sampling.
_RENDER_LOCK = Lock()
_STAMP = "Simulated · distance unvalidated (#15443)"
_SMALL_SAMPLE = 30  # fewer valid flights than this is flagged on the sample plots


_PANELS = (
    ("Landing", "Right (m)", "Forward (m)"),
    ("Apex Profile", "Rank Among Flights (Ascending)", "Apex (m)"),
    ("Launch and Spin", "Launch (°)", "Spin (rpm)"),
    ("Nominal D-Plane · Path to Face · × Launch", "Right (°)", "Elevation (°)"),
)


def _readout(label: str, s: Scenario, flight: Flight) -> str:
    d = deliver(s)
    return (
        f"{label}    Face-to-Path {d.face_to_path_deg:+.1f}°    "
        f"Start {flight.start_deg:+.1f}°    Strike (toe, high) {d.toe_mm:+.1f}, {d.high_mm:+.1f} mm    "
        f"Launch {flight.launch_deg:.1f}°    Spin {flight.spin_rpm:.0f} rpm    "
        f"Transfer fraction (assumed) alignment {s.alignment_gain:g}, grip {s.grip_gain:g}"
    )


def _plot_group(
    axes: Sequence[Axes],
    valid: list[Flight],
    s: Scenario,
    nominal: Flight | None,
    label: str,
    color: str,
) -> None:
    """Plot sampled flights and nominal delivery for one preset."""
    axes[0].scatter(
        [f.right_m for f in valid],
        [f.forward_m for f in valid],
        label=label,
        color=color,
        alpha=0.55,
    )
    axes[1].plot(
        sorted(f.apex_m for f in valid),
        label=label,
        color=color,
        linewidth=2,
        marker=".",
    )
    axes[2].scatter(
        [f.launch_deg for f in valid],
        [f.spin_rpm for f in valid],
        label=label,
        color=color,
        alpha=0.55,
    )
    d = deliver(s)
    axes[3].plot(
        [d.path_deg, d.face_deg],
        [d.attack_deg, s.loft_deg],
        marker="o",
        label=label,
        color=color,
        linewidth=2,
    )
    if nominal is None:
        return
    axes[3].scatter(
        [nominal.start_deg], [nominal.launch_deg], marker="x", color=color, s=65
    )


def _sample_note(counts: dict[str, int], attempted: int) -> str:
    """Valid and attempted counts for the sample plots, flagging small groups."""
    shown = "    ".join(f"{label} {n}/{attempted}" for label, n in counts.items())
    note = f"Valid / Attempted: {shown}"
    small = [label for label, n in counts.items() if n < _SMALL_SAMPLE]
    if small:
        note += f"\nSmall Sample (Under {_SMALL_SAMPLE} Valid): {', '.join(small)}"
    return note


def compare(
    name: str,
    *,
    seed: int,
    count: int,
    spreads: Spreads = Spreads(),
    left: bool = False,
    setup: bool = True,
    residual: bool = True,
) -> Figure:
    """Pair a shape with neutral using identical draws. Return an unsaved figure.

    Raises ValueError for an unknown shape, an invalid seed or count, or when
    either group has no valid flight, so no sample plot is ever blank.
    """
    if name not in ("fade", "draw", "low", "high"):
        raise ValueError("choose a shape to compare with neutral")
    fig = Figure(figsize=(15, 10), facecolor="white")
    axes = fig.subplots(2, 2).ravel()
    fig.subplots_adjust(
        left=0.08, right=0.975, bottom=0.26, top=0.86, hspace=0.68, wspace=0.23
    )
    neutral = preset("neutral", left=left)
    reference = simulate(neutral)
    if reference is None:
        raise ValueError("neutral requires contact")
    counts: dict[str, int] = {}
    fig.suptitle(
        f"Shot Lab    /    Neutral vs {name.title()}",
        x=0.055,
        ha="left",
        fontsize=21,
        weight="bold",
    )
    fig.text(
        0.055,
        0.918,
        f"{'Left' if left else 'Right'}-Handed Golfer   ·   Golfer does not adapt   ·   Assumed variability   ·   Seed {seed}   ·   {count} attempts per group   ·   Setup {'on' if setup else 'off'}   ·   Residual {'on' if residual else 'off'}",
    )
    for index, key in enumerate(("neutral", name)):
        s = preset(key, left=left)
        nominal = simulate(s)
        if nominal is None:
            raise ValueError("preset requires contact")
        group = sample(
            s, spreads, seed=seed, count=count, setup=setup, residual=residual
        )
        flights = [simulate(row) for row in group]
        valid = [f for f in flights if f is not None]
        label = key.title()
        statuses = [deliver(row).status for row in group]
        tally = f"Ground {statuses.count('ground')}   Miss {statuses.count('miss')}"
        if not valid:
            raise ValueError(
                f"{label} has no valid flight in {count} attempts: {tally}"
            )
        counts[label] = len(valid)
        color = PUBLICATION_PATTERN_COLORS.get(
            key.title(), "#087964" if index else PUBLICATION_PATTERN_COLORS["Straight"]
        )
        _plot_group(axes, valid, s, nominal, label, color)
        fig.text(
            0.055,
            0.159 - index * 0.029,
            _readout(label, s, nominal),
            fontsize=10,
            color=color,
        )
        summary = f"{label}   {tally}"
        if index:
            share = retention(name, flights, neutral=reference, left=left)
            summary += f"   Retention {share:.1%}"
        fig.text(0.055 + index * 0.4, 0.096, summary, weight="bold")
    note = _sample_note(counts, count)
    for ax, (title, x, y) in zip(
        axes,
        _PANELS,
        strict=True,
    ):
        ax.set_title(f"{title}\n{_STAMP}", fontsize=11)
        ax.set(xlabel=x if ax is axes[3] else f"{x}\n{note}", ylabel=y)
        ax.grid(alpha=0.18)
        ax.legend(frameon=False)
    labels = [f"{key} {value:g}" for key, value in spreads.labels().items()]
    for i in range(2):
        fig.text(
            0.055,
            0.058 - 0.025 * i,
            "    ·    ".join(labels[i * 4 : i * 4 + 4]),
            fontsize=10,
        )
    return fig


def plot_panels(groups: Sequence[LabGroup]) -> list[LabPlot]:
    """Render the comparison as responsive panels without rerunning the solver."""
    if not groups:
        raise ValueError("expected at least one Shot Lab group")
    with _RENDER_LOCK:
        return _render(groups)


def _render(groups: Sequence[LabGroup]) -> list[LabPlot]:
    figures = [Figure(figsize=(6, 4.05), layout="constrained") for _ in _PANELS]
    axes = [figure.subplots() for figure in figures]
    counts = {}
    for index, group in enumerate(groups):
        valid = [f for f in group.flights if f is not None]
        counts[group.label] = len(valid)
        if valid:
            _plot_group(
                axes,
                valid,
                group.scenario,
                group.nominal,
                group.label,
                PUBLICATION_PATTERN_COLORS["Straight"]
                if index == 0 and len(groups) == 2
                else "#087964",
            )
    if not any(counts.values()):
        return []
    note = _sample_note(counts, len(groups[0].flights))
    panels = []
    for index, (ax, (title, x, y)) in enumerate(zip(axes, _PANELS, strict=True)):
        ax.set(xlabel=x if index == 3 else f"{x}\n{note}", ylabel=y)
        ax.set_title(f"{title}\n{_STAMP}", fontsize=11)
        ax.legend(frameon=False)
        ax.grid(alpha=0.18)
        buffer = BytesIO()
        figures[index].savefig(buffer, format="png", dpi=100)
        panels.append(
            LabPlot(title=title, png=b64encode(buffer.getvalue()).decode("ascii"))
        )
    return panels
