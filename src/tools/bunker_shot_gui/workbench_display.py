"""Assemble desktop and headless workbench reports on shared scales."""

from __future__ import annotations

from dataclasses import dataclass

from bunkershot3d.solvers import EnvelopeStatus

from .field import LoadComponent, LoadScale, SoleLoadField
from .outcomes import DesignEvaluation, WorkbenchComparison
from .render import field_scales
from .render3d import SceneScale, scene_scale
from .report import comparison_report, evaluation_report
from .shot3d import ShotScene


@dataclass(frozen=True)
class WorkbenchDisplay:
    """One report, the least trustworthy verdict and common display bounds."""

    report: str
    status: EnvelopeStatus
    density: tuple[float, float] | None
    loads: dict[LoadComponent, LoadScale] | None
    scene: SceneScale | None


def workbench_display(
    source: DesignEvaluation | WorkbenchComparison,
) -> WorkbenchDisplay:
    """Prepare a complete evaluation or comparison without running a solver.

    Both halves of a comparison share one density ramp, one set of load scales
    and one world box. Left to themselves each panel stretches to its own
    extremes, which makes two grinds look identical however far apart they are.
    Missing fields and scenes contribute no limits, including for refused shots.

    Args:
        source: One evaluated design, or an A/B comparison of two.

    Returns:
        The report text, verdict and shared limits a client draws from.

    Raises:
        TypeError: if ``source`` is neither of those.
    """
    evaluations: tuple[DesignEvaluation, ...]
    if isinstance(source, WorkbenchComparison):
        evaluations = (source.left, source.right)
        status = source.worst_status
        sections = [comparison_report(source)]
    elif isinstance(source, DesignEvaluation):
        evaluations = (source,)
        status = source.shot.status
        sections = []
    else:
        raise TypeError("Expected a workbench evaluation or comparison")
    sections.extend(evaluation_report(item) for item in evaluations)
    return WorkbenchDisplay(
        report="\n".join(sections),
        status=status,
        density=_density_limits(evaluations),
        loads=_shared_scales(evaluations),
        scene=_shared_scene_scale(evaluations),
    )


def _fields(
    evaluations: tuple[DesignEvaluation, ...],
) -> tuple[SoleLoadField, ...]:
    """Return the load fields of the evaluations that produced one."""
    return tuple(
        evaluation.shot.sole_field
        for evaluation in evaluations
        if evaluation.shot.sole_field is not None
    )


def _shared_scales(
    evaluations: tuple[DesignEvaluation, ...],
) -> dict[LoadComponent, LoadScale] | None:
    """Return the one set of colour scales every supplied design is drawn on.

    Args:
        evaluations: The designs about to be painted together.

    Returns:
        The merged scales, or ``None`` when no design produced a field.
    """
    fields = _fields(evaluations)
    return field_scales(fields) if fields else None


def _scenes(
    evaluations: tuple[DesignEvaluation, ...],
) -> tuple[ShotScene, ...]:
    """Return every 3-D scene among the supplied designs.

    Args:
        evaluations: The designs about to be drawn together.

    Returns:
        The scenes, skipping any design whose shot did not produce one.
    """
    return tuple(
        scene
        for evaluation in evaluations
        if (scene := evaluation.shot.scene) is not None
    )


def _shared_scene_scale(
    evaluations: tuple[DesignEvaluation, ...],
) -> SceneScale | None:
    """Return the one world box every supplied scene is drawn in.

    Args:
        evaluations: The designs about to be drawn together.

    Returns:
        The covering box, or ``None`` when no design produced a scene. The
        same argument as the colour scales: two divots each framed to their
        own extent look like the same divot.
    """
    scenes = _scenes(evaluations)
    return scene_scale(scenes) if scenes else None


def _density_limits(
    evaluations: tuple[DesignEvaluation, ...],
) -> tuple[float, float] | None:
    """Return the one impulse-density ramp every supplied map is drawn on.

    Args:
        evaluations: The designs about to be painted together.

    Returns:
        ``(0, peak)`` over all of them, or ``None`` when no map exists or the
        maps are empty -- in which case the widget falls back to its own
        stretch, which for a single empty map is harmless.
    """
    maps = [
        evaluation.shot.sole_load
        for evaluation in evaluations
        if evaluation.shot.sole_load is not None
    ]
    peaks = [sole_load.peak_density_pa_s for sole_load in maps]
    top = max(peaks, default=0.0)
    return (0.0, top) if top > 0.0 else None
