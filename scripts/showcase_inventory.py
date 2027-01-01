"""Showcase inventory: computed-but-unshown modules with validation status (#18162).

Read the candidate records in ``scripts/config/showcase_inventory.json``
and check the evidence paths and production scheduling rule.

Run ``python -m scripts.showcase_inventory`` to check the inventory
against the checkout, or ``--write-doc`` to regenerate the document.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, fields
from pathlib import Path

VERDICTS = ("ready-to-video", "needs-validation-or-wiring", "do-not-show")
REPORT_PLOT_SOURCE = "src/tools/swing_report_package/report_plots.py"


@dataclass(frozen=True)
class InventoryEntry:
    """One computed-but-unshown (or already-shown) candidate module."""

    name: str
    module: str
    computes: str
    tests: tuple[str, ...]
    callers: tuple[str, ...]
    overlap: str
    report_overlap: str
    verdict: str
    reason: str
    validated_for_showcased_swing: bool
    scheduled_for_production: bool


def _load_entries(path: Path) -> tuple[InventoryEntry, ...]:
    """Load typed inventory records without coercing malformed flags or paths."""
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a non-empty list of inventory records")
    expected = {field.name for field in fields(InventoryEntry)}
    entries = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Expected an inventory object")
        missing = sorted(expected - set(row))
        if missing:
            raise ValueError(f"Missing inventory fields: {', '.join(missing)}")
        unknown = sorted(set(row) - expected)
        if unknown:
            raise ValueError(f"Unknown inventory fields: {', '.join(unknown)}")
        for key in ("tests", "callers"):
            if not isinstance(row.get(key), list):
                raise ValueError(f"{key} must be an array of paths")
            row[key] = tuple(row[key])
        entries.append(InventoryEntry(**row))
    return tuple(entries)


ENTRIES = _load_entries(Path(__file__).with_name("config") / "showcase_inventory.json")


def _text_errors(label: str, value: object) -> list[str]:
    if not isinstance(value, str) or not value.strip():
        return [f"{label}: must be a non-empty string"]
    if any(ch in value for ch in ("\n", "|")):
        return [f"{label}: must not contain newline or pipe"]
    return []


def validate_entries(entries: tuple[InventoryEntry, ...], root: Path) -> list[str]:
    """Return contract violations; an empty list means the inventory holds."""
    errors: list[str] = []
    seen: set[str] = set()
    for entry in entries:
        label = entry.name if isinstance(entry.name, str) else repr(entry.name)
        for field in (
            "name",
            "module",
            "computes",
            "overlap",
            "report_overlap",
            "reason",
        ):
            errors += _text_errors(f"{label}.{field}", getattr(entry, field))
        if isinstance(entry.name, str):
            if entry.name in seen:
                errors.append(f"{label}: duplicate name")
            seen.add(entry.name)
        if entry.verdict not in VERDICTS:
            errors.append(f"{label}: unknown verdict {entry.verdict!r}")
        if type(entry.validated_for_showcased_swing) is not bool:
            errors.append(
                f"{label}: validated_for_showcased_swing must be bool, "
                f"got {type(entry.validated_for_showcased_swing).__name__}"
            )
        elif entry.scheduled_for_production and not entry.validated_for_showcased_swing:
            errors.append(
                f"{label}: scheduled for production without validated "
                "output for the showcased swing"
            )
        if type(entry.scheduled_for_production) is not bool:
            errors.append(f"{label}: scheduled_for_production must be bool")
        if isinstance(entry.module, str) and entry.module:
            if not (root / entry.module).exists():
                errors.append(f"{label}: module missing: {entry.module}")
        for kind, paths in (
            ("test", entry.tests),
            ("caller", entry.callers),
        ):
            if not isinstance(paths, tuple) or any(
                not isinstance(p, str) or not p.strip() for p in paths
            ):
                errors.append(f"{label}: {kind} paths must be non-empty strings")
                continue
            for rel in paths:
                if not (root / rel).exists():
                    errors.append(f"{label}: {kind} missing: {rel}")
    return errors


def render_markdown(entries: tuple[InventoryEntry, ...]) -> str:
    """Render the inventory document; the test pins the file to this output."""
    count = sum(e.validated_for_showcased_swing for e in entries)
    queued = sum(e.scheduled_for_production for e in entries)
    noun = "candidate" if len(entries) == 1 else "candidates"
    verb = "has" if count == 1 else "have"
    lines = [
        "# Showcase Inventory: Computed but Unshown Modules",
        "",
        "The [inventory source](../../scripts/config/showcase_inventory.json) "
        "tracks #18162. Regenerate with `python -m scripts.showcase_inventory --write-doc`.",
        "",
        f"{count} of {len(entries)} {noun} {verb} validated output for the showcased "
        f"swing ({queued} scheduled for production). Scheduling requires validated "
        'output. "Ready to video" means the code has tests and can use inputs '
        "from a fit.",
        "",
        "Showcase videos already published (see `README.md` and "
        "`scripts/build_readme_showcase_assets.py`): 01 impact and club, "
        "02 ball flight, 05 ground reaction, 06 torques and kinematic "
        "sequence, 07 tension/compression, 09 four shaft flexes.",
        "",
        "Swing-report figures are the plots in "
        f"`{REPORT_PLOT_SOURCE}`: `kinematic_sequence` (segment rotation "
        "speed and downswing peak order), `energy_power` (joint power, "
        "energy transfer, segment kinetic energy), `work_impulse` (grip-force "
        "power, work and impulse along the hand path), `hand_path_forces`, "
        "`ground_reaction` (vertical force, impulse, centre-of-pressure and "
        "centre-of-mass paths over the ground), `drift_control` (drift and "
        "control grip force, ratio), `screw_axis` (closure rate, pitch, axis "
        "tilt), `phase_plots` (X-factor and pelvis sway against their rates) "
        "and `reference_overlay` (swing angles against the tour reference). "
        "The synthetic acceleration-ratio comparison "
        "(`scripts/research/acceleration_ratio_showcase.py`) shows fixed "
        "analytic states, not golfer output, and overlaps no candidate.",
        "",
        "| Candidate | Module | Computes | Validated for Showcase | "
        "Scheduled | Video Overlap | Report Figures Overlap | Verdict | Reason |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for e in entries:
        callers = ", ".join(e.callers) if e.callers else "none found"
        validated = "yes" if e.validated_for_showcased_swing else "no"
        scheduled = "yes" if e.scheduled_for_production else "no"
        lines.append(
            f"| {e.name} | `{e.module}` | {e.computes} | {validated} | "
            f"{scheduled} | {e.overlap} | {e.report_overlap} | "
            f"{e.verdict} | {e.reason} |"
        )
        lines.append(
            f"| | tests: {', '.join('`' + t + '`' for t in e.tests)} | "
            f"callers: {callers} | | | | | | |"
        )
    lines += [
        "",
        "## Verified Defects and Corrections",
        "",
        "- The API engine-driven kinematic sequence needs "
        "`get_segment_angular_velocities`; no engine under `src/` defines "
        "it (the API guards with `hasattr`).",
        "- Two defects reported in earlier triage are fixed on current "
        "`main` and are not carried here as defects: "
        "`compute_passive_squaring_torque` takes `in_plane_radius_m`, and "
        "`compute_lyapunov_divergence` is defined and tested.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Validate the inventory, optionally regenerate valid docs, and return 1 on errors."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-doc", action="store_true")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    errors = validate_entries(ENTRIES, root)
    if args.write_doc and not errors:
        doc = root / "docs" / "portfolio" / "showcase_inventory.md"
        doc.write_text(render_markdown(ENTRIES), encoding="utf-8")
    for error in errors:
        print(f"ERROR: {error}")
    print(f"showcase inventory: {len(ENTRIES)} entries, {len(errors)} errors")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
