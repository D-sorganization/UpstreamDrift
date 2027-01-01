"""Run the MJX knot optimiser head-to-head benchmark (#11058).

Run as ``python -m scripts.benchmark_mjx_knot_solvers --work <scratch>`` with
the JAX/MJX interpreter, so every solver runs on the same MuJoCo build. Each
(capture, solver) is one full pipeline run; its ``receipt.json`` (and the MJX
receipt) is copied under ``--evidence`` with a ``run.json`` of the command,
exit code and wall clock. A case directory holding only ``reuse.json``
(``{"from": "<relative path>"}``) scores an earlier run's receipts instead.
``--render-only`` rebuilds ``rows.json`` and
``REPORT.md`` from the committed receipts without running anything.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from src.shared.python.motion_matching.solver_benchmark import (
    MJX_SOLVERS,
    WARM_START_SOLVER,
    aggregate_seeded_rows,
    promotion_decision,
    render_report,
    row_from_receipt,
    unavailable_row,
)

REPO = Path(__file__).resolve().parents[1]
FULL_BODY = "docs/development/full_body_models"
EVIDENCE = REPO / FULL_BODY / "evidence/mjx_benchmark"
# The L-BFGS rows the warm-start arm is judged against (40.8 / 42.6 mm).
LBFGS60_EVIDENCE = REPO / FULL_BODY / "evidence/mjx_benchmark_lbfgs60"
LBFGS60_MJX_ITERATIONS = 60
# The canonical calibrated runs (CANONICAL_RUN.md, section 2A).
CAPTURES: dict[str, list[str]] = {
    "driver": [
        "--spec",
        f"{FULL_BODY}/full_body_spec_anthro_driver.json",
        "--capture",
        "driver",
        "--static-seeds",
    ],
    "iron": [
        "--spec",
        f"{FULL_BODY}/full_body_spec_anthro_iron7.json",
        "--capture",
        "iron",
        "--static-seeds",
        "--zmp-filter",
    ],
}
SOLVER_ORDER = (
    "none",
    "shooting",
    "mjx-adam",
    "mjx-lbfgs",
    WARM_START_SOLVER,
    "ipopt",
)
# Where the benchmark departs from the #11058 solver list, and why.
SOLVER_NOTES = (
    "SciPy arm: `mjx-lbfgs` runs L-BFGS-B over the same `delta_knots` on the "
    "exact JAX gradient instead of `least_squares` (trf) with a finite-difference "
    "Jacobian through the shared simulator; one FD Jacobian needs one full "
    "shared-simulator replay per knot parameter, so that arm was not run.",
    "Every optimised reference is rescored through the shared "
    "`FullBodySimulator` (`shared_simulator_replay`); the MJX plant's own RMS "
    "is not used for any comparison.",
    "`ipopt` has no pipeline stage; it is recorded as unavailable with the "
    "interpreter's binding status.",
    "Promotion needs the candidate's replay RMS <= shooting fit on every "
    "capture, a `converged` stop inside the iteration budget (Adam has no "
    "convergence test, so it can only stop on the budget) and a downswing "
    "weight fraction above zero. Each MJX method is judged separately.",
)


def solver_args(solver: str, *, shooting_passes: int, mjx_iterations: int) -> list[str]:
    """Pipeline flags that select ``solver``; every other flag is shared."""
    if solver == "none":
        return []
    if solver == "shooting":
        return ["--shooting-fit", str(shooting_passes)]
    if solver in MJX_SOLVERS:
        method = solver.removeprefix("mjx-")
        return [
            "--trajectory-optimiser",
            "mjx-knots",
            "--mjx-method",
            method,
            "--mjx-iterations",
            str(mjx_iterations),
        ]
    raise ValueError(f"solver {solver!r} is not a pipeline solver")


def warm_start_arm_budget(
    capture: str, *, mjx_iterations: int, reference: Path = LBFGS60_EVIDENCE
) -> dict[str, Any]:
    """The L-BFGS-60 row's budget for ``capture``: same iterations, same clock.

    Raises ``ValueError`` unless ``mjx_iterations`` is the L-BFGS-60 budget.
    """
    if capture not in CAPTURES:
        raise ValueError(f"unknown capture {capture!r}")
    if mjx_iterations != LBFGS60_MJX_ITERATIONS:
        raise ValueError(
            f"warm-start arm needs mjx_iterations={LBFGS60_MJX_ITERATIONS} "
            f"(the L-BFGS-60 budget), got {mjx_iterations}"
        )
    run_path = reference / f"{capture}_mjx-lbfgs" / "run.json"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    return {
        "mjx_iterations": mjx_iterations,
        "wall_clock_budget_s": float(run["wall_clock_s"]),
    }


def warm_start_solver_args(
    capture: str, *, mjx_iterations: int, checkpoint: Path | str
) -> list[str]:
    """L-BFGS ``mjx-knots`` flags seeded from ``checkpoint`` (all parser-valid)."""
    warm_start_arm_budget(capture, mjx_iterations=mjx_iterations)
    if not str(checkpoint).strip():
        raise ValueError("warm-start arm needs a regressor checkpoint path")
    lbfgs = solver_args("mjx-lbfgs", shooting_passes=0, mjx_iterations=mjx_iterations)
    preview = ["--neural-mode", "preview", "--neural-checkpoint", str(checkpoint)]
    return [*lbfgs, *preview]


def warm_start_row_from_receipt(
    capture: str,
    receipt: dict[str, Any],
    *,
    wall_clock_s: float,
    budget: dict[str, Any],
) -> dict[str, Any]:
    """Score an accepted warm-start run on the shared-simulator replay RMS alone.

    A run whose neural proposal was not accepted (for example a classical
    fallback) is recorded as ``unavailable`` with the ``fallback_reason``; a
    missing ``neural_proposal`` block counts as not accepted, and a receipt
    whose ``neural.executed_mode`` disagrees with an accepted proposal is
    refused as inconsistent. The MJX plant and surrogate RMS fields never
    reach the row. Raises ``KeyError`` when an accepted receipt has no
    ``shared_simulator_replay``.
    """
    stage = receipt.get("trajectory_optimiser")
    raw = stage.get("neural_proposal") if isinstance(stage, dict) else None
    proposal = raw if isinstance(raw, dict) else {}
    neural = receipt.get("neural")
    executed = neural.get("executed_mode") if isinstance(neural, dict) else None
    accepted = proposal.get("accepted") is True
    if not accepted or executed not in (None, "preview"):
        detail = (
            f"receipt neural.executed_mode is {executed!r}"
            if accepted
            else proposal.get("fallback_reason") or "no accepted proposal"
        )
        reason = f"neural proposal not accepted: {detail}"
        return unavailable_row(capture, WARM_START_SOLVER, reason)
    row = row_from_receipt(
        capture, WARM_START_SOLVER, receipt, wall_clock_s=wall_clock_s
    )
    row["rms_source"] = "trajectory_optimiser.shared_simulator_replay"
    row["within_wall_clock_budget"] = wall_clock_s <= budget["wall_clock_budget_s"]
    row.update(budget)
    return row


def warm_start_unavailable_reason() -> str:
    """Why the warm-start arm cannot run without a checkpoint."""
    return "no warm-start checkpoint; pass --warm-start-checkpoint <checkpoint>"


def blocked_reason(solver: str) -> str:
    """Why ``solver`` has no pipeline run on this host."""
    if solver == WARM_START_SOLVER:
        return warm_start_unavailable_reason()
    # An importable binding still has no pipeline stage here.
    return ipopt_unavailable_reason() or "IPOPT importable but has no pipeline stage"


def ipopt_unavailable_reason() -> str | None:
    """None when an IPOPT binding is importable in this interpreter."""
    found = [m for m in ("cyipopt", "pydrake") if importlib.util.find_spec(m)]
    if found:
        return None
    return (
        f"no IPOPT binding (cyipopt or pydrake) importable in Python "
        f"{platform.python_version()} on {platform.system()}"
    )


def run_case(capture: str, solver: str, args: argparse.Namespace) -> None:
    """Run one (capture, solver) pipeline case and record its evidence."""
    out = Path(args.work) / f"{capture}_{solver}"
    if solver == WARM_START_SOLVER:
        ckpt = Path(args.warm_start_checkpoint)
        flags = warm_start_solver_args(
            capture, mjx_iterations=args.mjx_iterations, checkpoint=ckpt
        )
    else:
        flags = solver_args(
            solver,
            shooting_passes=args.shooting_passes,
            mjx_iterations=args.mjx_iterations,
        )
    command = [
        sys.executable,
        "-m",
        "src.shared.python.motion_matching.pipeline.cli",
        *CAPTURES[capture],
        "--out",
        str(out),
        *flags,
    ]
    start = time.perf_counter()
    with open(
        Path(args.work) / f"{capture}_{solver}.log", "w", encoding="utf-8"
    ) as log:
        proc = subprocess.run(  # noqa: S603 - fixed argv, no shell
            command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, check=False
        )
    elapsed = time.perf_counter() - start
    dest = Path(args.evidence) / f"{capture}_{solver}"
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("receipt.json", "mjx_optimisation_receipt.json"):
        if (out / name).is_file():
            shutil.copyfile(out / name, dest / name)
    recorded = ["python", *command[1:]]
    recorded[recorded.index("--out") + 1] = "<work>"
    run = {"command": recorded, "returncode": proc.returncode, "wall_clock_s": elapsed}
    (dest / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")


def _resolve_case(case: Path) -> Path:
    """Follow a ``reuse.json`` pointer to an earlier run's committed receipts.

    A re-run that changes only one solver reuses the other solvers' receipts
    by reference, so the ledger does not count the same run twice.
    """
    pointer = case / "reuse.json"
    if not pointer.is_file():
        return case
    pointer_data = json.loads(pointer.read_text(encoding="utf-8"))
    target = (case / pointer_data["from"]).resolve()
    if not (target / "run.json").is_file():
        raise FileNotFoundError(f"reuse pointer {pointer} names no run: {target}")
    expected_sha256 = pointer_data.get("expected_sha256")
    if expected_sha256:
        receipt_path = target / "receipt.json"
        if not receipt_path.is_file():
            raise FileNotFoundError(
                f"reuse pointer {pointer} target has no receipt.json: {receipt_path}"
            )
        actual_sha256 = hashlib.sha256(receipt_path.read_bytes()).hexdigest()
        if actual_sha256 != expected_sha256:
            raise ValueError(
                f"Receipt SHA-256 mismatch for reused case {target}: "
                f"expected {expected_sha256}, got {actual_sha256}"
            )
    return target


def load_rows_for_case(
    capture: str, solver: str, evidence: Path
) -> list[dict[str, Any]]:
    """Load one or multiple seeded runs for a given (capture, solver) case."""
    prefix = f"{capture}_{solver}"
    exact = evidence / prefix
    matching = sorted(evidence.glob(f"{prefix}_seed*"))
    if not matching and exact.is_dir():
        matching = [exact]
    if not matching:
        return [unavailable_row(capture, solver, f"no case directory for {prefix}")]
    rows: list[dict[str, Any]] = []
    for case_dir in matching:
        case = _resolve_case(case_dir)
        run_path = case / "run.json"
        if solver == "ipopt" or not run_path.is_file():
            note = case / "unavailable.json"
            default = (
                "no IPOPT binding"
                if solver == "ipopt"
                else warm_start_unavailable_reason()
                if solver == WARM_START_SOLVER
                else "no run.json"
            )
            reason = (
                json.loads(note.read_text(encoding="utf-8"))["reason"]
                if note.is_file()
                else default
            )
            rows.append(unavailable_row(capture, solver, reason))
            continue
        run = json.loads(run_path.read_text(encoding="utf-8"))
        if run.get("returncode", 0) != 0 or not (case / "receipt.json").is_file():
            rows.append(
                unavailable_row(
                    capture,
                    solver,
                    f"pipeline exited {run.get('returncode')}; see run log",
                )
            )
            continue
        receipt = json.loads((case / "receipt.json").read_text(encoding="utf-8"))
        if solver == WARM_START_SOLVER:
            row = warm_start_row_from_receipt(
                capture,
                receipt,
                wall_clock_s=float(run["wall_clock_s"]),
                budget=warm_start_arm_budget(
                    capture, mjx_iterations=LBFGS60_MJX_ITERATIONS
                ),
            )
        else:
            mjx_path = case / "mjx_optimisation_receipt.json"
            row = row_from_receipt(
                capture,
                solver,
                receipt,
                wall_clock_s=float(run["wall_clock_s"]),
                mjx_receipt=(
                    json.loads(mjx_path.read_text(encoding="utf-8"))
                    if mjx_path.is_file()
                    else None
                ),
            )
        rows.append(row)
    return rows


def load_row(capture: str, solver: str, evidence: Path) -> dict[str, Any]:
    """Return the single aggregated result row for one (capture, solver)."""
    rows = load_rows_for_case(capture, solver, evidence)
    if len(rows) == 1:
        return rows[0]
    aggregated = aggregate_seeded_rows(rows)
    return (
        aggregated[0] if aggregated else unavailable_row(capture, solver, "empty runs")
    )


def render(evidence: Path, *, allow_synthetic: bool = False) -> list[dict[str, Any]]:
    """Write rows.json and REPORT.md from receipts and return promotion decisions."""
    run = json.loads((evidence / "provenance.json").read_text(encoding="utf-8"))
    # The notes describe the method, not the run, so they come from this file.
    provenance = {**run, "notes": list(SOLVER_NOTES)}
    rows = [
        load_row(capture, solver, evidence)
        for capture in provenance["captures"]
        for solver in provenance["solvers"]
    ]
    decisions = [
        promotion_decision(rows, candidate=solver, allow_synthetic=allow_synthetic)
        for solver in sorted(MJX_SOLVERS)
        if solver in provenance["solvers"]
    ]
    (evidence / "rows.json").write_text(
        json.dumps({"rows": rows, "decisions": decisions}, indent=2) + "\n",
        encoding="utf-8",
    )
    (evidence / "REPORT.md").write_text(
        render_report(rows, decisions, provenance), encoding="utf-8"
    )
    return decisions


def _git_head() -> str:
    return subprocess.run(  # noqa: S603, S607 - fixed argv
        ["git", "rev-parse", "HEAD"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments, run the requested solver cases, and render decisions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", help="scratch directory for full run outputs")
    parser.add_argument("--evidence", default=str(EVIDENCE))
    parser.add_argument(
        "--captures", nargs="+", default=list(CAPTURES), choices=list(CAPTURES)
    )
    parser.add_argument(
        "--solvers", nargs="+", default=list(SOLVER_ORDER), choices=SOLVER_ORDER
    )
    parser.add_argument("--shooting-passes", type=int, default=8)
    parser.add_argument("--mjx-iterations", type=int, default=40)
    parser.add_argument(
        "--warm-start-checkpoint",
        type=Path,
        default=None,
        help="trained inverse-regressor checkpoint_best.json for the warm-start arm",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[0],
        help="RNG seeds for repeated runs (default: [0])",
    )
    parser.add_argument(
        "--allow-synthetic",
        action="store_true",
        default=False,
        help="Allow synthetic receipts during promotion decision (default: False)",
    )
    parser.add_argument("--render-only", action="store_true")
    args = parser.parse_args(argv)
    evidence = Path(args.evidence)
    if not args.render_only:
        if not args.work:
            parser.error("--work is required unless --render-only")
        import mujoco  # the build every solver ran on

        Path(args.work).mkdir(parents=True, exist_ok=True)
        evidence.mkdir(parents=True, exist_ok=True)
        provenance = {
            "commit": _git_head(),
            "python": platform.python_version(),
            "mujoco": mujoco.__version__,
            "host": platform.node(),
            "captures": args.captures,
            "solvers": args.solvers,
            "shooting_passes": args.shooting_passes,
            "mjx_iterations": args.mjx_iterations,
            "seeds": args.seeds,
        }
        (evidence / "provenance.json").write_text(
            json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
        )
        for capture in args.captures:
            for solver in args.solvers:
                if solver == "ipopt" or (
                    solver == WARM_START_SOLVER and args.warm_start_checkpoint is None
                ):
                    case = evidence / f"{capture}_{solver}"
                    case.mkdir(parents=True, exist_ok=True)
                    reason = blocked_reason(solver)
                    (case / "unavailable.json").write_text(
                        json.dumps({"reason": reason}, indent=2) + "\n",
                        encoding="utf-8",
                    )
                    continue
                run_case(capture, solver, args)
    decisions = render(evidence, allow_synthetic=args.allow_synthetic)
    print(json.dumps(decisions, indent=2))  # noqa: T201 - CLI output
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
