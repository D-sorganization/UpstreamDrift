"""Manifest-first swing-family generation and immutable registration (#17888)."""

from __future__ import annotations

import argparse
import math
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

from pydantic import Field

from src.shared.python.motion_matching.jobs.io_atomic import atomic_write_json
from src.shared.python.swing_comparison.swing_family import (
    RetimingMode,
    SwingFamilySpec,
    SwingLibraryRecord,
)
from src.shared.python.swing_comparison.variation import Identifier, _Record


class FamilyCase(_Record):
    """One independently identified request with no supplied measurements."""

    record_id: Identifier
    requested_params: SwingFamilySpec
    shaft_model_id: Identifier
    unretimed_ref_id: Identifier
    retiming_mode: RetimingMode = "uniform"


class FamilyPlan(_Record):
    """Ordered requests for a single version of the operator pipeline."""

    operator_pipeline_version: Identifier
    cases: tuple[FamilyCase, ...] = Field(min_length=1)

    def pending(self) -> list[SwingLibraryRecord]:
        """Reject duplicate IDs and prepare a full, unrun manifest."""
        if len({c.record_id for c in self.cases}) != len(self.cases):
            raise ValueError("Duplicate record ID")
        digest = self.content_sha256()
        return [
            SwingLibraryRecord(
                **case.model_dump(),
                schema_version="1.0",
                operator_pipeline_version=self.operator_pipeline_version,
                execution_status="not_run",
                validity_badge="unverified",
                limiting_constraint=None,
                achieved_params=None,
                achieved_retiming_alpha=None,
                provenance_hash=digest,
            )
            for case in self.cases
        ]


def _failed(row: SwingLibraryRecord, reason: str) -> SwingLibraryRecord:
    return SwingLibraryRecord.model_validate(
        row.model_dump()
        | {
            "execution_status": "solver_failed",
            "validity_badge": "diagnostic_failed",
            "limiting_constraint": reason,
        }
    )


def _solve(
    row: SwingLibraryRecord, worker: Path, timeout_s: float
) -> SwingLibraryRecord:
    try:
        result = subprocess.run(
            [sys.executable, str(worker.resolve())],
            input=row.to_canonical_json().encode(),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=timeout_s,
            check=True,
        )
    except subprocess.TimeoutExpired:
        return _failed(row, "timeout")
    except subprocess.CalledProcessError:
        return _failed(row, "solver_exit")
    try:
        solved = SwingLibraryRecord.model_validate_json(result.stdout)
    except ValueError:
        return _failed(row, "invalid_result")
    identity = {*FamilyCase.model_fields, "operator_pipeline_version"}
    if (
        solved.model_dump(include=identity) != row.model_dump(include=identity)
        or solved.validity_badge == "verified"
    ):
        return _failed(row, "invalid_result")
    if solved.execution_status == "completed":
        target = row.requested_params.target_chs_mph
        speed = (
            solved.achieved_params.achieved_chs_mph if solved.achieved_params else None
        )
        if speed is None or (target is not None and abs(speed - target) > 0.1):
            return _failed(row, "delivery_speed")
    return solved


def _register(path: Path, rows: list[SwingLibraryRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS swings (record_id TEXT PRIMARY KEY, payload TEXT NOT NULL)"
        )
        for row in rows:
            key, payload = row.record_id, row.to_canonical_json()
            db.execute(
                "INSERT INTO swings VALUES (?, ?) ON CONFLICT(record_id) DO NOTHING",
                (key, payload),
            )
            saved = db.execute(
                "SELECT payload FROM swings WHERE record_id=?", (key,)
            ).fetchone()
            if saved != (payload,):
                raise ValueError("Conflicting Swing Library record ID")


def generate(
    plan: FamilyPlan,
    out: Path,
    *,
    solver: Path | None = None,
    timeout_s: float = 300,
    library: Path | None = None,
) -> list[SwingLibraryRecord]:
    """Publish the full plan first, then each outcome by atomic replacement.

    Require a fresh output directory and a finite per-case timeout. Register
    all final records in one transaction if a library path was supplied.
    """
    if not isinstance(plan, FamilyPlan) or not isinstance(out, Path):
        raise TypeError("Expected a family plan and output path")
    if isinstance(timeout_s, bool) or not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("Timeout must be finite and positive")
    if solver is not None and not solver.is_file():
        raise ValueError("Missing solver script")
    rows = FamilyPlan.model_validate(plan.model_dump()).pending()
    out.mkdir(parents=True, exist_ok=False)

    def publish() -> None:
        atomic_write_json(
            out / "manifest.json",
            {
                "schema_version": "1.0",
                "plan_hash": plan.content_sha256(),
                "records": [row.model_dump(mode="json") for row in rows],
            },
        )

    publish()
    if solver is not None:
        for index, pending in enumerate(rows):
            rows[index] = _solve(pending, solver, timeout_s)
            publish()
    if library is not None:
        _register(library, rows)
    return rows


def main(argv: list[str]) -> int:
    """Return 0 for completion, 1 for failures, 2 for pending or 64 for bad input/I/O."""
    parser = argparse.ArgumentParser(
        prog="ud swing-family generate", description=__doc__
    )
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("swing-family"))
    parser.add_argument(
        "--solver", type=Path, help="Trusted Python adapter. Omit to plan only."
    )
    parser.add_argument("--timeout-s", type=float, default=300)
    parser.add_argument("--register", action="store_true")
    parser.add_argument("--library", type=Path)
    try:
        args = parser.parse_args(argv)
        if args.library and not args.register:
            parser.error("--library requires --register")
        plan = FamilyPlan.model_validate_json(args.spec.read_bytes())
        path = args.library or args.out.parent / "swing-library.sqlite3"
        rows = generate(
            plan,
            args.out,
            solver=args.solver,
            timeout_s=args.timeout_s,
            library=path if args.register else None,
        )
    except SystemExit as exc:
        return 64 if exc.code else 0
    except (ValueError, OSError, sqlite3.Error) as exc:
        sys.stderr.write(f"Cannot generate swing family: {exc}\n")
        return 64
    sys.stdout.write(f"{args.out / 'manifest.json'}\n")
    if any(r.validity_badge == "diagnostic_failed" for r in rows):
        return 1
    return 2 if any(r.execution_status == "not_run" for r in rows) else 0
