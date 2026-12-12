#!/usr/bin/env python3
"""Shadow workflow-consolidation parity check (issue #16552).

Compares a shadow consolidated workflow with its predecessors: every declared
check must still run in both, and no predecessor may be deleted. The pilot is
non-gating; see ``shadow-workflow-consolidation.yml``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

SCHEMA_VERSION = "workflow-consolidation-pilot/1.0.0"
SHADOW_ONLY_DELETION_POLICY = "shadow_only_no_deletion"
WORKFLOW_DIR = Path(".github") / "workflows"


def load_manifest(path: Path) -> dict[str, Any]:
    """Load the pilot manifest; reject any deletion-quota policy."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("manifest must be a JSON object")
    policy = data.get("deletion_policy")
    if policy != SHADOW_ONLY_DELETION_POLICY:
        raise ValueError(
            f"deletion_policy must be {SHADOW_ONLY_DELETION_POLICY!r}, "
            f"got {policy!r}; the pilot never trades checks for a deletion quota"
        )
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"unsupported schema_version {data.get('schema_version')!r}")
    if not isinstance(data.get("predecessors"), list) or not data["predecessors"]:
        raise ValueError("predecessors must be a non-empty list")
    return data


def workflow_run_text(path: Path) -> str:
    """Return every ``steps[*].run`` command in a workflow, joined by newlines."""
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict) or not isinstance(data.get("jobs"), dict):
        raise ValueError(f"{path}: workflow root and jobs must be mappings")
    chunks: list[str] = []
    for job in data["jobs"].values():
        if not isinstance(job, dict):
            continue
        for step in job.get("steps") or []:
            if isinstance(step, dict) and isinstance(step.get("run"), str):
                chunks.append(step["run"])
    return "\n".join(chunks)


def evaluate_manifest(repo_root: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    """Report per-check parity and predecessor retention (never deletes)."""
    workflow_dir = repo_root / WORKFLOW_DIR
    consolidated = str(manifest["consolidated_workflow"])
    consolidated_path = workflow_dir / consolidated
    if not consolidated_path.is_file():
        raise FileNotFoundError(
            f"consolidated workflow does not exist: {consolidated_path}"
        )
    consolidated_text = workflow_run_text(consolidated_path)
    checks: list[dict[str, Any]] = []
    for predecessor in manifest["predecessors"]:
        if not isinstance(predecessor, dict):
            raise ValueError("each predecessors entry must be an object")
        workflow = str(predecessor.get("workflow", ""))
        path = workflow_dir / workflow
        retained = path.is_file()
        text = workflow_run_text(path) if retained else ""
        for check in predecessor.get("checks") or []:
            if not isinstance(check, dict):
                raise ValueError(f"{workflow}: each check must be an object")
            evidence = str(check.get("evidence", ""))
            checks.append(
                {
                    "id": str(check.get("id", "<unnamed>")),
                    "predecessor": workflow,
                    "evidence": evidence,
                    "predecessor_retained": retained,
                    "present_in_predecessor": retained
                    and bool(evidence)
                    and evidence in text,
                    "present_in_consolidated": bool(evidence)
                    and evidence in consolidated_text,
                }
            )
    return {
        "schema_version": SCHEMA_VERSION,
        "deletion_policy": manifest["deletion_policy"],
        "shadow_only": True,
        "consolidated_workflow": consolidated,
        "parity_ok": all(
            check["present_in_predecessor"] and check["present_in_consolidated"]
            for check in checks
        ),
        "predecessors_retained": all(check["predecessor_retained"] for check in checks),
        "checks": checks,
    }


def main(argv: list[str] | None = None) -> int:
    """Run the comparison and optionally write the JSON report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("scripts/config/workflow_consolidation_pilot.json"),
    )
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args(argv)

    report = evaluate_manifest(args.repo_root, load_manifest(args.manifest))
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"parity_ok={report['parity_ok']} "
        f"predecessors_retained={report['predecessors_retained']} "
        f"shadow={report['consolidated_workflow']}"
    )
    return 0 if report["parity_ok"] and report["predecessors_retained"] else 1


if __name__ == "__main__":
    sys.exit(main())
