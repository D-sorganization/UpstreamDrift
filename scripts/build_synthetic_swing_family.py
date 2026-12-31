#!/usr/bin/env python3
"""Write synthetic flexible baselines and the eight-case family plan (#17860).

The plan covers driver and 7-iron at baseline, 125 mph and arc +/-12 %. The
motions are hand-made fixtures, not captures of a golfer.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.shared.python.swing_comparison.family_batch import FamilyPlan  # noqa: E402
from src.shared.python.swing_comparison.flexible_baseline import (  # noqa: E402
    CLUB_KEYS,
)
from src.shared.python.swing_comparison.operator_pipeline import (  # noqa: E402
    OPERATOR_PIPELINE_VERSION,
)
from src.shared.python.swing_comparison.synthetic_baseline import (  # noqa: E402
    synthetic_baseline,
)

SPECS = ROOT / "tests/fixtures/club_face"
VARIANTS: dict[str, dict[str, float]] = {
    "base": {},
    "125mph": {"target_chs_mph": 125.0},
    "longer": {"arc_length_scale": 1.12},
    "shorter": {"arc_length_scale": 0.88},
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    cases = []
    for club, key in CLUB_KEYS.items():
        document = json.loads((SPECS / f"spec_{key}.json").read_bytes())
        baseline = synthetic_baseline(club, document)
        baseline.save(out / f"{baseline.baseline_id}.npz")
        cases += [
            {
                "record_id": f"{club}-{name}",
                "requested_params": {"club": club} | axes,
                "shaft_model_id": baseline.shaft_model_id,
                "unretimed_ref_id": baseline.baseline_id,
            }
            for name, axes in VARIANTS.items()
        ]
    plan = json.dumps(
        {"operator_pipeline_version": OPERATOR_PIPELINE_VERSION, "cases": cases},
        indent=2,
    )
    FamilyPlan.model_validate_json(plan)
    (out / "family.json").write_text(plan + "\n", encoding="utf-8")
    sys.stdout.write(f"{out / 'family.json'}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
