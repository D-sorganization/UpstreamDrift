"""``ud-sim predict study``: rules changed between two seals of one study (#17187).

Every number here is generated and its measured provenance is FORGED, see
``test_predict_study_command.py``, whose files and fixtures are reused.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.prediction_validation.preregistration import (
    PreRegistration,
    signed_document,
)
from src.shared.python.prediction_validation.sealing import UNBLINDING_LOG_NAME
from src.sim_run.cli import main
from src.sim_run.predict_study_command import REPORT_FILE, SCORECARD_FILE
from tests.unit.prediction_validation.paired_study_fixtures import (
    forged_study,
    plan_for,
    rules,
)
from tests.unit.sim_run import test_predict_study_command as base

pytestmark = pytest.mark.unit

Files = base.Files
# The fixtures of that module, under the names pytest looks for.
_software_rung = base._cached_software_rung
_ledger = base._forged_plant_ledger
_log_handlers = base._no_noise_from_dead_log_handlers


def _with_ceiling(root: Path, share: float) -> Files:
    """Return study files whose back spin ceiling is a share of the usual one."""
    body = rules().to_dict()
    body["paired_study"]["max_noise_sd"]["back_spin"] *= share
    body["sign_off"] = dict.fromkeys(("signed_by", "signed_on", "pinned_digest")) | {
        "status": "draft"
    }
    document = PreRegistration.from_dict(
        signed_document(body, signed_by="Rowan Achterberg", signed_on="2026-12-24")
    )
    plan = plan_for(document)
    study = forged_study(root / "unused", document=document, plan=plan)
    return base._files(root, study)


def _verify(files: Files, document: dict[str, Any]) -> int:
    path = files.out / SCORECARD_FILE
    path.write_text(json.dumps(document), encoding="utf-8")
    return main(base._verify_args(files))


def test_a_seal_that_shows_the_noise_and_fails_is_remembered(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    first = _with_ceiling(tmp_path / "first", 0.2)
    second = replace(_with_ceiling(tmp_path / "second", 1.0), seal=first.seal)
    conditions = json.loads(first.conditions.read_text("utf-8"))
    del conditions["long"]["static_loft_rad"]
    first.conditions.write_text(json.dumps(conditions), encoding="utf-8")
    assert main(first.seal_args()) == 2
    assert [path.name for path in first.seal.iterdir()] == [UNBLINDING_LOG_NAME]
    capsys.readouterr()
    # Nothing was sealed, so the second seal replaces nothing.
    assert main(second.seal_args()) == 0
    assert "of back spin was raised from" in capsys.readouterr().out
    assert main(second.score_args()) == 0
    stored = json.loads((second.out / SCORECARD_FILE).read_text("utf-8"))
    kinds = [change["kind"] for change in stored["rule_changes"]]
    assert kinds == ["document_changed", "ceiling_raised"]


def test_a_ceiling_raised_between_two_seals_reaches_report_and_verify(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    first = _with_ceiling(tmp_path / "first", 0.2)
    second = replace(_with_ceiling(tmp_path / "second", 1.0), seal=first.seal)
    assert main(first.seal_args()) == 0
    capsys.readouterr()
    assert main(second.seal_args("--force")) == 0
    sentence = "The noise ceiling of back spin was raised from"
    assert sentence in capsys.readouterr().out
    assert main(second.score_args()) == 0
    assert sentence in (second.out / REPORT_FILE).read_text("utf-8")

    stored = json.loads((second.out / SCORECARD_FILE).read_text("utf-8"))
    kinds = [change["kind"] for change in stored["rule_changes"]]
    assert kinds == ["document_changed", "ceiling_raised"]
    capsys.readouterr()
    assert _verify(second, stored) == 0
    # Emptied by hand, the field differs from what the files give.
    assert _verify(second, stored | {"rule_changes": []}) == 1
    assert "DIFFERENT" in (out := capsys.readouterr().out) and "rule_changes" in out
    # Without the field the file is no scorecard.
    del stored["rule_changes"]
    assert _verify(second, stored) == 2
    assert "rule_changes" in capsys.readouterr().err
