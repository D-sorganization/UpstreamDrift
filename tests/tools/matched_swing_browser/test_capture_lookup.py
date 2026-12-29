"""A receipt label or a model identity must never substitute for capture bytes."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from threading import Event

import pytest

from src.shared.python.motion_matching.ledger_schema import LedgerRow
from src.tools.matched_swing_browser.model import MatchedSwingBrowserModel
from src.tools.matched_swing_browser.capture_lookup import (
    LookupCancelled,
    find_capture,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

CLIP = b"raw\x00C3D\r\n"
DIGEST = sha256(CLIP).hexdigest()


@pytest.fixture
def recording(tmp_path: Path) -> Path:
    path = tmp_path / "unrelated.C3D"
    path.write_bytes(CLIP)
    return path


def receipt(root: Path, content: bytes, name: str = "run.json") -> LedgerRow:
    (root / name).write_bytes(content)
    row = MatchedSwingBrowserModel().load_ledger()[0]
    return row.model_copy(
        update={"receipt_path": name, "sha256": sha256(content).hexdigest()}
    )


def test_one_recording_many_runs(recording: Path, tmp_path: Path) -> None:
    rows = [
        receipt(tmp_path, json.dumps({"capture_sha256": value}).encode(), f"{i}.json")
        for i, value in enumerate(
            (DIGEST, sha256(CLIP[:-1]).hexdigest(), DIGEST.upper())
        )
    ]
    rows.append(
        receipt(
            tmp_path,
            json.dumps(
                {"candidate_sha256": DIGEST, "nested": {"capture_sha256": DIGEST}}
            ).encode(),
        )
    )
    result = find_capture(tmp_path, recording, rows, Event())
    assert result.matches == (rows[0], rows[2])
    assert (result.different, result.unspecified, result.unverified) == (1, 1, 0)
    assert str(recording) not in repr(result)


@pytest.mark.parametrize(
    "text",
    [
        b"{",
        b"null",
        b"[]",
        b'{"capture_sha256": 15}',
        b'{"capture_sha256": null}',
        b'{"capture_sha256":"abc"}',
        b'{"unexpected":NaN}',
        b"\xff",
        json.dumps({"capture_sha256": "0" * 64}).encode(),
        ('{"capture_sha256":null,"capture_sha256":"' + DIGEST + '"}').encode(),
        pytest.param(b"[" * 5000 + b"]" * 5000, id="excessive-depth"),
    ],
)
def test_rejects_ambiguous_or_invalid_evidence(
    tmp_path: Path, recording: Path, text: bytes
) -> None:
    result = find_capture(tmp_path, recording, [receipt(tmp_path, text)], Event())
    assert result.unverified == 1 and not result.matches


def test_stale_missing_and_outside_receipts(tmp_path: Path, recording: Path) -> None:
    content = json.dumps({"capture_sha256": DIGEST}).encode()
    root = tmp_path / "checkout"
    root.mkdir()
    stale = receipt(root, content)
    (root / stale.receipt_path).write_bytes(content + b" ")
    missing = stale.model_copy(update={"receipt_path": "missing.json"})
    outside = receipt(root, content, "../outside.json")
    result = find_capture(root, recording, [stale, missing, outside], Event())
    assert result.unverified == 3 and not result.matches


@pytest.mark.parametrize(
    "name,data",
    [
        ("empty.c3d", b""),
        ("other.tsv", CLIP),
        ("stub.c3d", b"version https://git-lfs.github.com/spec/v1\n"),
    ],
)
def test_requires_a_local_recording(tmp_path: Path, name: str, data: bytes) -> None:
    path = tmp_path / name
    path.write_bytes(data)
    with pytest.raises(ValueError):
        find_capture(tmp_path, path, [], Event())


def test_no_partial_answer_on_cancel(recording: Path, tmp_path: Path) -> None:
    stop = Event()
    stop.set()
    with pytest.raises(LookupCancelled):
        find_capture(tmp_path, recording, [], stop)


def test_alternate_or_bulk_receipts(tmp_path: Path, recording: Path) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    content = json.dumps({"capture_sha256": DIGEST}).encode()
    outside = receipt(tmp_path, content)
    (root / outside.receipt_path).symlink_to(tmp_path / outside.receipt_path)
    too_large = receipt(root, content + b" " * 4_194_304, "big.json")
    result = find_capture(root, recording, [outside, too_large], Event())
    assert result.total == result.unverified == 2


def test_lookup_loads_without_qt() -> None:
    code = (
        "import sys; import src.tools.matched_swing_browser.capture_lookup; "
        "sys.exit(any(name.startswith('PyQt6') for name in sys.modules))"
    )
    root = Path(__file__).resolve().parents[3]
    done = subprocess.run([sys.executable, "-c", code], cwd=root, timeout=50)
    assert done.returncode == 0
