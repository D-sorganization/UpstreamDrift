"""Exercise showcase discovery without installed scientific packages or Tools."""

from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.unit
@pytest.mark.parametrize(
    ("args", "code", "expected"),
    [
        (["--help"], 0, "--only"),
        (["--list"], 0, "intersegment-forces"),
        (["--input", "absent.npz", "--out", "out"], 2, "input file not found"),
    ],
)
def test_clean_checkout(
    args: list[str], code: int, expected: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PYTHONWARNINGS", "invalid-warning-action")
    result = subprocess.run(
        [sys.executable, "-E", "-S", "-m", "scripts.kinetics_showcase", *args],
        cwd=Path(__file__).resolve().parents[3],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == code, result.stderr
    assert expected in result.stdout + result.stderr
    assert "Traceback" not in result.stderr
    assert "Invalid -W option" not in result.stderr
