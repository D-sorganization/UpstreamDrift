"""Transient trimmed-clip handling for the WP-2 coaching seed (#16390).

A trimmed swing clip may exist only for the duration of one processing call:
it is written to a private temporary directory, handed to the processor, and
deleted afterwards whether or not the processor succeeds. Only a hash receipt
survives, and the processor's output may not point back at the deleted clip.
"""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from src.motion_capture import transient_clip as tc
from src.motion_capture.transient_clip import (
    SETTINGS_PATH,
    TransientClipError,
    TransientClipPolicy,
    load_transient_clip_policy,
    process_transient_clip,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
CLIP = b"\x00\x00\x00\x18ftypmp42 trimmed swing clip"


@pytest.fixture()
def policy() -> TransientClipPolicy:
    return load_transient_clip_policy()


def _suffix(policy: TransientClipPolicy) -> str:
    return min(policy.allowed_suffixes)


def _duration(policy: TransientClipPolicy) -> float:
    return policy.max_duration_s / 2


def _run(policy, processor, data: bytes = CLIP, **overrides):
    kwargs = {
        "suffix": _suffix(policy),
        "duration_s": _duration(policy),
        "policy": policy,
    }
    kwargs.update(overrides)
    return process_transient_clip(data, processor=processor, **kwargs)


def test_processor_sees_the_clip_in_a_private_directory_then_it_is_deleted(
    policy,
) -> None:
    seen: dict[str, object] = {}

    def processor(path: Path) -> dict[str, int]:
        seen["path"] = path
        seen["bytes"] = path.read_bytes()
        seen["mode"] = stat.S_IMODE(path.parent.stat().st_mode)
        return {"frames": 42}

    result = _run(policy, processor)
    clip_path = seen["path"]
    assert isinstance(clip_path, Path)
    assert seen["bytes"] == CLIP
    if os.name == "posix":
        assert seen["mode"] == 0o700
    else:
        # Windows honours no POSIX mode on mkdtemp; privacy there rests on the
        # user-profile ACL of the temp directory, and the directory is always
        # removed before the call returns.
        assert clip_path.parent.name.startswith(policy.temp_prefix)
    assert clip_path.name.endswith(_suffix(policy))
    assert not clip_path.exists()
    assert not clip_path.parent.exists()
    assert result.output == {"frames": 42}


def test_receipt_keeps_only_a_hash_and_no_location(policy) -> None:
    result = _run(policy, lambda path: None)
    receipt = result.receipt
    assert receipt.sha256 == hashlib.sha256(CLIP).hexdigest()
    assert receipt.size_bytes == len(CLIP)
    assert receipt.duration_s == _duration(policy)
    assert receipt.suffix == _suffix(policy)
    assert receipt.retention == "transient_deleted"
    names = {field.name for field in dataclasses.fields(receipt)}
    assert not names & {"path", "filename", "directory"}


def test_clip_is_deleted_when_the_processor_raises(policy) -> None:
    seen: list[Path] = []

    def processor(path: Path) -> None:
        seen.append(path)
        raise RuntimeError("pose model crashed")

    with pytest.raises(RuntimeError, match="pose model crashed"):
        _run(policy, processor)
    assert seen and not seen[0].parent.exists()


def test_cleanup_failure_is_reported_not_swallowed(policy, monkeypatch) -> None:
    seen: list[Path] = []
    monkeypatch.setattr(tc.shutil, "rmtree", lambda *args, **kwargs: None)

    def processor(path: Path) -> None:
        seen.append(path)

    try:
        with pytest.raises(TransientClipError, match="survived cleanup"):
            _run(policy, processor)
    finally:
        monkeypatch.undo()
        if seen:
            tc.shutil.rmtree(seen[0].parent, ignore_errors=True)


@pytest.mark.parametrize(
    "leak",
    [
        lambda path: str(path),
        lambda path: path,
        lambda path: {"video": [str(path.parent)]},
        lambda path: {str(path): 1},
        lambda path: ("ok", {"nested": (path,)}),
    ],
    ids=["str", "path", "nested-dir", "dict-key", "tuple"],
)
def test_output_that_references_the_deleted_clip_is_rejected(policy, leak) -> None:
    seen: list[Path] = []

    def processor(path: Path) -> object:
        seen.append(path)
        return leak(path)

    with pytest.raises(TransientClipError, match="references the transient clip"):
        _run(policy, processor)
    assert not seen[0].parent.exists()


def test_dataclass_output_is_scanned_for_references(policy) -> None:
    @dataclasses.dataclass(frozen=True)
    class Output:
        label: str

    with pytest.raises(TransientClipError, match="references the transient clip"):
        _run(policy, lambda path: Output(label=f"from {path}"))


def test_object_attribute_output_is_scanned_for_references(policy) -> None:
    class Output:
        def __init__(self, location: str) -> None:
            self.location = location

    with pytest.raises(TransientClipError, match="references the transient clip"):
        _run(policy, lambda path: Output(str(path)))


def test_slots_object_output_is_scanned_for_references(policy) -> None:
    class Output:
        __slots__ = ("location",)

        def __init__(self, location: str) -> None:
            self.location = location

    with pytest.raises(TransientClipError, match="references the transient clip"):
        _run(policy, lambda path: Output(str(path)))


@pytest.mark.parametrize(
    "encode",
    [
        lambda text: text.encode(),
        lambda text: bytearray(text.encode()),
        lambda text: memoryview(text.encode()),
    ],
    ids=["bytes", "bytearray", "memoryview"],
)
def test_bytes_output_is_scanned_for_references(policy, encode) -> None:
    with pytest.raises(TransientClipError, match="references the transient clip"):
        _run(policy, lambda path: encode(str(path)))


def test_output_with_swapped_separators_is_rejected(policy) -> None:
    swapped = "/" if os.sep == "\\" else "\\"
    with pytest.raises(TransientClipError, match="references the transient clip"):
        _run(policy, lambda path: str(path).replace(os.sep, swapped))


def test_output_with_uppercased_path_is_rejected(policy) -> None:
    with pytest.raises(TransientClipError, match="references the transient clip"):
        _run(policy, lambda path: str(path).upper())


def test_iterator_output_is_rejected_as_unscannable(policy) -> None:
    def processor(path: Path) -> object:
        yield str(path)

    with pytest.raises(TransientClipError, match="iterator"):
        _run(policy, processor)


def test_cyclic_output_is_rejected_instead_of_recursing(policy) -> None:
    def processor(path: Path) -> object:
        cycle: list[object] = []
        cycle.append(cycle)
        return cycle

    with pytest.raises(TransientClipError, match="cyclic"):
        _run(policy, processor)


@pytest.mark.parametrize(
    ("data", "overrides", "match"),
    [
        (b"", {}, "empty"),
        (CLIP, {"suffix": ".exe"}, "suffix"),
        (CLIP, {"suffix": "/../clip.mp4"}, "suffix"),
        (CLIP, {"duration_s": 0.0}, "duration_s"),
        (CLIP, {"duration_s": float("nan")}, "duration_s"),
        (CLIP, {"duration_s": True}, "duration_s"),
        (bytearray(CLIP), {}, "bytes"),
    ],
    ids=[
        "empty",
        "bad-suffix",
        "traversal",
        "zero-duration",
        "nan",
        "bool",
        "bytearray",
    ],
)
def test_invalid_clip_is_rejected_before_anything_is_written(
    policy, data, overrides, match
) -> None:
    calls: list[Path] = []
    with pytest.raises(TransientClipError, match=match):
        _run(policy, calls.append, data=data, **overrides)
    assert calls == []


def test_suffix_match_is_case_insensitive(policy) -> None:
    result = _run(policy, lambda path: None, suffix=_suffix(policy).upper())
    assert result.receipt.suffix == _suffix(policy)


def test_clip_longer_than_the_trim_window_is_rejected(policy) -> None:
    with pytest.raises(TransientClipError, match="duration_s"):
        _run(policy, lambda path: None, duration_s=policy.max_duration_s * 2)


def test_clip_larger_than_the_byte_cap_is_rejected(policy) -> None:
    small = dataclasses.replace(policy, max_bytes=len(CLIP) - 1)
    with pytest.raises(TransientClipError, match="max_bytes"):
        _run(small, lambda path: None)


@pytest.mark.parametrize(
    "bad_suffix",
    [[".mp4"], None, 42],
    ids=["list-suffix", "none-suffix", "int-suffix"],
)
def test_non_string_suffix_is_rejected_with_policy_error(policy, bad_suffix) -> None:
    with pytest.raises(TransientClipError, match="suffix"):
        _run(policy, lambda path: None, suffix=bad_suffix)


@pytest.mark.parametrize(
    "overrides",
    [
        {"allowed_suffixes": frozenset({123})},
        {"allowed_suffixes": ".mp4"},
        {"temp_prefix": 123},
    ],
    ids=["int-suffix-entry", "string-suffixes", "int-prefix"],
)
def test_policy_rejects_non_string_shapes(overrides) -> None:
    fields: dict[str, Any] = {
        "max_duration_s": 1.0,
        "max_bytes": 10,
        "allowed_suffixes": frozenset({".mp4"}),
        "temp_prefix": "udclip_",
    }
    fields.update(overrides)
    with pytest.raises(TransientClipError):
        TransientClipPolicy(**fields)


def test_non_callable_processor_is_rejected(policy) -> None:
    with pytest.raises(TransientClipError, match="processor"):
        _run(policy, "not callable")


def test_forged_policy_object_is_rejected_before_anything_is_written(
    policy,
) -> None:
    class ForgedPolicy:
        max_duration_s = 1e9
        max_bytes = 1e9
        allowed_suffixes = frozenset({".exe"})
        temp_prefix = "../bad"

    calls: list[Path] = []
    forged: Any = ForgedPolicy()
    with pytest.raises(TransientClipError, match="policy"):
        process_transient_clip(
            CLIP,
            suffix=_suffix(policy),
            duration_s=_duration(policy),
            processor=calls.append,
            policy=forged,
        )
    assert calls == []


@pytest.mark.parametrize(
    "overrides",
    [
        {"sha256": "bad"},
        {"sha256": "A" * 64},
        {"size_bytes": -1},
        {"size_bytes": True},
        {"duration_s": float("nan")},
        {"duration_s": float("inf")},
        {"duration_s": 0.0},
        {"duration_s": True},
        {"suffix": ".EXE"},
        {"suffix": "mp4"},
        {"suffix": ".mp4\\evil"},
        {"suffix": "..mp4"},
        {"retention": "kept"},
    ],
    ids=[
        "short-hash",
        "upper-hash",
        "negative-size",
        "bool-size",
        "nan-duration",
        "inf-duration",
        "zero-duration",
        "bool-duration",
        "upper-suffix",
        "dotless-suffix",
        "suffix-backslash",
        "suffix-traversal",
        "retention",
    ],
)
def test_receipt_rejects_forged_or_invalid_fields(overrides) -> None:
    fields: dict[str, Any] = {
        "sha256": hashlib.sha256(CLIP).hexdigest(),
        "size_bytes": len(CLIP),
        "duration_s": 1.0,
        "suffix": ".mp4",
        "retention": "transient_deleted",
    }
    fields.update(overrides)
    with pytest.raises(TransientClipError):
        tc.TransientClipReceipt(**fields)


def test_receipt_accepts_a_well_formed_record() -> None:
    receipt = tc.TransientClipReceipt(
        sha256=hashlib.sha256(CLIP).hexdigest(),
        size_bytes=len(CLIP),
        duration_s=1.0,
        suffix=".mp4",
    )
    assert receipt.retention == "transient_deleted"


@pytest.mark.parametrize(
    "overrides",
    [
        {"duration_s": 10**400},
        {"duration_s": float("inf")},
        {"duration_s": float("-inf")},
        {"duration_s": -1.0},
    ],
    ids=["huge-int", "inf", "neg-inf", "negative"],
)
def test_clip_duration_overflow_raises_contract_error(policy, overrides) -> None:
    calls: list[Path] = []
    with pytest.raises(TransientClipError, match="duration_s"):
        _run(policy, calls.append, **overrides)
    assert calls == []


@pytest.mark.parametrize(
    ("field", "value"),
    [("max_duration_s", 10**400), ("max_bytes", 10**400)],
    ids=["duration", "bytes"],
)
def test_policy_overflow_raises_contract_error(field, value) -> None:
    fields: dict[str, Any] = {
        "max_duration_s": 1.0,
        "max_bytes": 10,
        "allowed_suffixes": frozenset({".mp4"}),
        "temp_prefix": "udclip_",
    }
    fields[field] = value
    with pytest.raises(TransientClipError):
        TransientClipPolicy(**fields)


def test_settings_with_a_400_digit_integer_are_rejected(tmp_path) -> None:
    raw = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    text = path.read_text(encoding="utf-8").replace(
        '"max_duration_s": 2.0', '"max_duration_s": ' + "9" * 400
    )
    path.write_text(text, encoding="utf-8")
    with pytest.raises(TransientClipError):
        load_transient_clip_policy(path)


def test_settings_file_loads_a_positive_policy(policy) -> None:
    assert policy.max_duration_s > 0
    assert policy.max_bytes > 0
    assert policy.allowed_suffixes
    assert all(s.startswith(".") and s == s.lower() for s in policy.allowed_suffixes)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda s: s.pop("max_duration_s"),
        lambda s: s.__setitem__("max_duration_s", -1.0),
        lambda s: s.__setitem__("max_bytes", 0),
        lambda s: s.__setitem__("max_bytes", 1.5),
        lambda s: s.__setitem__("allowed_suffixes", []),
        lambda s: s.__setitem__("allowed_suffixes", ["mp4"]),
        lambda s: s.__setitem__("temp_prefix", "../escape_"),
        lambda s: s.__setitem__("temp_prefix", ""),
        lambda s: s.__setitem__("allowed_suffixes", [".mp4\\evil"]),
        lambda s: s.__setitem__("allowed_suffixes", ["..mp4"]),
        lambda s: s.__setitem__("temp_prefix", 123),
    ],
    ids=[
        "missing",
        "negative-duration",
        "zero-bytes",
        "float-bytes",
        "no-suffixes",
        "dotless-suffix",
        "prefix-sep",
        "empty-prefix",
        "suffix-backslash",
        "suffix-traversal",
        "prefix-nonstring",
    ],
)
def test_malformed_settings_are_rejected(tmp_path, mutate) -> None:
    raw = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    mutate(raw)
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(TransientClipError):
        load_transient_clip_policy(path)


def test_contracts_still_fail_closed_under_python_optimize() -> None:
    code = (
        "from src.motion_capture.transient_clip import TransientClipError, "
        "process_transient_clip\n"
        "try:\n"
        "    process_transient_clip(b'', suffix='.mp4', duration_s=1.0, processor=print)\n"
        "except TransientClipError:\n"
        "    raise SystemExit(0)\n"
        "raise SystemExit(1)\n"
    )
    result = subprocess.run(
        [sys.executable, "-O", "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_module_has_no_bare_assert() -> None:
    tree = ast.parse(Path(tc.__file__).read_text(encoding="utf-8"))
    assert not [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
