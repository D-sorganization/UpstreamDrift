"""Shared render-request schema (#18327 first slice): one versioned document
the command line and the later GUI both save and reload.

The preset field refers to the names in ``scripts/showcase_render/presets.json``
(PR #18301); this module must not duplicate that file's definitions. Feature
ids are opaque strings owned by the registry in #18326.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.shared.python.reporting.render_request import (
    RenderRequest,
    RenderRequestError,
    load,
    load_preset_names,
    main,
    save,
)

pytestmark = pytest.mark.unit

# Names owned by PR #18301's presets.json; mirrored here only as test data.
KNOWN_PRESETS = {"legacy", "studio", "dressed", "mannequin"}


def valid_doc() -> dict:
    return {
        "schema_version": 1,
        "source": "capture-001",
        "feature_ids": ["swing_chart", "side_video"],
        "preset": "studio",
        "profile": "full",
        "camera_view": "side",
        "playback_speed": 1.0,
        "resolution": [1920, 1080],
        "lighting": "studio",
        "environment": "range",
        "avatar": "avatar",
        "attire": "mannequin",
    }


def test_round_trip_save_and_reload(tmp_path: Path) -> None:
    request = RenderRequest.from_dict(valid_doc(), known_presets=KNOWN_PRESETS)
    path = tmp_path / "request.json"
    save(request, path)
    loaded = load(path, known_presets=KNOWN_PRESETS)
    assert loaded == request
    assert loaded.feature_ids == ("swing_chart", "side_video")
    assert loaded.resolution == (1920, 1080)
    assert loaded.preset == "studio"
    assert loaded.attire == "mannequin"
    assert loaded.lighting == "studio"


def test_to_dict_is_json_and_independent() -> None:
    request = RenderRequest.from_dict(valid_doc())
    doc = request.to_dict()
    assert json.loads(json.dumps(doc, allow_nan=False)) == doc
    doc["feature_ids"].append("mutated")
    assert "mutated" not in request.feature_ids


def test_defaults_fill_optional_fields() -> None:
    doc = valid_doc()
    for field in (
        "preset",
        "camera_view",
        "playback_speed",
        "resolution",
        "lighting",
        "environment",
        "avatar",
        "attire",
    ):
        del doc[field]
    request = RenderRequest.from_dict(doc)
    assert request.preset is None
    assert request.camera_view == "side"
    assert request.playback_speed == 1.0
    assert request.resolution == (1280, 720)
    assert request.lighting is None
    assert request.environment is None
    assert request.avatar is None
    assert request.attire is None


def test_load_preset_names_reads_pr18301_file(tmp_path: Path) -> None:
    path = tmp_path / "presets.json"
    path.write_text(
        json.dumps(
            {"default": "legacy", "presets": {name: {} for name in KNOWN_PRESETS}}
        ),
        encoding="utf-8",
    )
    assert load_preset_names(path) == frozenset(KNOWN_PRESETS)


@pytest.mark.parametrize("known", [None, "legacy", {"a": 1, "weeks": 2}])
def test_load_preset_names_rejects_malformed(known: object) -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "presets.json"
        path.write_text(json.dumps(known), encoding="utf-8")
        with pytest.raises(RenderRequestError):
            load_preset_names(path)


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda d: d.pop("schema_version"), "schema_version"),
        (lambda d: d.update(schema_version=2), "schema_version"),
        (lambda d: d.update(schema_version=True), "schema_version"),
        (lambda d: d.update(schema_version="1"), "schema_version"),
        (lambda d: d.pop("source"), "source"),
        (lambda d: d.update(source=""), "source"),
        (lambda d: d.update(source=7), "source"),
        (lambda d: d.update(feature_ids=[]), "feature_ids"),
        (lambda d: d.update(feature_ids=["a", "a"]), "duplicate"),
        (lambda d: d.update(feature_ids=[""]), "feature_ids"),
        (lambda d: d.update(feature_ids=["Bad Id"]), "feature_ids"),
        (lambda d: d.update(feature_ids=[1]), "feature_ids"),
        (lambda d: d.update(feature_ids="swing_chart"), "feature_ids"),
        (lambda d: d.update(profile="medium"), "profile"),
        (lambda d: d.update(profile=1), "profile"),
        (lambda d: d.update(playback_speed=0), "playback_speed"),
        (lambda d: d.update(playback_speed=-1.0), "playback_speed"),
        (lambda d: d.update(playback_speed=True), "playback_speed"),
        (lambda d: d.update(playback_speed=float("nan")), "playback_speed"),
        (lambda d: d.update(playback_speed=float("inf")), "playback_speed"),
        (lambda d: d.update(resolution=[1920]), "resolution"),
        (lambda d: d.update(resolution=[1920, 1080, 3]), "resolution"),
        (lambda d: d.update(resolution=[0, 1080]), "resolution"),
        (lambda d: d.update(resolution=[1920.5, 1080]), "resolution"),
        (lambda d: d.update(resolution=[True, 1080]), "resolution"),
        (lambda d: d.update(resolution="1920x1080"), "resolution"),
        (lambda d: d.update(camera_view=""), "camera_view"),
        (lambda d: d.update(preset=""), "preset"),
        (lambda d: d.update(preset=3), "preset"),
        (lambda d: d.update(lighting=3), "lighting"),
        (lambda d: d.update(environment=""), "environment"),
        (lambda d: d.update(avatar=["x"]), "avatar"),
        (lambda d: d.update(attire=3), "attire"),
        (lambda d: d.update(attire=""), "attire"),
        (lambda d: d.update(unknown_field=1), "unknown"),
    ],
)
def test_invalid_documents_are_rejected(mutate, match) -> None:  # type: ignore[no-untyped-def]
    doc = valid_doc()
    mutate(doc)
    with pytest.raises(RenderRequestError, match=match):
        RenderRequest.from_dict(doc)


def test_unknown_preset_rejected_when_catalog_supplied() -> None:
    doc = valid_doc()
    doc["preset"] = "nope"
    with pytest.raises(RenderRequestError, match="preset"):
        RenderRequest.from_dict(doc, known_presets=KNOWN_PRESETS)
    # Without a catalog the schema stays usable before PR #18301 merges.
    assert RenderRequest.from_dict(doc).preset == "nope"


def test_unknown_feature_rejected_when_registry_ids_supplied() -> None:
    doc = valid_doc()
    with pytest.raises(RenderRequestError, match="feature_ids"):
        RenderRequest.from_dict(doc, known_feature_ids={"swing_chart"})


def test_cyclic_and_non_dict_documents_rejected() -> None:
    doc = valid_doc()
    doc["lighting"] = doc  # cycle through an opaque field
    with pytest.raises(RenderRequestError):
        RenderRequest.from_dict(doc)
    with pytest.raises(RenderRequestError):
        RenderRequest.from_dict(["not", "a", "dict"])  # type: ignore[arg-type]


def test_load_rejects_bad_files(tmp_path: Path) -> None:
    path = tmp_path / "request.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(RenderRequestError):
        load(path)
    path.write_text(
        json.dumps(valid_doc() | {"playback_speed": "NaN"}), encoding="utf-8"
    )
    with pytest.raises(RenderRequestError):
        load(path)


def test_save_refuses_non_finite_speed(tmp_path: Path) -> None:
    request = RenderRequest.from_dict(valid_doc())
    object.__setattr__(request, "playback_speed", float("inf"))
    with pytest.raises(RenderRequestError):
        save(request, tmp_path / "request.json")


def test_cli_validate_accepts_saved_request(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    path = tmp_path / "request.json"
    save(RenderRequest.from_dict(valid_doc(), known_presets=KNOWN_PRESETS), path)
    assert main(["validate", str(path)]) == 0
    assert "preset=studio" in capsys.readouterr().out


def test_direct_construction_obeys_same_contract() -> None:
    request = RenderRequest(
        source="capture-001",
        feature_ids=("swing_chart",),
        profile="fast",
    )
    assert request.feature_ids == ("swing_chart",)
    assert request.playback_speed == 1.0
    assert (
        RenderRequest.from_dict(valid_doc() | {"playback_speed": 2}).playback_speed
        == 2.0
    )
    with pytest.raises(RenderRequestError):
        RenderRequest(source="x", feature_ids=("a", "a"), profile="full")
    with pytest.raises(RenderRequestError):
        RenderRequest(source="x", feature_ids=("a",), profile="full", preset="Bad Id")
    with pytest.raises(RenderRequestError):
        RenderRequest(source="x", feature_ids=("a",), profile="full", schema_version=2)


def test_load_rejects_deeply_nested_file(tmp_path: Path) -> None:
    path = tmp_path / "request.json"
    path.write_text(
        '{"lighting": ' + '{"a":' * 5000 + "1" + "}" * 5000 + "}", encoding="utf-8"
    )
    with pytest.raises(RenderRequestError):
        load(path)


def test_cli_validate_rejects_unknown_feature(
    tmp_path: Path,
    capsys,  # type: ignore[no-untyped-def]
) -> None:
    path = tmp_path / "request.json"
    path.write_text(json.dumps(valid_doc()), encoding="utf-8")
    assert main(["validate", str(path), "--feature-catalog", "swing_chart"]) == 2
    assert "feature_ids" in capsys.readouterr().err


def test_cli_validate_rejects_unknown_preset(
    tmp_path: Path,
    capsys,  # type: ignore[no-untyped-def]
) -> None:
    path = tmp_path / "request.json"
    path.write_text(json.dumps(valid_doc() | {"preset": "nope"}), encoding="utf-8")
    assert main(["validate", str(path), "--preset-catalog", "legacy,studio"]) == 2
    assert "preset" in capsys.readouterr().err


def test_trailing_newline_ids_rejected() -> None:
    doc = valid_doc()
    doc["feature_ids"] = ["a", "a\n"]
    with pytest.raises(RenderRequestError, match="feature_ids"):
        RenderRequest.from_dict(doc)
    doc = valid_doc()
    doc["preset"] = "studio\n"
    with pytest.raises(RenderRequestError, match="preset"):
        RenderRequest.from_dict(doc)
    with pytest.raises(RenderRequestError, match="preset"):
        RenderRequest(source="x", feature_ids=("a",), profile="full", preset="studio\n")


def test_huge_int_speed_rejected_as_render_request_error() -> None:
    doc = valid_doc()
    doc["playback_speed"] = 10**400
    with pytest.raises(RenderRequestError, match="playback_speed"):
        RenderRequest.from_dict(doc)
    with pytest.raises(RenderRequestError, match="playback_speed"):
        RenderRequest(
            source="x",
            feature_ids=("a",),
            profile="full",
            playback_speed=10**400,  # type: ignore[arg-type]
        )


def test_non_string_keys_rejected() -> None:
    doc = valid_doc()
    doc[1] = 2  # type: ignore[index]
    with pytest.raises(RenderRequestError, match=r"\$"):
        RenderRequest.from_dict(doc)


def test_lone_surrogate_source_rejected() -> None:
    doc = valid_doc()
    doc["source"] = "\ud800"
    with pytest.raises(RenderRequestError, match="source"):
        RenderRequest.from_dict(doc)


def test_load_rejects_non_utf8_and_huge_int_files(tmp_path: Path) -> None:
    path = tmp_path / "request.json"
    path.write_bytes(b"\xff\xfe{}")
    with pytest.raises(RenderRequestError):
        load(path)
    path.write_text(
        '{"schema_version":1,"source":"c","feature_ids":["a"],'
        '"profile":"full","playback_speed":' + "9" * 5000 + "}",
        encoding="utf-8",
    )
    with pytest.raises(RenderRequestError):
        load(path)


def test_load_rejects_duplicate_json_keys(tmp_path: Path) -> None:
    path = tmp_path / "request.json"
    path.write_text(
        '{"schema_version":1,"source":"c","feature_ids":["a"],'
        '"profile":"bogus","profile":"fast"}',
        encoding="utf-8",
    )
    with pytest.raises(RenderRequestError):
        load(path)


def test_load_preset_names_rejects_non_utf8(tmp_path: Path) -> None:
    path = tmp_path / "presets.json"
    path.write_bytes(b"\xff\xfe{}")
    with pytest.raises(RenderRequestError):
        load_preset_names(path)


def test_cli_rejects_empty_catalog_arguments(
    tmp_path: Path,
    capsys,  # type: ignore[no-untyped-def]
) -> None:
    path = tmp_path / "request.json"
    path.write_text(json.dumps(valid_doc() | {"preset": "nope"}), encoding="utf-8")
    assert main(["validate", str(path), "--preset-catalog", ""]) == 2
    assert main(["validate", str(path), "--feature-catalog", ""]) == 2
    capsys.readouterr()


def test_cli_strips_catalog_whitespace(
    tmp_path: Path,
    capsys,  # type: ignore[no-untyped-def]
) -> None:
    path = tmp_path / "request.json"
    path.write_text(json.dumps(valid_doc()), encoding="utf-8")
    assert main(["validate", str(path), "--preset-catalog", "legacy, studio"]) == 0
    capsys.readouterr()


def test_direct_construction_scalars_raise_render_request_error() -> None:
    with pytest.raises(RenderRequestError, match="feature_ids"):
        RenderRequest(source="x", feature_ids=5, profile="full")  # type: ignore[arg-type]
    with pytest.raises(RenderRequestError, match="feature_ids"):
        RenderRequest(source="x", feature_ids=None, profile="full")  # type: ignore[arg-type]
    with pytest.raises(RenderRequestError, match="resolution"):
        RenderRequest(source="x", feature_ids=("a",), profile="full", resolution=5)  # type: ignore[arg-type]
    with pytest.raises(RenderRequestError, match="resolution"):
        RenderRequest(source="x", feature_ids=("a",), profile="full", resolution=None)  # type: ignore[arg-type]


class _Cp1252Stream:
    encoding = "cp1252"

    def __init__(self) -> None:
        self.chunks: list[str] = []

    def write(self, text: str) -> int:
        text.encode("cp1252")  # strict: raises like a cp1252 TextIOWrapper
        self.chunks.append(text)
        return len(text)


def test_cli_validate_survives_cp1252_stdout(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    path = tmp_path / "request.json"
    path.write_text(
        json.dumps(valid_doc() | {"source": "\u7403.c3d"}), encoding="utf-8"
    )
    stream = _Cp1252Stream()
    monkeypatch.setattr("sys.stdout", stream)
    assert main(["validate", str(path)]) == 0
    out = "".join(stream.chunks)
    assert "preset=studio" in out
    out.encode("cp1252")  # whatever was written is encodable


def test_cli_validate_survives_cp1252_stderr(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    path = tmp_path / "request.json"
    path.write_text(
        json.dumps(valid_doc() | {"preset": "\u7403"}, ensure_ascii=False),
        encoding="utf-8",
    )
    stream = _Cp1252Stream()
    monkeypatch.setattr("sys.stderr", stream)
    assert main(["validate", str(path)]) == 2
    err = "".join(stream.chunks)
    assert "preset" in err
    err.encode("cp1252")


def test_cli_validate_accepts_preset_catalog_file(
    tmp_path: Path,
    capsys,  # type: ignore[no-untyped-def]
) -> None:
    catalog = tmp_path / "presets.json"
    catalog.write_text(
        json.dumps({"presets": {name: {} for name in KNOWN_PRESETS}}),
        encoding="utf-8",
    )
    path = tmp_path / "request.json"
    path.write_text(json.dumps(valid_doc()), encoding="utf-8")
    assert main(["validate", str(path), "--preset-catalog-file", str(catalog)]) == 0
    path.write_text(json.dumps(valid_doc() | {"preset": "nope"}), encoding="utf-8")
    assert main(["validate", str(path), "--preset-catalog-file", str(catalog)]) == 2
    capsys.readouterr()
