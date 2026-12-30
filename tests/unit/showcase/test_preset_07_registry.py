"""Failing-first TDD & DbC tests for WP3 canonical preset 07 registration (#18011)."""

from __future__ import annotations

import ast
import copy
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.showcase.preset_07_registry import (
    CANONICAL_PLATE_ID,
    CANONICAL_PRESET_07_ID,
    CANONICAL_PRESET_07_OUTPUT,
    MAX_PAYLOAD_DEPTH,
    BenchmarkRecord,
    CanonicalPresetSpec,
    PresetRegistry,
    PresetRegistryError,
    build_regenerator_dry_run_plan,
    compute_manifest_id,
    load_preset_file,
    parse_preset_spec,
    record_sec_per_frame_benchmark,
)

pytestmark = pytest.mark.unit

PRESET_07_JSON = Path("render/presets/preset_07_tension_compression.json")
MODULE_PATH = Path("src/shared/python/showcase/preset_07_registry.py")


def _valid_preset_07_payload() -> dict[str, Any]:
    return {
        "schema_version": "showcase-preset/1",
        "preset_id": CANONICAL_PRESET_07_ID,
        "preset_index": 7,
        "output_relpath": CANONICAL_PRESET_07_OUTPUT,
        "plate_id": CANONICAL_PLATE_ID,
        "width": 1920,
        "height": 1080,
        "fps": 60.0,
        "signed_load_legend": {
            "tension_sign": "+",
            "compression_sign": "-",
            "tension_label": "Tension (+)",
            "compression_label": "Compression (-)",
            "tension_color_hex": "#D93829",
            "compression_color_hex": "#1F6FEB",
            "unit_label": "N",
        },
    }


def test_preset_07_json_loads_with_deterministic_manifest_id() -> None:
    spec_from_file = load_preset_file(PRESET_07_JSON)
    payload_a = _valid_preset_07_payload()
    payload_b = dict(reversed(list(payload_a.items())))
    spec_a = parse_preset_spec(payload_a)
    spec_b = parse_preset_spec(payload_b)

    assert spec_from_file.preset_id == CANONICAL_PRESET_07_ID
    assert spec_from_file.output_relpath == "07_Tension_and_Compression_Shading.mp4"
    assert spec_from_file.plate_id == "parkland_fairway"
    assert spec_from_file.signed_load_legend.tension_sign == "+"
    assert spec_from_file.signed_load_legend.compression_sign == "-"
    assert len(spec_a.manifest_id) == 64
    assert spec_a.manifest_id == spec_b.manifest_id == compute_manifest_id(payload_a)
    assert spec_from_file.manifest_id == spec_a.manifest_id


def test_registry_refuses_duplicate_preset_id() -> None:
    registry = PresetRegistry()
    spec = parse_preset_spec(_valid_preset_07_payload())
    registry.register(spec)

    with pytest.raises(PresetRegistryError) as exc_info:
        registry.register(spec)
    assert exc_info.value.code == "DUPLICATE_PRESET_ID"
    assert registry.list_presets() == (spec,)


def test_regenerator_dry_run_wiring_plate_reuse_and_benchmark() -> None:
    registry = PresetRegistry()
    spec = registry.register(parse_preset_spec(_valid_preset_07_payload()))
    bench = record_sec_per_frame_benchmark(
        spec.preset_id,
        0.42,
        previous_preset_id="preset_06_baseline",
        previous_sec_per_frame=0.35,
    )
    plan = build_regenerator_dry_run_plan(registry, spec.preset_id, benchmark=bench)

    assert plan.preset_id == CANONICAL_PRESET_07_ID
    assert plan.manifest_id == spec.manifest_id
    assert plan.plate_id == "parkland_fairway"
    assert plan.reuses_parkland_fairway_plate is True
    assert plan.resolution == (1920, 1080)
    assert plan.benchmark is bench
    assert bench.delta_sec_per_frame == pytest.approx(0.07, rel=1e-9)
    assert bench.ratio_vs_previous == pytest.approx(1.2, rel=1e-9)


def test_forged_spec_and_benchmark_records_rejected() -> None:
    registry = PresetRegistry()
    spec = parse_preset_spec(_valid_preset_07_payload())
    forged_spec = CanonicalPresetSpec(
        schema_version=spec.schema_version,
        preset_id=spec.preset_id,
        preset_index=spec.preset_index,
        output_relpath=spec.output_relpath,
        plate_id=spec.plate_id,
        width=spec.width,
        height=spec.height,
        fps=spec.fps,
        signed_load_legend=spec.signed_load_legend,
        manifest_id="0" * 64,
    )
    with pytest.raises(PresetRegistryError) as spec_exc:
        registry.register(forged_spec)
    assert spec_exc.value.code == "FORGED_RECORD"

    registry.register(spec)
    forged_bench = BenchmarkRecord(
        preset_id=spec.preset_id,
        previous_preset_id="preset_06_baseline",
        sec_per_frame=0.42,
        previous_sec_per_frame=0.35,
        delta_sec_per_frame=0.0,
        ratio_vs_previous=1.0,
    )
    with pytest.raises(PresetRegistryError) as bench_exc:
        build_regenerator_dry_run_plan(registry, spec.preset_id, benchmark=forged_bench)
    assert bench_exc.value.code == "FORGED_RECORD"


@pytest.mark.parametrize(
    "bad_path",
    [
        "../07_Tension_and_Compression_Shading.mp4",
        "/abs/07_Tension_and_Compression_Shading.mp4",
        "/Users/alice/07_Tension_and_Compression_Shading.mp4",
        "/home/bob/07_Tension_and_Compression_Shading.mp4",
        r"C:\Users\alice\07_Tension_and_Compression_Shading.mp4",
        "D:/renders/07_Tension_and_Compression_Shading.mp4",
        "~/07_Tension_and_Compression_Shading.mp4",
    ],
)
def test_bad_output_paths_rejected(bad_path: str) -> None:
    payload = _valid_preset_07_payload()
    payload["output_relpath"] = bad_path
    with pytest.raises(PresetRegistryError) as exc_info:
        parse_preset_spec(payload)
    assert exc_info.value.code == "INVALID_PATH"


@pytest.mark.parametrize(
    ("field", "bad_val", "expected_code"),
    [
        ("width", 0, "INVALID_RESOLUTION"),
        ("height", -1080, "INVALID_RESOLUTION"),
        ("width", 99999, "INVALID_RESOLUTION"),
        ("fps", 0.0, "INVALID_FPS"),
        ("fps", -24.0, "INVALID_FPS"),
        ("fps", float("nan"), "INVALID_FPS"),
        ("fps", float("inf"), "INVALID_FPS"),
        ("fps", 500.0, "INVALID_FPS"),
        ("plate_id", "custom_studio", "INVALID_PLATE"),
    ],
)
def test_invalid_resolution_fps_and_plate_rejected(
    field: str, bad_val: Any, expected_code: str
) -> None:
    payload = _valid_preset_07_payload()
    payload[field] = bad_val
    with pytest.raises(PresetRegistryError) as exc_info:
        parse_preset_spec(payload)
    assert exc_info.value.code == expected_code


def test_invalid_legend_and_cyclic_deep_payloads_rejected() -> None:
    bad_legend = _valid_preset_07_payload()
    bad_legend["signed_load_legend"]["compression_color_hex"] = "#D93829"
    with pytest.raises(PresetRegistryError) as leg_exc:
        parse_preset_spec(bad_legend)
    assert leg_exc.value.code == "INVALID_LEGEND"

    cyclic = _valid_preset_07_payload()
    cyclic["signed_load_legend"]["self"] = cyclic
    with pytest.raises(PresetRegistryError) as cyc_exc:
        parse_preset_spec(cyclic)
    assert cyc_exc.value.code == "CYCLIC_OR_DEEP_PAYLOAD"

    deep: dict[str, Any] = {"leaf": 1}
    for _ in range(MAX_PAYLOAD_DEPTH + 2):
        deep = {"nest": deep}
    payload = _valid_preset_07_payload()
    payload["signed_load_legend"]["extra"] = deep
    with pytest.raises(PresetRegistryError) as deep_exc:
        parse_preset_spec(payload)
    assert deep_exc.value.code == "CYCLIC_OR_DEEP_PAYLOAD"


@pytest.mark.parametrize(
    ("field", "bool_val"),
    [
        ("width", True),
        ("height", False),
        ("fps", True),
        ("preset_index", True),
        ("preset_id", False),
        ("output_relpath", True),
        ("plate_id", False),
    ],
)
def test_bool_rejected_for_numeric_and_string_fields(
    field: str, bool_val: bool
) -> None:
    payload = copy.deepcopy(_valid_preset_07_payload())
    payload[field] = bool_val
    with pytest.raises(PresetRegistryError) as exc_info:
        parse_preset_spec(payload)
    assert exc_info.value.code == "INVALID_TYPE"


@pytest.mark.parametrize(
    "bad_spf", [True, False, 0.0, -0.1, float("nan"), float("inf")]
)
def test_invalid_sec_per_frame_benchmark_rejected(bad_spf: Any) -> None:
    with pytest.raises(PresetRegistryError) as exc_info:
        record_sec_per_frame_benchmark(
            CANONICAL_PRESET_07_ID,
            bad_spf,
            previous_preset_id="preset_06_baseline",
            previous_sec_per_frame=0.35,
        )
    assert exc_info.value.code in {"INVALID_TYPE", "INVALID_BENCHMARK"}


def test_module_has_zero_bare_asserts_and_zero_print_calls() -> None:
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
    asserts = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    prints = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "print"
    ]
    assert asserts == []
    assert prints == []
