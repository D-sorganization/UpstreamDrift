"""Failing-first TDD & DbC tests for WP3 canonical preset 07 registration (#18011)."""

from __future__ import annotations

import ast
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.showcase import preset_07_registry as r

pytestmark = pytest.mark.unit
_ROOT = Path(__file__).resolve().parents[3]
PRESET_07_JSON = (
    _ROOT / "src/shared/python/showcase/presets/preset_07_tension_compression.json"
)
MODULE_PATH = _ROOT / "src/shared/python/showcase/preset_07_registry.py"


def _payload() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(PRESET_07_JSON.read_text(encoding="utf-8"))
    return data


def test_preset_07_json_loads_with_deterministic_manifest_id() -> None:
    sf = r.load_preset_file(PRESET_07_JSON)
    pa = _payload()
    sa = r.parse_preset_spec(pa)
    sb = r.parse_preset_spec(dict(reversed(list(pa.items()))))
    assert sf.preset_id == r.CANONICAL_PRESET_07_ID
    assert sf.output_relpath == "07_Tension_and_Compression_Shading.mp4"
    assert sf.plate_id == "parkland_fairway"
    assert (
        sf.signed_load_legend.tension_sign,
        sf.signed_load_legend.compression_sign,
    ) == ("+", "-")
    assert len(sa.manifest_id) == 64
    assert (
        sf.manifest_id == sa.manifest_id == sb.manifest_id == r.compute_manifest_id(pa)
    )


def test_registry_refuses_duplicate_and_forged_records() -> None:
    reg = r.PresetRegistry()
    spec = r.parse_preset_spec(_payload())
    with pytest.raises(r.PresetRegistryError) as forged:
        reg.register(replace(spec, manifest_id="0" * 64))
    assert forged.value.code == "FORGED_RECORD"
    reg.register(spec)
    with pytest.raises(r.PresetRegistryError) as dup:
        reg.register(spec)
    assert dup.value.code == "DUPLICATE_PRESET_ID"
    assert reg.list_presets() == (spec,)


def test_regenerator_dry_run_wiring_plate_reuse_and_benchmark() -> None:
    reg = r.PresetRegistry()
    spec = reg.register(r.parse_preset_spec(_payload()))
    bench = r.record_sec_per_frame_benchmark(
        spec.preset_id,
        0.42,
        previous_preset_id="preset_06_baseline",
        previous_sec_per_frame=0.35,
    )
    plan = r.build_regenerator_dry_run_plan(reg, spec.preset_id, benchmark=bench)
    assert (plan.preset_id, plan.manifest_id, plan.plate_id) == (
        r.CANONICAL_PRESET_07_ID,
        spec.manifest_id,
        "parkland_fairway",
    )
    assert plan.reuses_parkland_fairway_plate is True
    assert plan.resolution == (1920, 1080) and plan.benchmark is bench
    assert bench.delta_sec_per_frame == pytest.approx(0.07, rel=1e-9)
    assert bench.ratio_vs_previous == pytest.approx(1.2, rel=1e-9)
    bad = replace(bench, delta_sec_per_frame=0.0, ratio_vs_previous=1.0)
    with pytest.raises(r.PresetRegistryError) as forged:
        r.build_regenerator_dry_run_plan(reg, spec.preset_id, benchmark=bad)
    assert forged.value.code == "FORGED_RECORD"


def test_bad_output_paths_bounds_plate_and_bools_rejected() -> None:
    mp4 = r.CANONICAL_PRESET_07_OUTPUT
    pre = ("../", "/abs/", "/Users/a/", "/home/b/", "C:\\Users\\a\\", "D:/r/", "~/")
    bools = (
        "width",
        "height",
        "fps",
        "preset_index",
        "preset_id",
        "output_relpath",
        "plate_id",
    )
    cases: list[tuple[str, Any, str]] = [
        *[("output_relpath", f"{p}{mp4}", "INVALID_PATH") for p in pre],
        ("width", 0, "INVALID_RESOLUTION"),
        ("height", -1080, "INVALID_RESOLUTION"),
        ("width", 99999, "INVALID_RESOLUTION"),
        ("fps", 0.0, "INVALID_FPS"),
        ("fps", -24.0, "INVALID_FPS"),
        ("fps", float("nan"), "INVALID_FPS"),
        ("fps", float("inf"), "INVALID_FPS"),
        ("fps", 500.0, "INVALID_FPS"),
        ("plate_id", "custom_studio", "INVALID_PLATE"),
        *[(f, i % 2 == 0, "INVALID_TYPE") for i, f in enumerate(bools)],
    ]
    for field, val, code in cases:
        p = _payload()
        p[field] = val
        with pytest.raises(r.PresetRegistryError) as exc:
            r.parse_preset_spec(p)
        assert exc.value.code == code


def test_invalid_legend_and_cyclic_deep_payloads_rejected() -> None:
    bad = _payload()
    bad["signed_load_legend"]["compression_color_hex"] = "#D93829"
    with pytest.raises(r.PresetRegistryError) as leg_exc:
        r.parse_preset_spec(bad)
    assert leg_exc.value.code == "INVALID_LEGEND"
    cyc = _payload()
    cyc["signed_load_legend"]["self"] = cyc
    with pytest.raises(r.PresetRegistryError) as cyc_exc:
        r.parse_preset_spec(cyc)
    assert cyc_exc.value.code == "CYCLIC_OR_DEEP_PAYLOAD"
    deep: dict[str, Any] = {"leaf": 1}
    for _ in range(r.MAX_PAYLOAD_DEPTH + 2):
        deep = {"nest": deep}
    p = _payload()
    p["signed_load_legend"]["extra"] = deep
    with pytest.raises(r.PresetRegistryError) as deep_exc:
        r.parse_preset_spec(p)
    assert deep_exc.value.code == "CYCLIC_OR_DEEP_PAYLOAD"


def test_invalid_sec_per_frame_benchmark_rejected() -> None:
    for bad in (True, False, 0.0, -0.1, float("nan"), float("inf")):
        with pytest.raises(r.PresetRegistryError) as exc:
            r.record_sec_per_frame_benchmark(
                r.CANONICAL_PRESET_07_ID,
                bad,
                previous_preset_id="preset_06_baseline",
                previous_sec_per_frame=0.35,
            )
        assert exc.value.code in {"INVALID_TYPE", "INVALID_BENCHMARK"}


def test_module_has_zero_bare_asserts_and_zero_print_calls() -> None:
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
    assert [n for n in ast.walk(tree) if isinstance(n, ast.Assert)] == []
    prints = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "print"
    ]
    assert prints == []
