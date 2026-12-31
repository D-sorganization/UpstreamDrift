"""Feature map contract and seeded-defect proof of its runtime probes (#17438)."""

from __future__ import annotations

import copy
import json
import tomllib

import pytest

from scripts import production_probes as probes
from src.config import feature_map_loader as loader

pytestmark = pytest.mark.unit

ROLL = "putting-green-simulate"
TRUNK = "showpiece-golfer-model"


@pytest.fixture
def raw() -> dict:
    return copy.deepcopy(json.loads(loader.MAP_PATH.read_text(encoding="utf-8")))


def _entry(raw: dict, feature_id: str) -> dict:
    return next(e for e in raw["features"] if e["id"] == feature_id)


def test_every_console_script_is_mapped_or_externally_owned() -> None:
    pyproject = tomllib.loads(
        (loader.REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )
    feature_map = loader.FeatureMap.load()
    mapped = {f.surface: f.entry for f in feature_map.features if f.kind == "cli"}
    assert mapped | feature_map.external_scripts == pyproject["project"]["scripts"]


def test_every_mapped_symbol_exists_in_source() -> None:
    assert loader.FeatureMap.load().unresolved_symbols() == []


def test_a_renamed_dispatch_target_is_reported(raw: dict) -> None:
    _entry(raw, ROLL)["path"][-1] = "src.api.routes.putting_green:gone"
    stale = loader.FeatureMap.from_raw(raw).unresolved_symbols()
    assert stale == [f"{ROLL}: src.api.routes.putting_green:gone"]


def test_the_map_and_the_probe_registry_name_the_same_probes() -> None:
    mapped = {f.feature_id for f in loader.FeatureMap.load().features if f.probe}
    assert mapped == set(probes.PROBES) == {TRUNK, ROLL}


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("kind", "helper", "kind"),
        ("path", [], "path"),
        ("path", ["not-a-symbol"], "module:qualname"),
        ("outcomes", [], "outcomes"),
        ("probe", "blocking", "mode"),
    ],
)
def test_malformed_entries_are_refused(
    raw: dict, field: str, value: object, message: str
) -> None:
    _entry(raw, ROLL)[field] = value
    with pytest.raises(ValueError, match=message):
        loader.FeatureMap.from_raw(raw)


def test_missing_engine_is_unavailable_but_missing_product_code_fails() -> None:
    def missing(name: str):
        def physics() -> list[str]:
            raise ModuleNotFoundError(name, name=name)

        return physics

    feature = loader.FeatureMap.load().feature(TRUNK)
    assert probes.run_probe(feature, missing("mujoco")).status == "unavailable"
    assert probes.run_probe(feature, missing("src.gone")).status == "fail"


def test_trunk_probe_catches_coupling_dropped_after_dispatch(monkeypatch) -> None:
    """The trace alone still passes here; only the physics sees the defect."""
    pytest.importorskip("mujoco")
    from src.engines.physics_engines.mujoco.python import full_body_mjcf

    real = full_body_mjcf.trunk_coupling_equalities
    monkeypatch.setattr(
        full_body_mjcf, "trunk_coupling_equalities", lambda spec: real(spec)[:0]
    )
    report = probes.run_probe(
        loader.FeatureMap.load().feature(TRUNK), probes.PROBES[TRUNK]
    )
    assert report.status == "fail"
    assert not any("not dispatched" in p for p in report.problems)
    assert any("Bruno" in p for p in report.problems)


def test_trunk_probe_catches_a_bypassed_exporter(monkeypatch) -> None:
    """A cached model with correct physics still fails: the path did not run."""
    pytest.importorskip("mujoco")
    from src.engines.physics_engines.mujoco.python import showpiece_model

    cached = showpiece_model.showpiece_mjcf()
    monkeypatch.setattr(showpiece_model, "showpiece_mjcf", lambda: cached)
    report = probes.run_probe(
        loader.FeatureMap.load().feature(TRUNK), probes.PROBES[TRUNK]
    )
    assert report.status == "fail"
    assert all("not dispatched" in p for p in report.problems)


@pytest.fixture
def roll_feature() -> loader.Feature:
    for dependency in ("fastapi", "httpx", "slowapi"):
        pytest.importorskip(dependency)
    feature = loader.FeatureMap.load().feature(ROLL)
    return feature


def test_flat_green_roll_dispatch_and_physics(roll_feature: loader.Feature) -> None:
    """The shipping route must run every mapped stage and meet its roll law."""
    assert roll_feature.probe == "advisory"
    result = probes.run_probe(roll_feature, probes.PROBES[ROLL])
    assert result == probes.ProbeReport(ROLL, "pass", ())


def test_roll_probe_catches_bypassed_friction_with_correct_numbers(
    roll_feature: loader.Feature, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.shared.python.putting_dynamics import green_spec

    values = {s: green_spec.stimp_to_rolling_mu(s) for s in range(6, 16)}
    monkeypatch.setattr(green_spec, "stimp_to_rolling_mu", values.__getitem__)
    report = probes.run_probe(roll_feature, probes.PROBES[ROLL])
    assert report.status == "fail"
    assert report.problems == (f"not dispatched: {roll_feature.path[0]}",)


def test_roll_probe_catches_wrong_green_with_correct_dispatch(
    roll_feature: loader.Feature, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.shared.python.putting_dynamics import green_spec

    real = green_spec.stimp_to_rolling_mu
    monkeypatch.setattr(green_spec, "stimp_to_rolling_mu", lambda stimp: real(10.0))
    report = probes.run_probe(roll_feature, probes.PROBES[ROLL])
    assert report.status == "fail"
    assert not any("not dispatched" in p for p in report.problems)
    assert any("roll-out" in p for p in report.problems)


def test_roll_probe_catches_spurious_energy_and_wrong_model(
    roll_feature: loader.Feature, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.api.routes import putting_green

    real = putting_green.PuttSimulationResponse

    def corrupted(**kwargs: object) -> putting_green.PuttSimulationResponse:
        result = real.model_validate(kwargs)
        result.roll_model = "retired"
        result.velocities[-3] = [0.0, 0.8]
        return result

    monkeypatch.setattr(putting_green, "PuttSimulationResponse", corrupted)
    report = probes.run_probe(roll_feature, probes.PROBES[ROLL])
    assert report.status == "fail"
    assert any("roll_model" in p for p in report.problems)
    assert any("energy" in p for p in report.problems)


@pytest.mark.parametrize(
    "bad", [[0.0], [0.0, float("nan")], [0.0, float("inf")], [0.0, 1e308]]
)
def test_roll_probe_rejects_invalid_samples_without_aborting_the_command(
    bad: list[float], roll_feature: loader.Feature, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.api.routes import putting_green

    real = putting_green.PuttSimulationResponse

    def damaged(**kwargs: object) -> putting_green.PuttSimulationResponse:
        result = real.model_validate(kwargs)
        result.velocities[-3] = bad
        return result

    monkeypatch.setattr(putting_green, "PuttSimulationResponse", damaged)
    report = probes.run_probe(roll_feature, probes.PROBES[ROLL])
    assert report.status == "fail"
    assert report.problems
