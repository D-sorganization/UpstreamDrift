"""Offline fleet-render registry and dispatch contracts."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.fleet_render import adapters as a
from src.shared.python.fleet_render import cli
from src.shared.python.fleet_render.preset_registry import load_registry

pytestmark = pytest.mark.unit
TARGET = "driver_tour_v1@1a2b3c4d"
CFG = {
    "backend": "mujoco",
    "tracer": "ball_arc",
    "collar": "polo",
    "camera": "dtl",
    "ball_pos_m": [0.0, 0.0, 0.021],
    "shaft_flex": "S",
    "shaft_flex_cpm": 255.0,
}


PIN = "a" * 64
PRESET: dict[str, Any] = {
    "preset_id": TARGET.split("@")[0],
    "family": "demo",
    "script_path": "demo.py",
    "owner": "test",
    "status": "canonical",
    "quirks": [],
    "issue": 17990,
    "successor": None,
    "dependency_locks": {"engine": PIN},
    "asset_locks": {"scene.xml": PIN},
    "qc_profile": "basic",
    "receipt_ref": {"path": "package.json", "sha256": PIN},
}


def _catalog(root: Path, *presets: dict[str, Any]) -> Path:
    path = root / "src/config/render/presets/registry.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"schema_version": "fleet-render-presets/1", "presets": presets}
    path.write_text(json.dumps(payload))
    for name in ("demo.py", "second.py", "work_old.py", "work_new.py"):
        (root / name).write_text("raise AssertionError('must never be executed')")
    return path


def test_unregistered_target_stops_before_probe(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "config.json"
    path.write_text(json.dumps(CFG))
    args = ["run", "unregistered@abcdef0", "--config", str(path)]
    adapter = a.MuJoCoBackendAdapter(
        lambda _: pytest.fail("rendered"), lambda: pytest.fail("probed")
    )
    assert cli.main(args, adapter_registry={"mujoco": adapter}) == 2
    assert json.loads(capsys.readouterr().out)["error_kind"] == "input_schema"


@pytest.mark.parametrize(
    "change",
    [
        {"owner": " "},
        {"issue": True},
        {"unknown": 1},
        {"status": "ok"},
        {"quirks": "none"},
        {"qc_profile": ""},
        {"successor": "missing"},
        {"dependency_locks": {"engine": "latest"}},
        {"asset_locks": {}},
        {"receipt_ref": {"path": "x", "sha256": "bad"}},
        {"receipt_ref": None},
        {"script_path": "missing.py"},
        {"script_path": "src/config/render/presets/registry.json"},
        {"script_path": "../demo.py"},
        {"script_path": "C:demo.py"},
        {"script_path": "work_new.py"},
        {"reason": "unverified"},
        {"runs": []},
        {"runs": [{"run_id": "one", "overrides": {}}]},
        {"runs": [{"run_id": "one", "overrides": {"v": float("nan")}}]},
        {"runs": [{"run_id": "one", "overrides": {"a": 1}}] * 2},
        {"runs": [{"run_id": "one", "overrides": {"a": 1}, "receipt_ref": {}}]},
    ],
)
def test_bad_preset(tmp_path: Path, change: dict[str, Any]) -> None:
    _catalog(tmp_path, PRESET | change)
    with pytest.raises(a.InputSchemaError):
        load_registry(tmp_path)


@pytest.mark.parametrize("script", [True, False])
def test_redirected_files(tmp_path: Path, script: bool) -> None:
    catalog = _catalog(tmp_path, PRESET)
    path = tmp_path / "demo.py" if script else catalog
    original = path.rename(path.with_suffix(".source"))
    path.symlink_to(original)
    with pytest.raises(a.InputSchemaError):
        load_registry(tmp_path)


@pytest.mark.parametrize("bad", [None, "demo.py", [{}], frozenset({"old"})])
def test_invalid_baseline_and_entrypoints(tmp_path: Path, bad: Any) -> None:
    _catalog(tmp_path, PRESET)
    with pytest.raises(a.InputSchemaError):
        load_registry(tmp_path, legacy_baseline=bad)
    with pytest.raises(a.InputSchemaError):
        load_registry(tmp_path).require_entrypoints(bad)


def test_multi_run_and_coverage(tmp_path: Path) -> None:
    ids = ["X", "S", "R", "A", "rigid_twin"]
    runs = [{"run_id": k, "overrides": {"flex": k}} for k in ids]
    _catalog(tmp_path, PRESET | {"runs": runs})
    registry = load_registry(tmp_path)
    preset = registry.resolve(PRESET["preset_id"])
    assert [run.overrides["flex"] for run in preset.runs] == ids
    assert preset.receipt_ref and preset.receipt_ref.sha256 == PIN
    registry.require_entrypoints(["demo.py"])
    with pytest.raises(a.InputSchemaError):
        registry.require_entrypoints(["demo.py", "second.py"])


def test_duplicate_fields_ids_and_defaults(tmp_path: Path) -> None:
    other = PRESET | {"script_path": "second.py"}
    for patch in ({"family": "other"}, {"preset_id": "other"}):
        path = _catalog(tmp_path, PRESET, other | patch)
        with pytest.raises(a.InputSchemaError):
            load_registry(tmp_path)
    path.write_text(
        '{"presets":[],"presets":[],"schema_version":"fleet-render-presets/1"}'
    )
    with pytest.raises(a.InputSchemaError):
        load_registry(tmp_path)


def test_legacy_is_downward_only(tmp_path: Path) -> None:
    old = PRESET | {
        "preset_id": "old",
        "script_path": "work_old.py",
        "status": "glitchy",
        "reason": "unverified",
        "receipt_ref": None,
    }
    baseline = frozenset({("old", "work_old.py")})
    _catalog(tmp_path, old, PRESET)
    registry = load_registry(tmp_path, legacy_baseline=baseline)
    registry.require_entrypoints(["work_old.py"])
    with pytest.raises(a.InputSchemaError):
        registry.resolve("old")
    with pytest.raises(a.InputSchemaError):
        load_registry(tmp_path)
    config = tmp_path / "config.json"
    config.write_text(json.dumps(CFG))
    for target, code in (
        (TARGET, cli.EXIT_ENV_DRIFT),
        ("old@abcdef0", cli.EXIT_INPUT_SCHEMA),
    ):
        args = ["run", target, "--config", str(config)]
        assert cli.main(args, registry_root=tmp_path, legacy_baseline=baseline) == code
    for edit in (
        {"reason": None},
        {"script_path": "work_new.py"},
        {"preset_id": "new"},
        {"status": "canonical", "reason": None, "receipt_ref": PRESET["receipt_ref"]},
        PRESET | {"preset_id": "old", "status": "verified", "reason": None},
    ):
        _catalog(tmp_path, old | edit)
        with pytest.raises(a.InputSchemaError):
            load_registry(tmp_path, legacy_baseline=baseline)
    _catalog(tmp_path)
    load_registry(tmp_path, legacy_baseline=baseline)


def test_deprecated_target_hints_at_registered_successor(tmp_path: Path) -> None:
    _catalog(
        tmp_path,
        PRESET | {"status": "verified"},
        PRESET
        | {
            "preset_id": "old",
            "status": "deprecated",
            "script_path": "second.py",
            "successor": PRESET["preset_id"],
        },
    )
    registry = load_registry(tmp_path)
    with pytest.raises(a.InputSchemaError) as exc:
        registry.resolve("old")
    assert exc.value.next_action == f"use-successor {PRESET['preset_id']}"


@pytest.mark.parametrize(
    "target",
    [
        "driver",
        "@abc1234",
        "p@",
        "p@abc",
        "p@zzzzzzz",
        "p@" + "a" * 41,
        "a@b@c",
        *[f"p{char}@abc1234" for char in ";|&$`\n\r\0"],
    ],
)
def test_bad_target(target: str) -> None:
    with pytest.raises(a.InputSchemaError):
        cli.parse_target_spec(target)


@pytest.mark.parametrize(
    "value",
    [
        True,
        False,
        None,
        "255",
        float("nan"),
        float("inf"),
        -float("inf"),
        10**400,
        -501,
        501,
    ],
)
def test_bad_numbers(value: object) -> None:
    for field in ({"ball_pos_m": [0, value, 1]}, {"shaft_flex_cpm": value}):
        with pytest.raises(a.InputSchemaError):
            cli.validate_render_config(CFG | field)


def test_structure() -> None:
    for key in cli.ENUMS:
        with pytest.raises(a.InputSchemaError):
            cli.validate_render_config(CFG | {key: "unknown"})
    nested: dict[str, object] = {}
    nested["self"] = nested
    with pytest.raises(a.CyclicConfigError):
        cli.validate_render_config(nested)
    nested = {}
    for _ in range(cli.MAX_CONFIG_DEPTH + 2):
        nested = {"child": nested}
    with pytest.raises(a.CyclicConfigError):
        cli.validate_render_config(nested)


@pytest.mark.parametrize(
    ("cls", "name"),
    [
        (a.BlenderBackendAdapter, "blender"),
        (a.MuJoCoBackendAdapter, "mujoco"),
        (a.MatplotlibBackendAdapter, "matplotlib"),
    ],
)
def test_adapter(cls: type[a.BlenderBackendAdapter], name: str) -> None:
    cfg = cli.validate_render_config(CFG | {"backend": name})
    req = a.RenderRequest(*cli.parse_target_spec(TARGET), name, cfg)
    adapter = cls(lambda r: a.RenderResult(r.backend, ("out/ok.png",)), lambda: True)
    assert isinstance(adapter, a.RenderBackendAdapter)
    assert adapter.backend_name == name
    adapter.check_environment()
    assert adapter.render(req).artifacts == ("out/ok.png",)
    with pytest.raises(a.EnvDriftError):
        cls(adapter.runner, lambda: False).check_environment()
    with pytest.raises(a.InputSchemaError):
        a.resolve_backend_adapter("unknown")


MEASUREMENTS: dict[str, Any] = {
    "frame_count": 1,
    "keyframes": {"impact": {"ball_pos_m": [0, 0, 0], "shaft_deflection_m": 0}},
}
GEOMETRY = MEASUREMENTS | {"ball_tolerance_m": 0.001, "shaft_tolerance_m": 0.001}
OBSERVED = MEASUREMENTS | {
    "preset_id": PRESET["preset_id"],
    "qc_profile": "basic",
    "asset_locks": PRESET["asset_locks"],
    "dependency_locks": PRESET["dependency_locks"],
    "commit": "1a2b3c4d" * 5,
    "run_id": "synthetic",
    "qc_visual": False,
}


@pytest.mark.parametrize(
    ("change", "code"),
    [
        (None, 5),
        ({"frame_count": 0}, 5),
        ({"asset_locks": {}}, 3),
        ({"commit": "e" * 40}, 5),
        ({"qc_profile": "other"}, 5),
        ({}, 0),
    ],
)
def test_cli_blocks_unverified_geometry(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    change: dict[str, Any] | None,
    code: int,
) -> None:
    _catalog(tmp_path, PRESET)
    config = tmp_path / "config.json"
    config.write_text(json.dumps(CFG))
    observed = OBSERVED | change if change is not None else None
    result = a.RenderResult("mujoco", ("frame.png",), observed)
    args = ["run", TARGET, "--config", str(config)]
    assert (
        cli.main(
            args,
            adapter_registry={"mujoco": a.MuJoCoBackendAdapter(lambda _: result)},
            registry_root=tmp_path,
            qc_profiles={"basic": GEOMETRY},
            receipt_dir=tmp_path,
        )
        == code
    )
    data = json.loads(capsys.readouterr().out)
    assert data["artifacts"] == ([] if code else ["frame.png"])
    if not code:
        receipt = tmp_path / f"{PRESET['preset_id']}.json"
        assert json.loads(receipt.read_text())["qc_visual"] == "warn"


@pytest.mark.parametrize(
    ("code", "error", "action"),
    [
        (0, None, None),
        (2, None, "stop-and-file"),
        (3, a.EnvDriftError("missing"), "fix-env"),
        (4, a.RenderCrashError("crash"), "stop-and-file"),
        (5, a.QcGateError("qc", next_action="use-successor v2"), "use-successor v2"),
    ],
)
def test_receipt(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    code: int,
    error: a.FleetRenderError | None,
    action: str | None,
) -> None:
    _catalog(tmp_path, PRESET)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(CFG | ({"tracer": "laser"} if code == 2 else {})))
    calls = []

    def probe() -> bool:
        calls.append("probe")
        return code != 3

    def render(request: a.RenderRequest) -> a.RenderResult:
        assert request.script_path == tmp_path / "demo.py"
        calls.append("render")
        if error:
            raise error
        return a.RenderResult(request.backend, ("z.png", "a.png"), OBSERVED)

    registry = {"mujoco": a.MuJoCoBackendAdapter(render, probe)}
    outputs = []
    for _ in range(2):
        assert (
            cli.main(
                ["run", TARGET, "--config", str(path)],
                adapter_registry=registry,
                qc_profiles={"basic": GEOMETRY},
                receipt_dir=tmp_path,
                registry_root=tmp_path,
            )
            == code
        )
        outputs.append(capsys.readouterr().out)
    data = json.loads(outputs[0])
    assert (
        outputs[0]
        == outputs[1]
        == json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n"
    )
    assert data["exit_code"] == code and data["next_action"] == action
    assert data["artifacts"] == ([] if code else ["a.png", "z.png"])
    if code == 2:
        assert not calls and data["error_kind"] == "input_schema"
    if code == 3:
        assert calls == ["probe", "probe"]


@pytest.mark.parametrize("code", [0, 1, None])
def test_runner_exit_is_a_render_crash(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], code: int | None
) -> None:
    def render(request: a.RenderRequest) -> a.RenderResult:
        raise SystemExit(code)

    _assert_crash_receipt(tmp_path, capsys, render)


def test_render_without_artifacts_is_not_a_pass(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _assert_crash_receipt(
        tmp_path, capsys, lambda request: a.RenderResult(request.backend, ())
    )


def _assert_crash_receipt(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    render: Callable[[a.RenderRequest], a.RenderResult],
) -> None:
    _catalog(tmp_path, PRESET)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(CFG))
    registry = {"mujoco": a.MuJoCoBackendAdapter(render)}
    args = ["run", TARGET, "--config", str(path)]
    assert (
        cli.main(args, adapter_registry=registry, registry_root=tmp_path)
        == cli.EXIT_RENDER_CRASH
    )
    data = json.loads(capsys.readouterr().out)
    assert (data["status"], data["error_kind"]) == ("fail", "render_crash")
