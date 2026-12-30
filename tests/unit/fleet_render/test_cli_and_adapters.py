"""Offline WP2 contracts."""

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from src.shared.python.fleet_render import adapters as a
from src.shared.python.fleet_render import cli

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
    path = tmp_path / "config.json"
    path.write_text(json.dumps(CFG | ({"tracer": "laser"} if code == 2 else {})))
    calls = []

    def probe() -> bool:
        calls.append("probe")
        return code != 3

    def render(request: a.RenderRequest) -> a.RenderResult:
        calls.append("render")
        if error:
            raise error
        return a.RenderResult(request.backend, ("z.png", "a.png"))

    registry = {"mujoco": a.MuJoCoBackendAdapter(render, probe)}
    outputs = []
    for _ in range(2):
        assert (
            cli.main(["run", TARGET, "--config", str(path)], adapter_registry=registry)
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
    path = tmp_path / "config.json"
    path.write_text(json.dumps(CFG))
    registry = {"mujoco": a.MuJoCoBackendAdapter(render)}
    args = ["run", TARGET, "--config", str(path)]
    assert cli.main(args, adapter_registry=registry) == cli.EXIT_RENDER_CRASH
    data = json.loads(capsys.readouterr().out)
    assert (data["status"], data["error_kind"]) == ("fail", "render_crash")
