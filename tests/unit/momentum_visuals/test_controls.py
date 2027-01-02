"""Momentum Visuals controls: one contract for GUI, API, MCP and CLI (#18496).

Synthetic inputs and a fake renderer only; nothing is drawn.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from src.tools.momentum_visuals import __main__ as cli
from src.tools.momentum_visuals import controls
from src.tools.momentum_visuals.tool_contract import (
    TOOL_ID,
    momentum_visuals_contract,
)

pytestmark = pytest.mark.unit


class FakeRenderer:
    """Record the request and write one empty still."""

    def __init__(self) -> None:
        self.calls: list[controls.MomentumControls] = []

    def __call__(self, request: controls.MomentumControls, out: Path) -> None:
        self.calls.append(request)
        out.mkdir(parents=True, exist_ok=True)
        (out / "contact_sheet.png").write_bytes(b"")


def _file(tmp_path: Path, name: str) -> str:
    path = tmp_path / name
    path.write_bytes(b"")
    return str(path)


def test_run_renders_into_named_folder(tmp_path: Path) -> None:
    fake = FakeRenderer()
    request = controls.MomentumControls(views=["torus"], output_name="demo")

    result = controls.run(request, tmp_path, renderer=fake)

    assert result == {
        "output_directory": str(tmp_path / "demo"),
        "files": ["contact_sheet.png"],
    }
    assert fake.calls == [request]


def test_reused_folder_reports_only_current_render(tmp_path: Path) -> None:
    def draw(request: controls.MomentumControls, out: Path) -> None:
        out.mkdir(parents=True, exist_ok=True)
        for view in request.views:
            (out / f"{view}.png").write_bytes(b"still")

    first = controls.MomentumControls(views=["gears", "torus"])
    second = controls.MomentumControls(views=["torus"])
    previous = controls.run(first, tmp_path, renderer=draw)
    folder = Path(previous["output_directory"])
    (folder / "torus.png").write_bytes(b"old")

    current = controls.run(second, tmp_path, renderer=draw)

    assert current == {"output_directory": str(folder), "files": ["torus.png"]}
    assert (folder / "torus.png").read_bytes() == b"still"
    assert (folder / "gears.png").read_bytes() == b"still"


def test_comparison_accepts_layouts_events_and_clips(tmp_path: Path) -> None:
    request = controls.MomentumControls(
        mode="compare",
        views=["torus", "shoulder_plane"],
        layouts=["overlay"],
        events=["impact"],
        clips=["torus"],
        scale=0.5,
        **_comparison_inputs(tmp_path),
    )

    assert request.layouts == ["overlay"]


@pytest.mark.parametrize(
    "values",
    [
        {"views": ["shoulder_plane"]},  # comparison view in single mode
        {"mode": "compare", "views": ["hide"]},  # single view in comparison
        {"layouts": ["overlay"]},  # comparison option in single mode
        {"scale": 0.5},
        {"mode": "compare", "split_payload": "x.json"},
        {"pose": "missing.npz", "payload": "missing.json"},
        {"output_name": "../escape"},
        {"scale": 0.0},
    ],
)
def test_invalid_requests_are_refused(values: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        controls.MomentumControls(**values)


def test_inputs_must_be_given_together(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="together"):
        controls.MomentumControls(pose=_file(tmp_path, "p.npz"))


def _pose(tmp_path: Path, times: list[float], name: str = "pose.npz") -> str:
    import numpy as np

    path = tmp_path / name
    np.savez(path, t=np.asarray(times, dtype=float))
    return str(path)


def _payload(tmp_path: Path, name: str, times: list[float]) -> str:
    path = tmp_path / name
    path.write_text(
        json.dumps({"frames": [{"time": value} for value in times]}), encoding="utf-8"
    )
    return str(path)


@pytest.mark.parametrize(
    "build",
    [
        lambda p, q, s: {"split_payload": s},  # real payload on synthetic pose
        lambda p, q, s: {"payload": q, "split_payload": s},
        lambda p, q, s: {"pose": p, "split_payload": s},
    ],
)
def test_split_payload_needs_the_whole_recording(tmp_path: Path, build: Any) -> None:
    pose = _pose(tmp_path, [0.0, 0.5, 1.0])
    payload = _payload(tmp_path, "payload.json", [0.0, 0.5, 1.0])
    split = _payload(tmp_path, "split.json", [0.0, 0.5, 1.0])

    with pytest.raises(ValidationError, match="split_payload"):
        controls.MomentumControls(**build(pose, payload, split))


def test_one_recording_with_matching_clocks_is_accepted(tmp_path: Path) -> None:
    pose = _pose(tmp_path, [0.0, 0.5, 1.0])
    payload = _payload(tmp_path, "payload.json", [0.0, 0.5, 1.0])
    split = _payload(tmp_path, "split.json", [0.0, 0.5, 1.0])

    request = controls.MomentumControls(pose=pose, payload=payload, split_payload=split)

    assert request.pose == pose


@pytest.mark.parametrize("field", ["payload", "split_payload"])
def test_equal_length_with_different_clocks_is_refused(
    tmp_path: Path, field: str
) -> None:
    pose = _pose(tmp_path, [0.0, 0.5, 1.0])
    on_clock = _payload(tmp_path, "payload.json", [0.0, 0.5, 1.0])
    off_clock = _payload(tmp_path, "shifted.json", [0.0, 0.25, 0.5])
    values: dict[str, Any] = {
        "pose": pose,
        "payload": on_clock,
        "split_payload": on_clock,
    }
    values[field] = off_clock

    with pytest.raises(ValidationError, match="clock"):
        controls.MomentumControls(**values)


def test_different_length_is_refused(tmp_path: Path) -> None:
    pose = _pose(tmp_path, [0.0, 0.5, 1.0])
    payload = _payload(tmp_path, "payload.json", [0.0, 0.5])

    with pytest.raises(ValidationError, match="clock"):
        controls.MomentumControls(pose=pose, payload=payload)


def _comparison_inputs(
    tmp_path: Path,
    subject: tuple[list[float], list[float]] = ([0.0, 0.5, 1.0], [0.0, 0.5, 1.0]),
    reference: tuple[list[float], list[float]] = ([0.0, 0.6, 1.2], [0.0, 0.6, 1.2]),
) -> dict[str, Any]:
    """Comparison JSON and poses; each swing is (payload clock, pose clock)."""
    wire = {
        name: {"frames": [{"time": value} for value in clocks[0]]}
        for name, clocks in (("subject", subject), ("reference", reference))
    }
    comparison = tmp_path / "comparison.json"
    comparison.write_text(json.dumps(wire), encoding="utf-8")
    return {
        "comparison": str(comparison),
        "subject_pose": _pose(tmp_path, subject[1], "subject.npz"),
        "reference_pose": _pose(tmp_path, reference[1], "reference.npz"),
    }


_CLOCK = [0.0, 0.5, 1.0]
_NAN = [float("nan")] * 3
_INF = [float("inf")] * 3


@pytest.mark.parametrize(
    ("payload_times", "pose_times"),
    [
        (_NAN, _CLOCK),
        (_CLOCK, _NAN),
        ([7.0, 8.0, 9.0], _NAN),
        (_NAN, _NAN),
        (_INF, _INF),
    ],
)
@pytest.mark.parametrize("field", ["payload", "split_payload"])
def test_non_finite_clocks_are_refused(
    tmp_path: Path, field: str, payload_times: list[float], pose_times: list[float]
) -> None:
    good = _payload(tmp_path, "good.json", pose_times)
    values: dict[str, Any] = {
        "pose": _pose(tmp_path, pose_times),
        "payload": good,
        "split_payload": good,
    }
    values[field] = _payload(tmp_path, "tested.json", payload_times)

    with pytest.raises(ValidationError, match="finite"):
        controls.MomentumControls(**values)


@pytest.mark.parametrize("swing", ["subject", "reference"])
@pytest.mark.parametrize(
    ("clocks", "message"),
    [
        (([0.0, 0.5, 1.0], [10.0, 20.0, 30.0]), "clock does not match"),
        (([0.0, 0.5, 1.0], [0.0, 0.5]), "clock does not match"),
        ((_NAN, _CLOCK), "finite"),
        ((_CLOCK, _NAN), "finite"),
    ],
)
def test_comparison_pose_must_be_that_swings_recording(
    tmp_path: Path,
    swing: str,
    clocks: tuple[list[float], list[float]],
    message: str,
) -> None:
    inputs = _comparison_inputs(tmp_path, **{swing: clocks})

    with pytest.raises(ValidationError, match=message):
        controls.MomentumControls(mode="compare", **inputs)


def test_swapped_comparison_poses_are_refused(tmp_path: Path) -> None:
    inputs = _comparison_inputs(tmp_path)
    inputs["subject_pose"], inputs["reference_pose"] = (
        inputs["reference_pose"],
        inputs["subject_pose"],
    )

    with pytest.raises(ValidationError, match="clock"):
        controls.MomentumControls(mode="compare", **inputs)


@pytest.mark.parametrize("wire", ["[]", "{}", '{"subject": 1}', "not json"])
def test_malformed_comparison_is_refused(tmp_path: Path, wire: str) -> None:
    inputs = _comparison_inputs(tmp_path)
    Path(inputs["comparison"]).write_text(wire, encoding="utf-8")

    with pytest.raises(ValidationError, match="comparison"):
        controls.MomentumControls(mode="compare", **inputs)


def _bad_archive(path: Path, kind: str) -> None:
    import numpy as np

    if kind == "npy":
        with path.open("wb") as handle:
            np.save(handle, np.zeros(3))
    elif kind == "empty":
        path.write_bytes(b"")
    else:
        t = {"2d": np.zeros((3, 2)), "column": np.zeros((3, 1)), "0d": np.float64(1)}
        np.savez(path, t=t[kind])


@pytest.mark.parametrize("kind", ["2d", "column", "0d", "npy", "empty"])
def test_malformed_pose_archive_is_a_contract_error(tmp_path: Path, kind: str) -> None:
    path = tmp_path / "bad.npz"
    _bad_archive(path, kind)
    payload = _payload(tmp_path, "payload.json", _CLOCK)

    with pytest.raises(ValidationError, match="pose must be"):
        controls.MomentumControls(pose=str(path), payload=payload)


def test_oversized_payload_time_is_a_contract_error(tmp_path: Path) -> None:
    payload = tmp_path / "huge.json"
    payload.write_text('{"frames": [{"time": 1' + "0" * 400 + "}]}", encoding="utf-8")

    with pytest.raises(ValidationError, match="frames"):
        controls.MomentumControls(pose=_pose(tmp_path, [0.0]), payload=str(payload))


def test_missing_renderer_names_the_dependency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def absent(name: str) -> Any:
        raise ModuleNotFoundError(name=name)

    monkeypatch.setattr(controls.importlib, "import_module", absent)

    with pytest.raises(RuntimeError, match="renderer is not installed"):
        controls.run(controls.MomentumControls(), tmp_path)


def test_contract_exposes_every_control() -> None:
    contract = momentum_visuals_contract()

    assert contract.tool_id == TOOL_ID
    properties = contract.input_schema["properties"]
    assert isinstance(properties, dict)
    assert set(properties) == set(controls.MomentumControls.model_fields)
    assert set(contract.ui_hints.fields) == set(controls.MomentumControls.model_fields)


def test_cli_has_a_flag_for_every_control(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeRenderer()
    monkeypatch.setattr(controls, "render", fake)
    monkeypatch.setenv(controls.OUTPUT_ENV, str(tmp_path))
    flags = {o for a in cli.build_parser()._actions for o in a.option_strings}

    cli.main(["--mode", "compare", "--views", "torus", "gears", "--scale", "0.5"])

    assert {
        "--" + name.replace("_", "-") for name in controls.MomentumControls.model_fields
    } <= flags
    assert fake.calls[0].views == ["torus", "gears"]
    assert fake.calls[0].scale == 0.5


def test_mcp_tool_shares_the_contract_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.sim_run.mcp import SimulationMcpServer

    fake = FakeRenderer()
    monkeypatch.setattr(controls, "render", fake)
    monkeypatch.setenv(controls.OUTPUT_ENV, str(tmp_path))
    server = SimulationMcpServer(results_root=tmp_path / "sim")

    spec = next(s for s in server.tool_specs() if s["name"] == "render_momentum")
    result = server.invoke_tool("render_momentum", {"views": ["torus"]})

    assert set(controls.MomentumControls.model_fields) <= set(
        spec["inputSchema"]["properties"]
    )
    assert "contact_sheet.png" in result["content"][0]["text"]
    assert fake.calls[0].views == ["torus"]


def test_api_serves_the_contract_and_a_runner() -> None:
    pytest.importorskip("fastapi")
    from src.api.routes import tool_contract_runs, tool_contracts

    assert tool_contracts.get_tool_contract(TOOL_ID).tool_id == TOOL_ID
    assert TOOL_ID in tool_contract_runs._RUNNER_REGISTRY.tools()
