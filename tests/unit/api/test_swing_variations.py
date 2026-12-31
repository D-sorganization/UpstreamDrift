"""Comparison transport, event alignment and flexible-shaft requests (#17878)."""

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.routes import swing_report

pytestmark = pytest.mark.unit
URL = "/api/v1/swing-variations/compare"


@pytest.fixture
def client() -> TestClient:
    app = FastAPI()
    app.include_router(swing_report.router, prefix="/api/v1")
    return TestClient(app)


@pytest.fixture
def request_data() -> dict[str, Any]:
    golden = Path(__file__).parents[1] / "swing_comparison/fixtures/variation_v1.json"
    bundles = []
    for name, duration in (("fast", 1), ("base", 2), ("preview", 2)):
        doc = json.loads(golden.read_text(encoding="utf-8"))
        doc.update(bundle_id=name, arc_length_scale=1.0)
        if name != "preview":
            doc.update(validity="model_dependent", achieved_chs_mph=125 / duration)
            for row in doc["samples"]:
                row.update(
                    time_s=3 + duration * row["phase"],
                    shaft_q=[row["phase"]],
                    loads={"joint_torques_nm": [-10 * row["phase"] / duration]},
                )
        bundles.append(doc)
    return {
        "collection": {
            "schema_version": "1.0",
            "baseline_id": "fixture-driver",
            "bundles": bundles,
        },
        "bundle_ids": ["base", "fast", "preview"],
    }


def test_axis_alignment_and_cli_match(
    client: TestClient,
    request_data: dict[str, Any],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    response = client.post(URL, json=request_data)
    assert response.status_code == 200
    data = response.json()
    assert data["phase"][50] == 0.5
    assert data["time_s"][50] == 1
    base, fast, preview = data["runs"]
    assert base["bundle_id"] == "base"
    assert fast["watermark"] == "FIXTURE DATA"
    assert fast["by_phase"]["body_q"][25] == [0.5, 0.1]
    assert fast["by_phase"]["shaft_q"][50] == base["by_phase"]["shaft_q"][50]
    assert base["by_time"]["shaft_q"][25] == [0.25]
    assert fast["by_time"]["shaft_q"][25] == [0.5]
    assert fast["by_time"]["joint_torques_nm"][50] == [-10]
    assert fast["by_time"]["joint_torques_nm"][51] is None
    assert fast["impact"]["time_s"] == pytest.approx(0.8)
    assert fast["top"]["phase"] == 0.5
    assert fast["peak_abs_torque_nm"] == [10]
    assert fast["achieved_chs_mph"] == 125
    assert preview["by_phase"]["shaft_q"] is preview["peak_abs_torque_nm"] is None

    from src.shared.python.swing_comparison.vary import main

    source = tmp_path / "set.json"
    source.write_text(json.dumps(request_data["collection"]), encoding="utf-8")
    main(["compare", str(source), *request_data["bundle_ids"]])
    assert json.loads(capsys.readouterr().out) == data


def test_failed_runs_remain_visible_without_channels(
    client: TestClient, request_data: dict[str, Any]
) -> None:
    for doc in request_data["collection"]["bundles"]:
        doc.update(
            validity="solver_failed",
            failure_reason="missed impact",
            samples=[],
            top_index=None,
            impact_index=None,
            achieved_chs_mph=None,
        )
    response = client.post(URL, json=request_data)
    assert response.status_code == 200
    data = response.json()
    assert data["time_s"] == []
    for run in data["runs"]:
        assert run["failure_reason"] == "missed impact"
        assert run["by_phase"] is run["by_time"] is run["top"] is None


@pytest.mark.parametrize(
    "ids", [[], ["base"], ["fast", "fast"], ["base", "../unknown"]]
)
def test_invalid_selection(
    client: TestClient, request_data: dict[str, Any], ids: list[str]
) -> None:
    request_data["bundle_ids"] = ids
    assert client.post(URL, json=request_data).status_code == 422


@pytest.mark.parametrize(
    "field,value",
    [
        ("baseline_id", "other"),
        ("shaft_model_id", "other"),
        ("bundle_id", "base"),
        ("validity", "solver_failed"),
        ("shaft_model", "rigid"),
    ],
)
def test_malformed_or_incompatible_set(
    client: TestClient, request_data: dict[str, Any], field: str, value: str
) -> None:
    request_data["collection"]["bundles"][0][field] = value
    assert client.post(URL, json=request_data).status_code == 422


def test_reject_response_amplification(
    client: TestClient, request_data: dict[str, Any]
) -> None:
    for doc in request_data["collection"]["bundles"]:
        for sample in doc["samples"]:
            sample["body_q"] = [1] * 5000
    assert client.post(URL, json=request_data).status_code == 422


def test_capped_before_parsing(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(swing_report, "MAX_HTTP_BODY_BYTES", 8)
    assert client.post(URL, content=b"not valid json").status_code == 413


def test_presets_and_sweeps(capsys: pytest.CaptureFixture[str]) -> None:
    from src.shared.python.swing_comparison.vary import main

    main(["plan", "--preset", "baseline", "125mph", "longer", "shorter"])
    specs = json.loads(capsys.readouterr().out)
    assert [s["arc_length_scale"] for s in specs] == [1, 1, 1.12, 0.88]
    assert specs[1]["target_chs_mph"] == 125
    assert all(s["shaft_model"] == "flexible" for s in specs)
    main(["plan", "--tempo", "0.9", "1.1", "--arc", "1", "1.1"])
    results = json.loads(capsys.readouterr().out)
    assert [(s["tempo_scale"], s["arc_length_scale"]) for s in results] == [
        (0.9, 1),
        (0.9, 1.1),
        (1.1, 1),
        (1.1, 1.1),
    ]


@pytest.mark.parametrize(
    "args",
    [
        ["--tempo", "nan"],
        ["--arc", "0"],
        ["--target-mph", "300"],
        ["--tempo", "1", "--target-mph", "125"],
        ["--preset", "longer", "--arc", "1"],
    ],
)
def test_bad_plan(args: list[str]) -> None:
    from src.shared.python.swing_comparison.vary import main

    with pytest.raises(SystemExit) as error:
        main(["plan", *args])
    assert error.value.code == 2


def test_vary_is_an_installed_command() -> None:
    import tomllib

    project = Path(__file__).parents[3] / "pyproject.toml"
    scripts = tomllib.loads(project.read_text(encoding="utf-8"))["project"]["scripts"]
    assert scripts["vary"] == "src.shared.python.swing_comparison.vary:main"


def test_preserve_endpoint_after_decimal_roundoff(
    client: TestClient, request_data: dict[str, Any]
) -> None:
    fast, base, _ = request_data["collection"]["bundles"]
    for doc, duration in ((fast, 0.3), (base, 1.5)):
        for row in doc["samples"]:
            row["time_s"] = (0.7 if doc is fast else 0.0) + row["phase"] * duration
    fast["samples"][0]["time_s"] = 0.7000000000000001
    response = client.post(URL, json=request_data)
    shaft = response.json()["runs"][1]["by_time"]["shaft_q"]
    assert shaft[20] == [1.0]
    assert shaft[21] is None


def test_common_clock_must_retain_distinct_samples(
    client: TestClient, request_data: dict[str, Any]
) -> None:
    for doc in request_data["collection"]["bundles"]:
        for i, row in enumerate(doc["samples"]):
            row["time_s"] = i * 5e-324
    assert client.post(URL, json=request_data).status_code == 422


def test_preset_count_obeys_the_sweep_limit(capsys: pytest.CaptureFixture[str]) -> None:
    from src.shared.python.swing_comparison.vary import main

    with pytest.raises(SystemExit) as error:
        main(["plan", "--preset", *(["baseline"] * 1025)])
    assert error.value.code == 2
    assert not capsys.readouterr().out
