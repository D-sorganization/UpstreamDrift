"""Characterization of the MJX trajectory optimisation CLI ``main`` (#15029).

JAX and the knot optimiser are replaced by fakes before the script is loaded, so these
tests run without the MJX environment and pin every settings field, log line, saved
array and receipt input of the diagnose and optimise paths.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parents[3]
_SCRIPT = _ROOT / "docs/development/full_body_models/evidence/ground_support"
_SCRIPT = _SCRIPT / "mjx_trajectory_optimisation.py"
_OPTIMISER = (
    "src.engines.physics_engines.mujoco.python.motion_matching.mjx_knot_optimiser"
)
_GOLDEN = (
    Path(__file__).with_name("fixtures") / "mjx_trajectory_optimisation_driver.json"
)
_FRAMES = 40


def _package() -> Any:
    times = np.arange(_FRAMES) * 0.01
    q_track = np.stack([np.sin(times + c) for c in range(5)], axis=1)
    targets = np.stack([np.cos(times * (m + 1)) for m in range(3)], axis=1)
    arrays = {
        "time_s": times,
        "q_track": q_track,
        "targets_m": np.repeat(targets[..., None], 3, 2),
    }
    return SimpleNamespace(
        arrays=arrays, meta={"baseline": {"replay_marker_rms_m": 0.0421}}
    )


def _optimiser(log: list[Any], package: Any, stop_reason: str) -> ModuleType:
    module = ModuleType(_OPTIMISER)
    constants = "ARMATURE_KG_M2 ROOT_VERTICAL_COORDINATE WELD_DAMPING_N_S_M"
    constants += " WELD_ROT_DAMPING_N_M_S WELD_ROT_STIFFNESS_N_M_RAD WELD_STIFFNESS_N_M"
    module.__dict__.update({n: 10.0 + k for k, n in enumerate(constants.split())})

    def diagnose(pkg: Any, settings: dict[str, Any]) -> Any:
        log.append(("diagnose", settings))
        markers = pkg.arrays["targets_m"] + 0.002
        markers[30:] = np.nan
        valid = np.ones(markers.shape[:2], bool)
        valid[:, 1] = False
        q_sim = pkg.arrays["q_track"] + 0.003
        peak = np.linspace(1.0, 5.0, _FRAMES)
        return SimpleNamespace(
            markers=markers, q_sim=q_sim, peak_qvel=peak, valid=valid,
            first_bad_frame=30, replay_marker_rms_m=0.0123,
        )  # fmt: skip

    def optimise(
        pkg: Any, settings: dict[str, Any], *, init_delta: Any, on_iteration: Any
    ) -> Any:
        shown = None if init_delta is None else np.asarray(init_delta).tolist()
        log.append(("optimise", settings, shown))
        for k, (total, objective) in enumerate(
            [(1.0, 4e-4), (0.9, 3e-4), (float("nan"), 2e-4), (0.8, 3.5e-4), (0.7, 1e-4)]
        ):
            delta = np.full((3, 2), 0.01 * (k + 1))
            on_iteration(k, delta, total, objective, pkg.arrays["q_track"] * (k + 1))
        return SimpleNamespace(
            stop_reason=stop_reason, q_best=pkg.arrays["q_track"] * 7,
            delta_best=np.full((3, 2), 0.05), best_replay_marker_rms_m=0.01,
        )  # fmt: skip

    def receipt(result: Any, args: dict[str, Any], **kw: Any) -> dict[str, Any]:
        shown = {k: str(v) if isinstance(v, Path) else v for k, v in args.items()}
        log.append(("receipt", shown, sorted(kw), kw["elapsed_s"]))
        return {"best": result.best_replay_marker_rms_m, "args": shown}

    def load(run: Path) -> Any:
        log.append(("load", str(run)))
        return package

    module.__dict__.update(
        KnotOptimisationSettings=lambda **kw: dict(kw),
        build_reference=lambda *a, **kw: None,
        diagnose_reference=diagnose,
        load_mjx_package=load,
        optimise_reference=optimise,
        optimisation_receipt=receipt,
    )
    return module


def _run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    extra: list[str],
    stop_reason: str = "iterations",
) -> dict[str, Any]:
    log: list[Any] = []
    fake_jax = ModuleType("jax")
    fake_jax.config = SimpleNamespace(update=lambda *a: log.append(("jax", *a)))  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "jax", fake_jax)
    monkeypatch.setitem(
        sys.modules, _OPTIMISER, _optimiser(log, _package(), stop_reason)
    )
    spec = importlib.util.spec_from_file_location("_mjx_opt_driver", _SCRIPT)
    assert spec is not None and spec.loader is not None
    driver = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, driver)
    spec.loader.exec_module(driver)
    savez = np.savez

    def recording_savez(path: Path, **arrays: Any) -> None:
        q_sum = round(float(np.sum(arrays.get("q", np.nan))), 9)
        log.append(("savez", Path(path).name, q_sum))
        savez(path, **arrays)

    monkeypatch.setattr(np, "savez", recording_savez)
    clock = iter(float(t) for t in range(100, 10_000, 7))
    monkeypatch.setattr(driver.time, "perf_counter", lambda: next(clock))
    with caplog.at_level(logging.INFO, logger="mjx_opt"):
        driver.main(["--run", str(tmp_path), *extra])
    arrays = {}
    for path in sorted(tmp_path.glob("*.npz")):
        with np.load(path) as npz:
            arrays[path.name] = {k: np.round(npz[k], 9).tolist() for k in npz.files}
    receipt = tmp_path / "mjx_optimisation_receipt.json"
    run = {
        "log": log,
        "messages": [r.getMessage() for r in caplog.records if r.name == "mjx_opt"],
        "arrays": arrays,
        "receipt": json.loads(receipt.read_text()) if receipt.exists() else None,
    }
    text = json.dumps(run).replace(str(tmp_path), "<run>").replace("NaN", '"nan"')
    return json.loads(text)


_CASES = {
    "diagnose": (["--diagnose", "--substeps", "3"], "iterations"),
    "optimise_defaults": ([], "iterations"),
    "optimise_snapshots": (
        [
            "--iterations",
            "4",
            "--snapshot-every",
            "2",
            "--name",
            "ref",
            "--horizon",
            "1.2",
        ],
        "non_finite_gradient",
    ),
}


@pytest.mark.parametrize("case", sorted(_CASES))
def test_main_matches_golden(
    case: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Settings, logs, saved arrays and the receipt of each CLI path are unchanged."""
    extra, stop_reason = _CASES[case]
    observed = _run(tmp_path, monkeypatch, caplog, extra, stop_reason)
    assert observed == json.loads(_GOLDEN.read_text(encoding="utf-8"))[case]


def test_warm_start_needs_the_same_knot_spacing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """``--init`` forwards the saved knots, and rejects a different knot spacing."""
    init = tmp_path / "init.npz"
    np.savez(init, delta_knots=np.full((3, 2), 0.25), knot_spacing_s=0.05)
    observed = _run(
        tmp_path, monkeypatch, caplog, ["--init", str(init), "--knot-spacing", "0.05"]
    )
    assert [entry[2] for entry in observed["log"] if entry[0] == "optimise"] == [
        [[0.25] * 2] * 3
    ]
    with pytest.raises(ValueError, match="different knot spacing"):
        _run(tmp_path, monkeypatch, caplog, ["--init", str(init)])
