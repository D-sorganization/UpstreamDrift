"""Strict exporter wiring is enforced at the ``run_export`` entry point (#16109).

These tests exercise the normal ``native_viewer_export`` entry point rather than
stubbing the exporter: the real ``run_export`` orchestration resolves the bundle
spec and the ISP payload itself, so a strict run can only pass on wiring the
exporter actually observed.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.motion_matching.same_input import InputBundle
from src.tools.native_viewer_export.core import ExportSettings
from src.tools.native_viewer_export.runner import ExportJob, run_export
from src.tools.native_viewer_export.swing_planes import PlaneOverlaySettings
from src.tools.qc_gates.export_wiring import ExporterWiring
from src.tools.qc_gates.strict_wiring import StrictWiringConfig, StrictWiringError
from tests.unit.tools.native_viewer_export.test_runner_cli import (
    COORDS,
    _Backend,
    _bundle,
    _Writer,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

MODERN_SUBJECT = {
    "hand_visual_backend": "skinned_human",
    "body_visual_backend": "skinned_cc0",
}


def _modern_bundle() -> InputBundle:
    """The reference bundle carrying a ``skinned_hand_wrists`` modern spec."""
    spec = {
        "coordinate_order": list(COORDS),
        "subject": MODERN_SUBJECT,
        "spec_revision": {"version": 1, "configuration": "skinned_hand_wrists"},
    }
    return replace(_bundle(), spec_bytes=json.dumps(spec).encode())


def _saved(tmp_path: Path, bundle: InputBundle) -> Path:
    path = tmp_path / "b.npz"
    bundle.save(path)
    return path


def _settings(**overrides: Any) -> ExportSettings:
    base: dict[str, Any] = {"width": 32, "height": 32, "fps": 20, "speeds": (1.0,)}
    return ExportSettings(**{**base, **overrides})


def _strict_pass_wiring() -> ExporterWiring:
    return ExporterWiring(
        config=StrictWiringConfig(strict_wiring=True),
        hand_load_objective="min_cancellation",
        isp_3d_overlay=True,
        rnea_checker=lambda: object(),
    )


def _run(tmp_path: Path, bundle: InputBundle, settings: ExportSettings, **kw: Any):
    backend = _Backend("drake")
    return run_export(
        ExportJob(_saved(tmp_path, bundle), tmp_path / "o", "d", "Driver", ("drake",)),
        settings,
        lambda engine: backend,
        lambda swing, engine: (None, (0.5, 0.0, 0.9)),
        _Writer,
        **kw,
    )


def test_strict_export_rejects_legacy_capsule_grip(tmp_path: Path) -> None:
    """Item 1: the entry point aborts on the legacy-grip fallback (#16104 shipped this reachable)."""
    with pytest.raises(StrictWiringError, match="capsule"):
        _run(tmp_path, _bundle(), _settings(), wiring=_strict_pass_wiring())


def test_strict_export_rejects_a_norm_share_objective(tmp_path: Path) -> None:
    """Item 1: the observed objective comes from the caller, never from the config default."""
    wiring = replace(_strict_pass_wiring(), hand_load_objective="norm_share")
    with pytest.raises(StrictWiringError, match="min_cancellation"):
        _run(
            tmp_path,
            _modern_bundle(),
            _settings(swing_planes=PlaneOverlaySettings()),
            wiring=wiring,
        )


def test_strict_export_rejects_missing_exporter_wiring(tmp_path: Path) -> None:
    """Item 2: a bare strict config observing nothing can never return a clean verdict."""
    bare = ExporterWiring(config=StrictWiringConfig(strict_wiring=True))
    with pytest.raises(StrictWiringError, match="Missing"):
        _run(
            tmp_path,
            _modern_bundle(),
            _settings(swing_planes=PlaneOverlaySettings()),
            wiring=bare,
        )
    partial = replace(bare, hand_load_objective="min_cancellation")
    with pytest.raises(StrictWiringError, match="isp_3d_overlay"):
        _run(
            tmp_path,
            _modern_bundle(),
            _settings(swing_planes=PlaneOverlaySettings()),
            wiring=partial,
        )


def test_strict_export_rejects_an_absent_isp_payload(tmp_path: Path) -> None:
    """The ISP scene handle is observed from ``settings.swing_planes``, not echoed."""
    with pytest.raises(StrictWiringError, match="isp_scene"):
        _run(tmp_path, _modern_bundle(), _settings(), wiring=_strict_pass_wiring())


def test_strict_export_passes_on_observed_modern_wiring(tmp_path: Path) -> None:
    results = _run(
        tmp_path,
        _modern_bundle(),
        _settings(swing_planes=PlaneOverlaySettings()),
        wiring=_strict_pass_wiring(),
    )
    assert [r.engine for r in results] == ["drake"]
    assert not results[0].skipped


def test_export_without_strict_wiring_is_unchanged(tmp_path: Path) -> None:
    """The gate is opt-in; the pre-#16109 fail-open baseline stays renderable when not asked for."""
    results = _run(tmp_path, _bundle(), _settings())
    assert not results[0].skipped


@pytest.mark.parametrize(
    "field,value",
    [
        ("config", "strict"),
        ("hand_load_objective", 2),
        ("isp_3d_overlay", "yes"),
    ],
)
def test_exporter_wiring_rejects_malformed_observation(field: str, value: Any) -> None:
    with pytest.raises(TypeError, match=field):
        ExporterWiring(**{field: value})  # type: ignore[arg-type]


def test_cli_passes_strict_wiring_to_the_exporter(monkeypatch, tmp_path: Path) -> None:
    """``--strict-wiring`` reaches the gate: the module has no other caller (#16109)."""
    from src.tools.native_viewer_export import cli

    seen: dict[str, Any] = {}

    def _capture(job, settings, **kwargs):
        seen.update(kwargs)
        return []

    monkeypatch.setattr(cli, "run_export", _capture)
    rc = cli.main(
        [
            "--bundle",
            str(tmp_path / "b.npz"),
            "--out",
            str(tmp_path / "o"),
            "--swing",
            "driver",
            "--strict-wiring",
        ]
    )
    assert rc == 1
    wiring = seen["wiring"]
    assert isinstance(wiring, ExporterWiring)
    assert wiring.config is not None and wiring.config.strict_wiring is True


def test_cli_defaults_to_no_strict_wiring(monkeypatch, tmp_path: Path) -> None:
    from src.tools.native_viewer_export import cli

    seen: dict[str, Any] = {}

    def _capture(job, settings, **kwargs):
        seen.update(kwargs)
        return []

    monkeypatch.setattr(cli, "run_export", _capture)
    cli.main(
        [
            "--bundle",
            str(tmp_path / "b.npz"),
            "--out",
            str(tmp_path / "o"),
            "--swing",
            "driver",
        ]
    )
    assert seen["wiring"] is None


def test_cli_reports_strict_wiring_abort_as_an_error(
    monkeypatch, tmp_path: Path, capsys
):
    """A strict abort exits with a message instead of a traceback (#16109)."""
    from src.tools.native_viewer_export import cli

    def _abort(job, settings, **kwargs):
        raise StrictWiringError("Legacy or unsupported hand_visual_backend 'capsule'")

    monkeypatch.setattr(cli, "run_export", _abort)
    rc = cli.main(
        [
            "--bundle",
            str(tmp_path / "b.npz"),
            "--out",
            str(tmp_path / "o"),
            "--swing",
            "driver",
            "--strict-wiring",
        ]
    )
    assert rc == 2 and "capsule" in capsys.readouterr().err
