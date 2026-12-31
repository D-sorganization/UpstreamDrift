"""Owner showcase driver (GCV-19, #11725): validation, layout, manifest, smoke."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from tests.fixtures.synthetic_render_build import synthetic_build

from scripts import render_forces_showcase as rfs

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

ROOT = Path(__file__).resolve().parents[2]
SPEC = ROOT / "docs/development/full_body_models/full_body_spec_anthro_driver.json"


def _fake_pinocchio(monkeypatch: pytest.MonkeyPatch, *, with_rnea: bool = True) -> None:
    """Put a synthetic ``pinocchio`` in ``sys.modules`` (no install needed in CI)."""
    module = ModuleType("pinocchio")
    if with_rnea:
        module.rnea = lambda *_a: np.zeros(1)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pinocchio", module)


@pytest.fixture(autouse=True)
def _pinocchio_present(monkeypatch: pytest.MonkeyPatch) -> None:
    """The strict-audit clip is testable with or without a real Pinocchio install."""
    _fake_pinocchio(monkeypatch)


def _tiny_bundle(path: Path, steps: int = 40) -> Path:
    import json as _json

    from src.shared.python.motion_matching.same_input import InputBundle

    spec_bytes = SPEC.read_bytes()
    names = tuple(_json.loads(spec_bytes)["coordinate_order"])
    q = np.zeros((steps + 1, len(names)))
    bundle = InputBundle(
        spec_bytes=spec_bytes,
        coordinate_order=names,
        dt_s=0.001,
        q0=q[0],
        v0=q[0],
        efforts=np.zeros((steps, len(names))),
        reference_q=q,
        reference_v=q.copy(),
        reference_engine="mujoco",
    )
    bundle.save(path)
    return path


def test_default_output_dir_is_the_owner_folder() -> None:
    args = rfs.build_parser().parse_args(["--swing", "driver=x.npz"])
    assert args.out == Path("~/Videos/Parity Audit/forces_and_impact/")
    assert rfs.resolve_out_dir(args.out).is_absolute()
    assert "~" not in str(rfs.resolve_out_dir(args.out))


@pytest.mark.parametrize(
    "argv, fragment",
    [
        (["--capture", "capture-Z", "--swing", "d=x.npz"], "capture"),
        (["--swing", "nonsense"], "NAME=PATH"),
        (["--swing", "d=x.npz", "--engines", "bogus"], "unknown engine"),
        (["--swing", "d=x.npz", "--clips", "nope"], "unknown clip"),
        (["--swing", "d=x.npz", "--size", "big"], "size"),
        (["--swing", "d=x.npz", "--speeds", "0"], "speeds"),
    ],
)
def test_invalid_arguments_are_rejected(
    argv: list[str], fragment: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "x.npz").write_bytes(b"x")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match=fragment):
        rfs.plan_from_args(rfs.build_parser().parse_args(argv))


def test_missing_bundle_fails_clearly(tmp_path: Path) -> None:
    argv = ["--swing", f"d={tmp_path / 'absent.npz'}", "--out", str(tmp_path)]
    with pytest.raises(FileNotFoundError, match="absent.npz"):
        rfs.plan_from_args(rfs.build_parser().parse_args(argv))


def test_main_reports_missing_bundle_without_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = rfs.main(["--swing", f"d={tmp_path / 'absent.npz'}", "--out", str(tmp_path)])
    assert code == 2
    assert "absent.npz" in capsys.readouterr().err


def test_clip_kinds_follow_the_issue_layout() -> None:
    kinds = rfs.CLIP_KINDS
    assert list(kinds) == ["clean", "club_forces", "grf"]
    assert kinds["clean"].overlays is False and kinds["clean"].grip is False
    assert kinds["club_forces"].grip is True
    assert kinds["club_forces"].views == ("hands_closeup",)
    assert kinds["grf"].views == ("face_on", "down_the_line")
    assert rfs.HQ_SIZE == (1280, 720) and rfs.FPS == 60 and rfs.CRF <= 18


def test_unavailable_engine_fails_unless_skipping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = tmp_path / "b.npz"
    bundle.write_bytes(b"x")
    monkeypatch.setattr(
        rfs, "engine_unavailable_reason", lambda e: "no such engine here"
    )
    argv = [
        "--swing",
        f"d={bundle}",
        "--out",
        str(tmp_path / "o"),
        "--engines",
        "mujoco",
    ]
    plan = rfs.plan_from_args(rfs.build_parser().parse_args(argv))
    with pytest.raises(rfs.EngineUnavailableError, match="no such engine here"):
        rfs.check_engines(plan)
    assert rfs.main(argv) == 1
    skip = rfs.plan_from_args(
        rfs.build_parser().parse_args([*argv, "--skip-unavailable"])
    )
    assert rfs.check_engines(skip) == {"mujoco": "no such engine here"}


def test_run_lays_out_directories_and_manifest(tmp_path: Path) -> None:
    from src.tools.native_viewer_export.core import ExportResult

    bundle = tmp_path / "b.npz"
    bundle.write_bytes(b"x")
    calls = []

    def fake_runner(job, settings, **_kw):  # noqa: ANN001, ANN202
        calls.append((job, settings))
        job.out_dir.mkdir(parents=True, exist_ok=True)
        clip = job.out_dir / f"{job.swing}_mujoco_face_on_1x.mp4"
        clip.write_bytes(b"mp4")
        return [
            ExportResult(
                "mujoco",
                {"face_on_1x": clip},
                3,
                None,
                (),
                {"_1x": 3},
                model_provenance=synthetic_build("mujoco", bundle),
            )
        ]

    out = tmp_path / "o"
    argv = ["--swing", f"driver={bundle}", "--out", str(out), "--engines", "mujoco"]
    plan = rfs.plan_from_args(rfs.build_parser().parse_args(argv))
    manifest_path = rfs.run_showcase(plan, runner=fake_runner)

    for sub in ("clean", "club_forces", "grf"):
        assert (out / sub).is_dir()
    assert {c[0].out_dir.name for c in calls} == {"clean", "club_forces", "grf"}
    by_kind = {c[0].out_dir.name: c[1] for c in calls}
    assert by_kind["clean"].overlays is False
    assert by_kind["club_forces"].grip is True
    assert by_kind["grf"].overlays is True and by_kind["grf"].grip is False
    assert all(
        s.width == 1280 and s.height == 720 and s.fps == 60 for s in by_kind.values()
    )

    manifest = json.loads(manifest_path.read_text())
    assert manifest["schema"] == rfs.MANIFEST_SCHEMA
    assert manifest["capture"] == "capture-A"
    assert manifest["swings"] == ["driver"]
    assert manifest["encoding"]["crf"] <= 18
    assert str(tmp_path) not in json.dumps(manifest["swings"])
    clip = manifest["clips"][0]
    assert clip["model_provenance"] == synthetic_build("mujoco", bundle)
    assert clip["kind"] in rfs.CLIP_KINDS and clip["status"] == "rendered"
    assert clip["files"] == [f"{clip['kind']}/capture-A_driver_mujoco_face_on_1x.mp4"]


def test_impact_card_is_no_longer_a_known_gap() -> None:
    assert not any("impact parameter card" in gap for gap in rfs.KNOWN_GAPS)
    assert not any("inset plot" in gap for gap in rfs.KNOWN_GAPS)
    assert rfs.KNOWN_GAPS == ()


def _plan(kinds: tuple[str, ...]) -> rfs.ShowcasePlan:
    return rfs.ShowcasePlan(
        "capture-A",
        {},
        ("mujoco",),
        Path("o"),
        kinds,
        rfs.HQ_SIZE,
        (1.0,),
        False,
        False,
    )


def test_inset_strip_follows_the_overlay_clip_kinds() -> None:
    plan = _plan(tuple(rfs.CLIP_KINDS))
    assert rfs.settings_for(plan, "clean").inset_strip is False
    grf = rfs.settings_for(plan, "grf")
    assert grf.inset_strip is True and grf.grip is False  # GRF strip
    club = rfs.settings_for(plan, "club_forces")
    assert club.inset_strip is True and club.grip is True  # grip strip


def test_manifest_records_the_strip_or_the_unavailable_reason(tmp_path: Path) -> None:
    from src.tools.native_viewer_export.core import ExportResult

    bundle = tmp_path / "b.npz"
    bundle.write_bytes(b"x")
    record = {"kind": "grf", "samples": 600, "panels": []}

    def fake_runner(job, settings, **_kw):  # noqa: ANN001, ANN202
        strips: dict[str, dict[str, Any] | str] = {
            "grf": record,
            "club_forces": "grip strip unavailable: the grip overlay is not enabled",
        }
        return [ExportResult("mujoco", {}, 3, inset_strip=strips.get(job.out_dir.name))]

    argv = ["--swing", f"d={bundle}", "--out", str(tmp_path / "o")]
    plan = rfs.plan_from_args(rfs.build_parser().parse_args(argv))
    manifest = json.loads(rfs.run_showcase(plan, runner=fake_runner).read_text())
    by_kind = {c["kind"]: c for c in manifest["clips"]}
    assert by_kind["grf"]["inset_strip"] == record
    assert "not enabled" in by_kind["club_forces"]["inset_strip"]
    assert "inset_strip" not in by_kind["clean"]
    assert manifest["known_gaps"] == []


def test_impact_card_setting_follows_the_overlay_clip_kinds() -> None:
    plan = rfs.ShowcasePlan(
        "capture-A",
        {},
        ("mujoco",),
        Path("o"),
        tuple(rfs.CLIP_KINDS),
        rfs.HQ_SIZE,
        (1.0,),
        False,
        False,
    )
    assert rfs.settings_for(plan, "clean").impact_card is False
    assert rfs.settings_for(plan, "grf").impact_card is True
    assert rfs.settings_for(plan, "club_forces").impact_card is True


def test_manifest_carries_the_card_or_the_unavailable_reason(tmp_path: Path) -> None:
    from src.tools.native_viewer_export.core import ExportResult

    bundle = tmp_path / "b.npz"
    bundle.write_bytes(b"x")
    card = {"units": "mph", "rows": [{"key": "clubhead_speed", "value": 99.0}]}

    def fake_runner(job, settings, **_kw):  # noqa: ANN001, ANN202
        record = card if job.out_dir.name == "grf" else "no club in model"
        return [ExportResult("mujoco", {}, 3, impact_card=record)]

    out = str(tmp_path / "o")
    argv = ["--swing", f"d={bundle}", "--out", out, "--clips", "grf,clean"]
    plan = rfs.plan_from_args(rfs.build_parser().parse_args(argv))
    manifest = json.loads(rfs.run_showcase(plan, runner=fake_runner).read_text())
    by_kind = {c["kind"]: c for c in manifest["clips"]}
    assert by_kind["grf"]["impact_card"] == card
    assert by_kind["clean"]["impact_card"] == "no club in model"
    assert not any("impact parameter card" in g for g in manifest["known_gaps"])


def test_skipped_engine_is_recorded_not_zero(tmp_path: Path) -> None:
    from src.tools.native_viewer_export.core import ExportResult

    bundle = tmp_path / "b.npz"
    bundle.write_bytes(b"x")

    def fake_runner(job, settings, **_kw):  # noqa: ANN001, ANN202
        return [ExportResult("mujoco", {}, 0, skipped_reason="gl missing")]

    argv = ["--swing", f"d={bundle}", "--out", str(tmp_path / "o"), "--clips", "clean"]
    plan = rfs.plan_from_args(rfs.build_parser().parse_args(argv))
    manifest = json.loads(rfs.run_showcase(plan, runner=fake_runner).read_text())
    assert manifest["clips"][0]["status"] == "unavailable"
    assert manifest["clips"][0]["reason"] == "gl missing"
    assert manifest["clips"][0]["files"] == []


def test_smoke_renders_a_tiny_clean_clip(tmp_path: Path) -> None:
    mujoco = pytest.importorskip("mujoco")
    os.environ.setdefault("MUJOCO_GL", "egl")
    bundle = _tiny_bundle(tmp_path / "b.npz")
    out = tmp_path / "o"
    argv = [
        "--swing", f"driver={bundle}", "--out", str(out), "--engines", "mujoco",
        "--clips", "clean", "--size", "160x120", "--speeds", "1",
        "--no-impact-clip", "--skip-unavailable",
    ]  # fmt: skip
    plan = rfs.plan_from_args(rfs.build_parser().parse_args(argv))
    if "mujoco" in rfs.check_engines(plan):
        pytest.skip("mujoco backend unavailable")
    manifest_path = rfs.run_showcase(plan)
    manifest = json.loads(manifest_path.read_text())
    clip = manifest["clips"][0]
    if clip["status"] == "unavailable":
        pytest.skip(f"no usable GL context: {clip['reason']}")
    assert clip["status"] == "rendered"
    pin = clip["model_provenance"]
    assert pin["spec_sha256"] == hashlib.sha256(SPEC.read_bytes()).hexdigest()
    digest = hashlib.sha256(bundle.read_bytes()).hexdigest()
    assert pin["spec_path"] == f"bundle:sha256:{digest}#spec"
    assert pin["engine_version"] == mujoco.mj_versionString()
    assert pin["build_settings"]["modern_grip"] is True
    assert len(pin["build_settings"]["effective_spec_sha256"]) == 64
    assert str(tmp_path) not in json.dumps(pin)
    files = [out / f for f in clip["files"]]
    assert files and all(f.is_file() and f.stat().st_size > 0 for f in files)
    assert all(f.parent.name == "clean" for f in files)


# --------------------------------------------------------------------------- #
# #16117 — club_forces runs the strict Pinocchio ZTCF/ZVCF audit, the rest does not
# --------------------------------------------------------------------------- #

STRICT_PLAN_KINDS = ("clean", "grf", "club_forces")


def _strict_plan(tmp_path: Path, kinds: tuple[str, ...] = STRICT_PLAN_KINDS) -> Any:
    bundle = tmp_path / "b.npz"
    bundle.write_bytes(b"x")
    argv = [
        "--swing",
        f"driver={bundle}",
        "--out",
        str(tmp_path / "o"),
        "--clips",
        ",".join(kinds),
    ]
    return rfs.plan_from_args(rfs.build_parser().parse_args(argv))


def _strict_clip_feed(options: Any) -> Any:
    """The feed ``build_overlay_feed`` yields for ``options`` (#16057 wiring).

    The strict branch replaces ``extra_arrows``/``extra_legend`` with the
    null-space feed's own, so the legend is the observable marker.
    """
    from src.tools.native_viewer_export.nullspace_ztcf_3d_feed import LEGEND
    from src.tools.native_viewer_export.overlay_feed import OverlayFeed

    if options is not None and options.nullspace_ztcf:
        return OverlayFeed(
            frame_at=lambda _i: None,
            extra_arrows=lambda _i: (),
            extra_legend=f"{LEGEND} | gain 1.0",
        )
    return OverlayFeed(frame_at=lambda _i: None)


class _Exporter:
    """``run_export`` stand-in: builds the overlay feed, then reports one clip.

    Mirrors the real runner, which renders the clip *without* overlays when the
    factory raises ``BackendUnavailable`` (``runner.run_export``); the showcase
    must notice that substitution instead of recording the clip as audited.
    """

    def __init__(self, feed_of: Any = _strict_clip_feed) -> None:
        self.feed_of = feed_of
        self.options: dict[str, Any] = {}
        self.rendered: list[str] = []

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import src.tools.native_viewer_export.overlay as overlay

        monkeypatch.setattr(overlay, "build_overlay_feed", self._build)

    def _build(self, _swing: Any, _engine: str, **kw: Any) -> Any:
        self.options.setdefault(self.rendered[-1], kw.get("options"))
        return self.feed_of(kw.get("options")), (0.0, 0.0, 1.0)

    def __call__(self, job: Any, settings: Any, **kw: Any) -> list[Any]:
        from src.tools.native_viewer_export.core import BackendUnavailable, ExportResult

        self.rendered.append(job.out_dir.name)
        try:
            if settings.overlays:
                kw["overlay_factory"](object(), "mujoco")
        except BackendUnavailable:
            pass  # run_export: log a warning, render the clip without overlays
        return [ExportResult("mujoco", {}, 3)]


def test_only_club_forces_requests_the_strict_audit() -> None:
    assert rfs.CLIP_KINDS["club_forces"].strict_audit is True
    assert rfs.CLIP_KINDS["clean"].strict_audit is False
    assert rfs.CLIP_KINDS["grf"].strict_audit is False


def test_club_forces_requests_the_audit_and_the_manifest_records_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.tools.native_viewer_export.overlay import OverlayOptions

    exporter = _Exporter()
    exporter.install(monkeypatch)
    plan = _strict_plan(tmp_path)
    manifest = json.loads(rfs.run_showcase(plan, runner=exporter).read_text())

    assert rfs.MANIFEST_SCHEMA == manifest["schema"] == "forces-showcase-manifest/v2"
    # clean carries no overlays at all, grf keeps its previous (unrequested) feed
    assert list(exporter.options) == ["grf", "club_forces"]
    assert exporter.options["grf"] is None
    asked = exporter.options["club_forces"]
    assert isinstance(asked, OverlayOptions)
    assert asked.nullspace_ztcf is True
    assert asked.ztcf_zvcf_hand_force is False  # never the #15685 stand-in
    by_kind = {c["kind"]: c for c in manifest["clips"]}
    assert by_kind["club_forces"]["strict_audit"] is True
    assert by_kind["grf"]["strict_audit"] is False
    assert by_kind["clean"]["strict_audit"] is False


def test_club_forces_without_the_audit_is_never_recorded_as_audited(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A strict clip that rendered from a non-strict feed is refused, not recorded."""
    from src.tools.native_viewer_export.overlay_feed import OverlayFeed

    exporter = _Exporter(feed_of=lambda _options: OverlayFeed(frame_at=lambda _i: None))
    exporter.install(monkeypatch)
    with pytest.raises(rfs.StrictAuditError, match="strict Pinocchio"):
        rfs.run_showcase(_strict_plan(tmp_path, ("club_forces",)), runner=exporter)
    assert not (tmp_path / "o" / "manifest_capture-A.json").exists()


def test_club_forces_without_the_overlay_feed_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The runner's overlay-less fallback is not accepted for a strict clip."""

    def raise_unavailable(_options: Any) -> Any:
        from src.tools.native_viewer_export.core import BackendUnavailable

        raise BackendUnavailable("no usable GL context for the overlay source")

    exporter = _Exporter(feed_of=raise_unavailable)
    exporter.install(monkeypatch)
    with pytest.raises(rfs.StrictAuditError, match="no usable GL context"):
        rfs.run_showcase(_strict_plan(tmp_path, ("club_forces",)), runner=exporter)


def test_club_forces_refuses_a_kinematic_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The strict feed's own refusal reaches the caller; the run does not continue."""

    def refuse(_options: Any) -> Any:
        raise ValueError(
            "Strict ZTCF/ZVCF requires a dynamics bundle with efforts; "
            "kinematic replay is refused (run the kinetic match first)."
        )

    exporter = _Exporter(feed_of=refuse)
    exporter.install(monkeypatch)
    with pytest.raises(ValueError, match="kinetic match"):
        rfs.run_showcase(_strict_plan(tmp_path, ("club_forces",)), runner=exporter)
    assert not (tmp_path / "o" / "manifest_capture-A.json").exists()


def test_run_stops_before_rendering_without_pinocchio_rnea(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_pinocchio(monkeypatch, with_rnea=False)
    exporter = _Exporter()
    with pytest.raises(rfs.StrictAuditError, match="rnea"):
        rfs.run_showcase(_strict_plan(tmp_path), runner=exporter)
    assert exporter.rendered == []  # nothing was even attempted


def test_clean_and_grf_run_without_pinocchio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The audit is club_forces-only: the other clips stay renderable (#16117)."""
    _fake_pinocchio(monkeypatch, with_rnea=False)
    exporter = _Exporter()
    exporter.install(monkeypatch)
    plan = _strict_plan(tmp_path, ("clean", "grf"))
    manifest = json.loads(rfs.run_showcase(plan, runner=exporter).read_text())
    assert [c["strict_audit"] for c in manifest["clips"]] == [False, False]


def test_skipped_engine_does_not_claim_the_audit(tmp_path: Path) -> None:
    from src.tools.native_viewer_export.core import ExportResult

    def skipped(job: Any, settings: Any, **_kw: Any) -> list[Any]:
        return [ExportResult("mujoco", {}, 0, skipped_reason="gl missing")]

    plan = _strict_plan(tmp_path, ("club_forces",))
    manifest = json.loads(rfs.run_showcase(plan, runner=skipped).read_text())
    clip = manifest["clips"][0]
    assert clip["status"] == "unavailable" and clip["strict_audit"] is False


def test_main_reports_a_missing_strict_audit_without_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _fake_pinocchio(monkeypatch, with_rnea=False)
    bundle = tmp_path / "b.npz"
    bundle.write_bytes(b"x")
    monkeypatch.setattr(rfs, "engine_unavailable_reason", lambda _e: None)
    code = rfs.main(
        [
            "--swing",
            f"driver={bundle}",
            "--out",
            str(tmp_path / "o"),
            "--clips",
            "club_forces",
        ]
    )
    assert code == 1
    err = capsys.readouterr().err
    assert "pinocchio" in err and "Traceback" not in err
