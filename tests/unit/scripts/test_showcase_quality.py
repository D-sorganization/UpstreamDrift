"""Synthetic render admission checks. No capture data required."""

from dataclasses import asdict
import hashlib
import json

import numpy as np
import pytest

from scripts.showcase_frames.quality import SwingEvidence, check_swing, record_source

pytestmark = pytest.mark.unit


def fitted_bundle(
    path, club="driver", model="chain", populated=True, engine="synthetic"
):
    from src.shared.python.motion_matching.same_input.bundle import InputBundle

    spec = {
        "coordinate_order": ["bend", "hip"],
        "club": {"name": club, "shaft": {"model": model, "coordinates": ["bend"]}},
    }
    q = np.full((101, 2), 0.01 if populated else 0.0)
    InputBundle(
        spec_bytes=json.dumps(spec).encode(),
        coordinate_order=("bend", "hip"),
        dt_s=0.001,
        q0=q[0],
        v0=np.zeros(2),
        efforts=np.zeros((100, 2)),
        reference_q=q,
        reference_v=np.zeros_like(q),
        reference_engine=engine,
        provenance={"source_kind": "synthetic", "purpose": "unit test"},
    ).save(path)
    return path


def swing() -> SwingEvidence:
    return SwingEvidence(
        dt_s=0.001,
        shoulders_deg=np.array([[10, 5], [12, -2]]),
        grip_m=np.zeros((101, 3)),
        bend_deg=np.zeros(101),
        deflection_m=np.zeros(101),
        ball_m=np.array([0, 0, 0.06]),
        face_m=np.array([0, 0.021335, 0.06]),
        normal=np.array([0, -1, 0]),
        address_face_m=np.array([0, 0.05, 0.06]),
        tee_m=0.038665,
    )


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("shoulders_deg", [[-12, 0], [10, 0]], "protraction"),
        ("shoulders_deg", [[12, 0], [10, 25]], "elevation"),
        ("bend_deg", [0] * 100 + [35], "bend"),
        ("deflection_m", [0] * 100 + [0.22], "deflection"),
        (
            "grip_m",
            [[0, 0, 0]] * 50 + [[0.003, 0, 0]] + [[0, 0, 0]] * 50,
            "acceleration",
        ),
        ("grip_m", [[0, np.nan, 0]] * 101, "finite"),
        ("bend_deg", [0] * 100, "shape"),
        ("normal", [0, 1, 0], "contact"),
        ("address_face_m", [1, 0, 0], "address"),
        ("tee_m", 0.0, "tee"),
        ("dt_s", 0.0, "time"),
    ],
)
def test_blocks_bad_fit(field, value, reason):
    with pytest.raises(ValueError, match=reason):
        values = asdict(swing())
        values[field] = np.asarray(value) if isinstance(value, list) else value
        check_swing(SwingEvidence(**values))


def test_accepts_clean_fit():
    assert check_swing(swing())["peak_bend_deg"] == 0


def test_source_checked_by_content(tmp_path):
    path = tmp_path / "match.npz"
    path.write_bytes(b"first")
    registry = tmp_path / "sources.json"
    record_source(registry, "kinetics", "driver", path)
    record_source(registry, "features", "driver", path)
    first = registry.read_bytes()
    path.write_bytes(b"second")
    with pytest.raises(ValueError, match="source"):
        record_source(registry, "features", "driver", path)
    assert registry.read_bytes() == first
    record_source(registry, "features", "iron7", path)


def test_replay_preserves_fitted_bend_and_reorders():
    from scripts.showcase_frames.quality import fitted_track

    spec: dict[str, object] = {
        "club": {
            "name": "driver",
            "shaft": {"model": "chain", "coordinates": ["x", "z"]},
        },
        "coordinate_order": ["x", "z", "hip"],
    }
    track = np.array([[0.1, 0.2, 1.0], [0.12, 0.3, 1.1], [0.2, 0.4, 1.2]])
    result = fitted_track(spec, track, "driver", ["hip", "x", "z"])
    np.testing.assert_array_equal(result, track[:, [2, 0, 1]])
    with pytest.raises(ValueError, match="club"):
        fitted_track(spec, track, "iron7", ["hip", "x", "z"])
    with pytest.raises(ValueError, match="coordinate"):
        fitted_track(spec, track, "driver", ["hip", "hip", "x"])
    with pytest.raises(ValueError, match="shaft"):
        fitted_track(spec, np.zeros_like(track), "driver", ["hip", "x", "z"])
    with pytest.raises(ValueError, match="shaft"):
        fitted_track({"club": {"name": "driver"}}, track, "driver", ["hip", "x", "z"])


def test_rejects_ball_timeline_without_evidence(tmp_path):
    from scripts.showcase_frames.job import RenderJob, render
    import json

    for name in ("scene.py", "blender", "mesh_player.npz", "static_player.json"):
        (tmp_path / name).write_bytes(b"data")
    (tmp_path / "tl_player.json").write_text(
        json.dumps({"frames": [{"ball": [0, 0, 0.06]}]})
    )
    job = RenderJob(
        tmp_path / "blender", tmp_path / "scene.py", tmp_path, "player", "full", 8
    )
    with pytest.raises(ValueError, match="evidence"):
        render(job, run=lambda *a, **kw: pytest.fail("Launched without admission"))


def test_admission_binds_exact_files(tmp_path):
    from scripts.showcase_frames.quality import admit_timeline, seal_timeline
    import json

    bundle = tmp_path / "fit.npz"
    fitted_bundle(bundle)
    original = bundle.read_bytes()
    (tmp_path / "tl_test.json").write_text(
        json.dumps({"frames": [{"ball": [0, 0, 0.06]}]})
    )
    (tmp_path / "static_test.json").write_text("{}")
    mesh = tmp_path / "mesh_test.npz"
    mesh.write_bytes(b"data")
    seal_timeline(tmp_path, "test", "driver", bundle, swing())
    admit_timeline(tmp_path, "test")
    bundle.write_bytes(b"changed")
    with pytest.raises(ValueError, match="source"):
        admit_timeline(tmp_path, "test")
    bundle.write_bytes(original)
    mesh.write_bytes(b"changed")
    with pytest.raises(ValueError, match="mesh"):
        admit_timeline(tmp_path, "test")


def test_rejects_stale_frames(tmp_path):
    import json
    from scripts.showcase_frames.quality import seal_timeline, admit_timeline

    bundle = tmp_path / "fit.npz"
    fitted_bundle(bundle)
    (tmp_path / "tl_player.json").write_text(
        json.dumps({"frames": [{"ball": [0, 0, 0.06]}]})
    )
    (tmp_path / "static_player.json").write_text("{}")
    (tmp_path / "mesh_player.npz").write_bytes(b"new")
    frames = tmp_path / "fr_player" / "fo"
    frames.mkdir(parents=True)
    (frames / "00000.png").write_bytes(b"old")
    with pytest.raises(ValueError, match="frames"):
        seal_timeline(tmp_path, "player", "driver", bundle, swing())
        admit_timeline(tmp_path, "player")


@pytest.mark.parametrize(
    ("club", "z"), [("driver", 0.021335), ("iron7", 0.06), ("driver", 0.08)]
)
def test_timeline_must_show_checked_ball(tmp_path, club, z):
    import json
    from scripts.showcase_frames.quality import seal_timeline

    (tmp_path / "tl_s.json").write_text(json.dumps({"frames": [{"ball": [0, 0, z]}]}))
    for file in ("mesh_s.npz", "static_s.json", "fit.npz"):
        (tmp_path / file).write_bytes(b"data")
    with pytest.raises(ValueError, match="ball|tee"):
        seal_timeline(tmp_path, "s", club, tmp_path / "fit.npz", swing())


def render_files(work):
    (work / "tl_test.json").write_text(json.dumps({"frames": [{"ball": [0, 0, 0.06]}]}))
    (work / "static_test.json").write_text("{}")
    (work / "mesh_test.npz").write_bytes(b"synthetic mesh")
    return work / "fit.npz"


def render_inputs(work):
    return fitted_bundle(render_files(work))


def test_sealing_rejects_demo_archive(tmp_path):
    from scripts.showcase_frames.quality import seal_timeline

    bundle = render_files(tmp_path)
    np.savez(bundle, demo=np.zeros((101, 2)))
    with pytest.raises(ValueError, match="bundle"):
        seal_timeline(tmp_path, "test", "driver", bundle, swing())
    assert not (tmp_path / "motion_sources.json").exists()


@pytest.mark.parametrize("entry", ["seal", "admit"])
@pytest.mark.parametrize(
    "defect",
    ["rigid", "unpopulated", "wrong_club", "demo", "schema", "clock", "provenance"],
)
def test_public_admission_validates_bundle_contents(tmp_path, entry, defect):
    from scripts.showcase_frames.quality import admit_timeline, seal_timeline

    bundle = render_inputs(tmp_path)
    seal_timeline(tmp_path, "test", "driver", bundle, swing())
    fitted_bundle(
        bundle,
        club="iron7" if defect == "wrong_club" else "driver",
        model="rigid" if defect == "rigid" else "chain",
        populated=defect != "unpopulated",
        engine="demo" if defect == "demo" else "synthetic",
    )
    if defect in {"schema", "clock", "provenance"}:
        with np.load(bundle, allow_pickle=False) as archive:
            arrays = dict(archive)
        manifest = json.loads(str(arrays["manifest"]))
        if defect == "schema":
            manifest["schema"] = "unsupported"
        elif defect == "clock":
            manifest["dt_s"] = 0.002
            manifest["policy"]["effort_hold_dt_s"] = 0.002
        else:
            manifest["provenance"] = {}
        arrays["manifest"] = np.array(json.dumps(manifest))
        np.savez(bundle, **arrays)
    # Rebind every digest so identity checks alone cannot reject the substitute.
    digest = hashlib.sha256(bundle.read_bytes()).hexdigest()
    timeline = tmp_path / "tl_test.json"
    data = json.loads(timeline.read_text())
    data["motion"]["sha256"] = digest
    timeline.write_text(json.dumps(data))
    with np.load(tmp_path / "quality_test.npz", allow_pickle=False) as archive:
        quality = dict(archive)
    quality.update(
        source=digest, timeline=hashlib.sha256(timeline.read_bytes()).hexdigest()
    )
    np.savez(tmp_path / "quality_test.npz", **quality)
    (tmp_path / "motion_sources.json").unlink()
    with pytest.raises(ValueError, match="shaft|club|demo|schema|clock|provenance"):
        if entry == "seal":
            seal_timeline(tmp_path, "test", "driver", bundle, swing())
        else:
            admit_timeline(tmp_path, "test")
    assert not (tmp_path / "motion_sources.json").exists()


@pytest.mark.parametrize("entry", ["seal", "admit"])
@pytest.mark.parametrize("club", ["Driver", "DRIVER", "putter"])
def test_club_spelling_cannot_bypass_tee_check(tmp_path, club, entry):
    from scripts.showcase_frames.quality import admit_timeline, seal_timeline

    bundle = render_files(tmp_path)
    bundle.write_bytes(b"unused before ball checks")
    values = asdict(swing())
    for field in ("ball_m", "face_m", "address_face_m"):
        values[field][2] = 0.021335
    values["tee_m"] = 0.0
    digest = hashlib.sha256(bundle.read_bytes()).hexdigest()
    (tmp_path / "tl_test.json").write_text(
        json.dumps(
            {
                "frames": [{"ball": [0, 0, 0.021335]}],
                "motion": {"club": club, "bundle": str(bundle), "sha256": digest},
            }
        )
    )
    np.savez(
        tmp_path / "quality_test.npz",
        **values,
        source=digest,
        mesh=hashlib.sha256((tmp_path / "mesh_test.npz").read_bytes()).hexdigest(),
        timeline=hashlib.sha256((tmp_path / "tl_test.json").read_bytes()).hexdigest(),
        static=hashlib.sha256((tmp_path / "static_test.json").read_bytes()).hexdigest(),
    )
    with pytest.raises(ValueError, match="tee|club"):
        if entry == "seal":
            seal_timeline(tmp_path, "test", club, bundle, SwingEvidence(**values))
        else:
            admit_timeline(tmp_path, "test")


def test_legacy_alias_registry_cannot_hide_another_source(tmp_path):
    source = tmp_path / "source.npz"
    source.write_bytes(b"new")
    registry = tmp_path / "motion_sources.json"
    registry.write_text(json.dumps({"Driver": {"sha256": "old", "clips": {}}}))
    before = registry.read_bytes()
    with pytest.raises(ValueError, match="club|source"):
        record_source(registry, "clip", "driver", source)
    assert registry.read_bytes() == before


def test_club_aliases_share_registry_and_canonical_identity(tmp_path):
    from scripts.showcase_frames.quality import admit_timeline, seal_timeline

    bundle = render_inputs(tmp_path)
    seal_timeline(tmp_path, "test", " Driver ", bundle, swing())
    admit_timeline(tmp_path, "test")
    assert (
        json.loads((tmp_path / "tl_test.json").read_text())["motion"]["club"]
        == "driver"
    )
    bundle.write_bytes(b"different source")
    with pytest.raises(ValueError, match="source"):
        record_source(tmp_path / "motion_sources.json", "other", "DRIVER", bundle)
