import importlib
import os
import sys
import pytest

from scripts import prepare_golfer_delivery as delivery

pytestmark = pytest.mark.unit


def test_output_and_importer_fail_closed(tmp_path, monkeypatch):
    target = delivery._output(tmp_path / "delivery")
    with pytest.raises(FileExistsError):
        delivery._output(target)
    temp_root = tmp_path / "scratch"
    monkeypatch.setattr(delivery.tempfile, "gettempdir", lambda: str(temp_root))
    with pytest.raises(ValueError, match="system temp directory"):
        delivery._output(tmp_path / "outside")
    monkeypatch.setattr(
        importlib, "import_module", lambda _: (_ for _ in ()).throw(ImportError())
    )
    assert delivery._import_api(required=False) is None
    with pytest.raises(RuntimeError, match="#15957"):
        delivery._import_api(required=True)
    monkeypatch.setattr(sys, "argv", ["runner", "--final"])
    with pytest.raises(SystemExit):
        delivery.main()


def test_main_reports_scratch_output_and_status(tmp_path, monkeypatch, capsys):
    output = tmp_path / "result"
    repo = tmp_path
    players = ["rory_mcilroy"]
    skip_library_import = True
    args = delivery.argparse.Namespace(**locals())
    monkeypatch.setattr(delivery.argparse.ArgumentParser, "parse_args", lambda *_: args)
    monkeypatch.setattr(
        delivery, "run", lambda *args: {"status": "scratch_preliminary_not_final"}
    )
    assert delivery.main() == 0
    reported = capsys.readouterr().out
    assert str(output) in reported and "scratch_preliminary_not_final" in reported


def test_run_rejects_an_invalid_catalog_profile_before_export(tmp_path, monkeypatch):
    """A broken catalog entry stops the run before any model is exported."""
    from src.shared.python.model_appearance import player_models

    profile = player_models.player_profile("moe_norman")
    profile["sources"] = []
    monkeypatch.setattr(player_models, "player_profile", lambda _: profile)
    monkeypatch.setattr(
        delivery, "_export", lambda *args: pytest.fail("export must not run")
    )
    with pytest.raises(ValueError, match="moe_norman.sources"):
        delivery.run(tmp_path, tmp_path / "out", ("moe_norman",), None)


def test_native_validation_rejects_missing_coordinate_order(tmp_path):
    pytest.importorskip("mujoco")
    xml = tmp_path / "minimal.xml"
    xml.write_text("<mujoco/>")
    with pytest.raises(ValueError, match="Native coordinate order/count differs"):
        delivery._native_checks(xml, {"coordinate_order": []}, {}, "sized_candidate")


def test_manifest_labels_import_mode_verified_or_not_run():
    assert delivery._import_status(None) == "not_run"
    assert delivery._import_status(lambda *args: None) == "verified"


def test_variant_import_record_reports_not_run_without_temp_library(tmp_path):
    context = {"importer": None, "library": None, "bytes": b"baseline"}
    record = delivery._import_record(
        context, "rory_mcilroy", tmp_path, "sized_candidate"
    )
    assert record == {"status": "not_run"}


def test_variant_import_record_marks_verified_binding(tmp_path, monkeypatch):
    verified = {
        "dataset_id": "model-1",
        "bundle_id": "bundle-1",
        "model_hash": "hash-1",
        "native_binding_verified": True,
    }
    monkeypatch.setattr(delivery, "_import_binding", lambda *args: verified)
    context = {
        "importer": lambda *args: None,
        "library": object(),
        "bytes": b"baseline",
    }
    record = delivery._import_record(
        context, "rory_mcilroy", tmp_path, "appearance_only"
    )
    assert record == verified | {"status": "verified"}


@pytest.mark.parametrize(
    ("platform", "expected"), (("linux", "egl"), ("win32", "glfw"), ("darwin", "glfw"))
)
def test_render_backend_matches_platform(monkeypatch, platform, expected):
    monkeypatch.setattr(delivery.sys, "platform", platform)
    assert delivery._render_backend() == expected


def test_scratch_output_path_is_resolved(tmp_path):
    nested = tmp_path / "nest"
    (nested / "hold").mkdir(parents=True)
    resolved = nested / "out"
    assert delivery._output(nested / "hold" / ".." / "out") == resolved
    assert resolved.is_dir()


def test_scratch_output_root_is_private_under_a_permissive_umask(tmp_path):
    """The reviewed-digest gate rejects an exposed root, so create it private."""
    previous = os.umask(0o002)
    try:
        target = delivery._output(tmp_path / "delivery")
    finally:
        os.umask(previous)
    if os.name != "nt":
        assert target.stat().st_mode & 0o022 == 0


def test_main_reports_the_directory_the_manifest_lives_in(
    tmp_path, monkeypatch, capsys
):
    nested = tmp_path / "nest"
    (nested / "hold").mkdir(parents=True)
    args = delivery.argparse.Namespace(
        scratch=True,
        repo=tmp_path,
        output=nested / "hold" / ".." / "out",
        players=["rory_mcilroy"],
        skip_library_import=True,
    )
    monkeypatch.setattr(delivery.argparse.ArgumentParser, "parse_args", lambda *_: args)
    monkeypatch.setattr(
        delivery, "run", lambda *_: {"status": "scratch_preliminary_not_final"}
    )
    assert delivery.main() == 0
    reported = capsys.readouterr().out
    assert str(nested / "out") in reported
    assert ".." not in reported
