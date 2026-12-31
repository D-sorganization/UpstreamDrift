"""WP6 orchestration against the real nine-preset regenerator, synthetic bytes only."""

from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock

import pytest

from src.shared.python.delivery import private_delivery as d
from src.shared.python.delivery.showcase_delivery import (
    ApprovedArtifacts,
    DeliveryJob,
    DeliveryServices,
    deliver_showcase,
)
from src.shared.python.fleet_render.showcase_regenerator import PresetEntry
from src.shared.python.matched_swing.partition_isolation import build_partition_scope

pytestmark = pytest.mark.unit
TENANT = "SyntheticA"
PRESET = "canonical_preset_17990"
SHOW = "showcase_regenerator_17996"
REPORT = "swing_report_17997"
IDS = tuple(f"preset{i}" for i in range(9))
KEY = bytes(range(32))
STAMP = "2026-12-29T00:00:00+00:00"


@dataclass
class _Preset:
    preset_id: str
    status: str
    asset_locks: dict[str, str]


def _approve(path: str, data: bytes, target: str, role: str, parents: tuple[str, ...]):
    digest = sha256(data).hexdigest()
    record = d.ArtifactAncestryRecord(
        path, digest, parents, True, TENANT, "private_tenant", STAMP
    )
    artifact = d.DeliveryArtifact(
        path, role, path, digest, TENANT, "private_tenant", target
    )
    return artifact, record


def _job(tmp_path: Path) -> tuple[DeliveryJob, DeliveryServices]:
    scope = build_partition_scope(TENANT, tmp_path, rights_class="private_tenant")
    scope.store_root.mkdir(parents=True)
    sources = []
    index = {}
    for name, target in [("config.json", PRESET), ("body", SHOW), ("metrics", REPORT)]:
        data = name.encode()
        (scope.store_root / name).write_bytes(data)
        asset, index[name] = _approve(name, data, target, "derived_asset", ())
        sources.append(asset)
    job = DeliveryJob(
        scope,
        "bundle1",
        "a" * 40,
        IDS,
        tuple(PresetEntry(i, "config.json", ("default",), ("FO",)) for i in IDS),
        ApprovedArtifacts(tuple(sources), index),
    )

    def resolve(pid: str) -> _Preset:
        return _Preset(pid, "canonical", {"body": sha256(b"body").hexdigest()})

    def render(preset, inputs, run, view, stage):
        assert inputs == {"config.json": b"config.json", "body": b"body"}
        path = stage / f"{preset.preset_id}.mp4"
        path.write_bytes(inputs["body"] + run.encode() + view.encode())
        return path

    def report(inputs, stage):
        assert inputs == {"metrics": b"metrics"}
        for name in ("report", "log", "thumbnail", "regression_fixture"):
            (stage / name).write_bytes(inputs["metrics"] + name.encode())

    def approvals(stage: Path) -> ApprovedArtifacts:
        records = dict(index)
        outputs = []
        for path in sorted(stage.iterdir()):
            name = path.name
            target = SHOW if path.suffix else REPORT
            role = (
                "render"
                if path.suffix == ".mp4"
                else "derived_asset"
                if path.suffix
                else name
            )
            parents = ("config.json", "body") if target == SHOW else ("metrics",)
            asset, records[name] = _approve(
                name, path.read_bytes(), target, role, parents
            )
            outputs.append(asset)
        return ApprovedArtifacts(tuple(outputs), records)

    return job, DeliveryServices(
        resolve, Mock(wraps=render), Mock(wraps=report), approvals
    )


def _deliver(job: DeliveryJob, services: DeliveryServices) -> d.TenantDeliveryBundle:
    return deliver_showcase(job, services, signing_key=KEY, ttl_seconds=60)


def test_only_approved_inputs_reach_consumers_and_grant_covers_outputs(
    tmp_path: Path,
) -> None:
    job, services = _job(tmp_path)
    bundle = _deliver(job, services)
    assert len(bundle.artifacts) == 14
    assert (
        bundle.access_grant
        and bundle.package_sha256 == bundle.access_grant.bundle_sha256
    )
    assert d.verify_access_grant(
        bundle.access_grant, expected_tenant_id=TENANT, signing_key=KEY
    )
    d.verify_pre_package_ancestry(
        bundle.artifacts,
        services.approve(job.destination).index,
        bundle_root=job.destination,
    )
    with pytest.raises(FileExistsError):
        _deliver(job, services)


@pytest.mark.parametrize(
    "fault", ["unapproved", "other_tenant", "changed_file", "lock", "disabled"]
)
def test_no_render_or_report_on_failed_preflight(tmp_path: Path, fault: str) -> None:
    job, services = _job(tmp_path)
    index = dict(job.inputs.index)
    if fault == "changed_file":
        (job.scope.store_root / "metrics").write_bytes(b"changed")
    elif fault in {"lock", "disabled"}:

        def invalid(pid: str) -> _Preset:
            return _Preset(
                pid,
                "deprecated" if fault == "disabled" else "canonical",
                {"body": "0" * 64 if fault == "lock" else sha256(b"body").hexdigest()},
            )

        services = replace(services, resolve=invalid)
    else:
        index["body"] = replace(index["body"], parent_ids=("parent",))
        index["parent"] = replace(
            index["metrics"],
            artifact_id="parent",
            approved=fault != "unapproved",
            tenant_id="SyntheticB" if fault == "other_tenant" else TENANT,
        )
    job = replace(job, inputs=replace(job.inputs, index=index))
    with pytest.raises(d.DeliveryContractError):
        _deliver(job, services)
    assert isinstance(services.render, Mock) and not services.render.called
    assert isinstance(services.report, Mock) and not services.report.called
    assert not job.destination.exists()


@pytest.mark.parametrize(
    "fault",
    [
        "thumbnail",
        "log",
        "regression_fixture",
        "extra",
        "changed",
        "orphan",
        "manifest",
        "public_output",
    ],
)
def test_prepackage_rechecks_every_file_before_promotion(
    tmp_path: Path, fault: str
) -> None:
    job, services = _job(tmp_path)

    def reject(stage: Path) -> ApprovedArtifacts:
        if fault == "manifest":
            (stage / "showcase_manifest.json").write_bytes(b"altered")
        result = services.approve(stage)
        if fault == "manifest":
            return result
        records = dict(result.index)
        if fault in ("extra", "changed"):
            (stage / ("report" if fault == "changed" else "extra.txt")).write_bytes(
                b"unexpected"
            )
        elif fault == "public_output":
            records["report"] = replace(records["report"], visibility="public")
            result = replace(
                result,
                artifacts=tuple(
                    replace(a, visibility="public") if a.role == "report" else a
                    for a in result.artifacts
                ),
            )
        elif fault == "orphan":
            records["preset0.mp4"] = replace(records["preset0.mp4"], parent_ids=())
        else:
            records[fault] = replace(records[fault], approved=False)
        return replace(result, index=records)

    with pytest.raises(d.DeliveryContractError) as exc:
        _deliver(job, replace(services, approve=reject))
    if fault in ("manifest", "changed"):
        assert exc.value.code == "DIGEST_MISMATCH"
    assert not job.destination.exists()
    assert not list(job.destination.parent.glob(".stage-*"))
