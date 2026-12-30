import hmac
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from functools import partial
from hashlib import sha256

import pytest

from src.shared.python import delivery as d
from src.shared.python.delivery.private_delivery import ALLOWED_ARTIFACT_ROLES

pytestmark = pytest.mark.unit

Error = d.DeliveryContractError
NOW = datetime(2026, 12, 29, tzinfo=UTC)
KEY = bytes(range(32))
PIN = sha256(b"data").hexdigest()
PRIVATE = "private_tenant"
ROOT = d.ArtifactAncestryRecord("r", PIN, (), True, "a", PRIVATE, NOW.isoformat())
INDEX = {"r": ROOT, "x": replace(ROOT, artifact_id="x", parent_ids=("r",))}
ASSET = d.DeliveryArtifact(
    "x", "report", "out", PIN, "a", PRIVATE, "swing_report_17997"
)
package = partial(
    d.build_tenant_delivery_bundle,
    bundle_id="b",
    tenant_id="a",
    visibility=PRIVATE,
    artifacts=[ASSET],
    ancestry_index=INDEX,
    ttl_seconds=60,
    signing_key=KEY,
    now_utc=NOW,
)
verify = partial(d.verify_access_grant, expected_tenant_id="a", signing_key=KEY)


class TestDelivery:
    @pytest.mark.parametrize("role", sorted(ALLOWED_ARTIFACT_ROLES))
    def test_ancestry(self, role):
        with pytest.raises(Error, match="BROKEN_ANCESTRY"):
            asset = replace(ASSET, role=role)
            d.verify_pre_package_ancestry([asset], {"x": INDEX["x"]})
        with pytest.raises(Error, match="BROKEN_ANCESTRY"):
            d.verify_pre_render_ancestry(["r"], {"r": replace(ROOT, approved=False)})

    @pytest.mark.parametrize("path", ["../x", "/x", "C:\\x", "a\0b", "a/../out"])
    def test_escape(self, path):
        with pytest.raises(Error, match="UNSAFE_PATH"):
            d.verify_pre_package_ancestry([replace(ASSET, rel_path=path)], INDEX)

    def test_graph(self):
        cyclic: dict[str, object] = {}
        cyclic["self"] = cyclic
        graph: object
        for graph in (cyclic, [[[0]]]):
            with pytest.raises(Error, match="CYCLIC_OR_DEEP_MANIFEST"):
                d.validate_manifest_graph(graph, max_depth=2)
        with pytest.raises(Error, match="CYCLIC_OR_DEEP_MANIFEST"):
            loop = INDEX | {"r": replace(ROOT, parent_ids=("x",))}
            d.verify_pre_render_ancestry(["x"], loop)

    @pytest.mark.parametrize("bad", [True, float("nan"), float("inf"), "60", 59, 86401])
    def test_bounds(self, tmp_path, bad):
        (tmp_path / "out").write_bytes(b"data")
        with pytest.raises(Error):
            package(bundle_root=tmp_path, ttl_seconds=bad)

    def test_isolation(self, tmp_path):
        (tmp_path / "out").write_bytes(b"data")
        with pytest.raises(Error, match="CROSS_TENANT_LEAK"):
            other = INDEX | {"r": replace(ROOT, tenant_id="b")}
            package(bundle_root=tmp_path, ancestry_index=other)
        with pytest.raises(Error, match="PRIVATE_IN_PUBLIC_LEAK"):
            package(bundle_root=tmp_path, visibility="public")
        with pytest.raises(Error, match="INVALID_TYPE"):
            package(bundle_root=tmp_path, tenant_id=True)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "payload", [{"approved": True}, {1: "int-key"}, {"   ": "blank-key"}]
    )
    def test_manifest_scalars_and_keys(self, payload):
        with pytest.raises(Error, match="INVALID_TYPE"):
            d.validate_manifest_graph(payload)

    def test_grant_key_floor_and_domain(self, tmp_path):
        (tmp_path / "out").write_bytes(b"data")
        with pytest.raises(Error, match="INVALID_TYPE"):
            package(bundle_root=tmp_path, signing_key=b"x")
        grant = package(bundle_root=tmp_path).access_grant
        assert grant
        end = NOW + timedelta(seconds=grant.ttl_seconds)
        legacy = json.dumps(
            [
                grant.grant_id,
                grant.tenant_id,
                grant.bundle_sha256,
                NOW.isoformat(),
                end.isoformat(),
                grant.ttl_seconds,
            ],
            separators=(",", ":"),
        ).encode()
        assert grant.token_hmac_sha256 != hmac.digest(KEY, legacy, "sha256").hex()

    def test_recompute(self, tmp_path):
        path = tmp_path / "out"
        path.write_bytes(b"data")
        bundle = package(bundle_root=tmp_path)
        grant = bundle.access_grant
        assert grant and grant.bundle_sha256 == bundle.package_sha256
        assert verify(grant, now_utc=NOW)
        with pytest.raises(Error):
            verify(replace(grant, bundle_sha256="a" * 64), now_utc=NOW)
        with pytest.raises(Error, match="GRANT_EXPIRED"):
            verify(grant, now_utc=NOW + timedelta(seconds=60))
        path.write_bytes(b"drift")
        with pytest.raises(Error, match="DIGEST_MISMATCH"):
            package(bundle_root=tmp_path)
