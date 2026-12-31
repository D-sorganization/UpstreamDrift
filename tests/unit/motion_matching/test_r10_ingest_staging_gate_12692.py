"""Failing-first zero-mock TDD suite for UpstreamDrift#12692 R10 staging gate."""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Mapping
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from src.shared.python.motion_matching import r10_ingest_staging_gate as g

pytestmark = pytest.mark.unit

_HELD_HEAD = Path(__file__).resolve().parents[3] / g.HELD_DRIVER_HEAD_RELPATH
PINNED_SHA = hashlib.sha256(_HELD_HEAD.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
IRON_SHA = "2" * 64


def _prov_ok(payload: Mapping[str, object]) -> None:
    if payload.get("lineage_ok") is not True:
        raise ValueError("check_swing_provenance rejected incomplete lineage")


def _panels() -> tuple[g.ContactSheetPanelSpecV1, ...]:
    s = np.array([14.2, 16.5, 18.1, 19.4, 15.0], dtype=np.float64)
    d = np.array([9.4, 11.2, 13.8, 10.6], dtype=np.float64)
    return tuple(
        g.ContactSheetPanelSpecV1(
            e,
            f"staging/r10/sheets/realism__{e}_sheet.png",
            f"{i + 3}" * 64,
            48_120 + i,
            g.CANONICAL_KEYFRAMES,
            (0, 12, 24, 34, 48),
            s,
            d,
            1.2e-4,
        )
        for i, e in enumerate(sorted(g.REQUIRED_ENGINES))
    )


def _bundle(cid: str) -> g.StagingClubBundleV1:
    drv = cid == "canonical_driver"
    xml = (
        "assets/club_heads/driver-head-460cc.xml"
        if drv
        else "assets/club_heads/staging/7iron-head.xml"
    )
    return g.StagingClubBundleV1(
        cid,
        "z_up_rh",
        "SI",
        f"staging/r10/bundles/{cid}.npz",
        "a" * 64 if drv else "b" * 64,
        16_384,
        f"staging/r10/bundles/{cid}.provenance.json",
        "c" * 64 if drv else "d" * 64,
        2_048,
        xml,
        "readonly",
        PINNED_SHA if drv else IRON_SHA,
        {"club_id": cid, "lineage_ok": True},
        _panels(),
    )


def _build(*bundles: g.StagingClubBundleV1) -> g.R10StagingIngestManifestV1:
    return g.build_r10_staging_manifest(
        bundles,
        pinned_driver_head_sha256=PINNED_SHA,
        generated_at_utc="2026-12-17T12:00:00Z",
        provenance_validator=_prov_ok,
    )


def test_ac01_ac02_ac06_valid_staging_manifest_seals_atomically(tmp_path: Path) -> None:
    m = _build(_bundle("canonical_driver"), _bundle("canonical_7iron"))
    assert m.write_mode == "staging_only" and m.live_datastore_write_permitted is False
    assert set(m.clubs.keys()) == set(g.REQUIRED_CLUBS)
    assert g.verify_r10_staging_manifest_digest(m) is True
    assert m.clubs["canonical_driver"]["max_pose_spread_rad"] == pytest.approx(
        1.2e-4, abs=1e-12
    )
    out = tmp_path / "staging" / "r10" / "r10_staging_manifest.json"
    g.write_r10_staging_manifest(m, out, staging_root=tmp_path / "staging" / "r10")
    assert out.is_file() and list(out.parent.glob("*.tmp")) == []


def test_ac01_rejects_live_private_traversal_and_raw_capture_paths() -> None:
    bad_paths = (
        r"D:\FleetData\swing-datastore\canonical_driver.npz",
        "/Users/dev/staging/r10/canonical_driver.npz",
        "/tmp/dev/staging/r10/canonical_driver.npz",
        "staging/r10/../live/canonical_driver.npz",
        "live_datastore/r10/canonical_driver.npz",
        "staging/r10/raw_capture.c3d",
    )
    for bad_path in bad_paths:
        with pytest.raises(g.R10StagingPathError):
            _build(
                replace(_bundle("canonical_driver"), npz_relpath=bad_path),
                _bundle("canonical_7iron"),
            )


def test_ac02_rejects_missing_club_or_empty_sha256() -> None:
    drv = _bundle("canonical_driver")
    with pytest.raises(g.R10StagingBundleError):
        _build(drv)
    with pytest.raises(g.R10StagingContractError):
        _build(replace(drv, npz_sha256=g.EMPTY_SHA256), _bundle("canonical_7iron"))


def test_ac03_rejects_missing_engine_bad_prefix_duplicate_tile_or_pose_spread() -> None:
    drv, iron = _bundle("canonical_driver"), _bundle("canonical_7iron")
    no_drake = tuple(p for p in drv.contact_sheet_panels if p.engine_id != "drake")
    with pytest.raises(g.R10ContactSheetParityError, match="drake"):
        _build(replace(drv, contact_sheet_panels=no_drake), iron)
    bad_sp = (
        replace(drv.contact_sheet_panels[0], cross_engine_pose_spread_rad=3.1e-3),
        *drv.contact_sheet_panels[1:],
    )
    with pytest.raises(
        g.R10ContactSheetParityError, match="cross_engine_pose_spread_rad"
    ):
        _build(replace(drv, contact_sheet_panels=bad_sp), iron)


def test_ac04_enforces_canonical_driver_head_hold_immutability() -> None:
    with pytest.raises(g.R10HeldAssetViolationError, match="HELD_DRIVER_HEAD"):
        _build(
            replace(_bundle("canonical_driver"), clubhead_asset_sha256="9" * 64),
            _bundle("canonical_7iron"),
        )


def test_ac05_ac06_delegates_provenance_and_rejects_bool_nan_inf_pre_coercion() -> None:
    drv, iron = _bundle("canonical_driver"), _bundle("canonical_7iron")
    with pytest.raises(g.R10ProvenanceDelegationError):
        _build(
            replace(
                drv,
                provenance_payload={"club_id": "canonical_driver", "lineage_ok": False},
            ),
            iron,
        )
    p0 = drv.contact_sheet_panels[0]
    for bad in (True, np.bool_(False), float("nan"), float("inf")):
        bp = replace(p0, cross_engine_pose_spread_rad=cast(Any, bad))
        with pytest.raises(g.R10StagingContractError):
            _build(
                replace(drv, contact_sheet_panels=(bp, *drv.contact_sheet_panels[1:])),
                iron,
            )


@pytest.mark.parametrize(
    "bad_asset",
    (
        "assets/../../etc/passwd.xml",
        "assets/./club_heads/7iron-head.xml",
        "assets/club_heads/../live/7iron-head.xml",
    ),
)
def test_ac04_rejects_clubhead_asset_traversal_for_non_driver(bad_asset: str) -> None:
    with pytest.raises(g.R10StagingPathError):
        _build(
            _bundle("canonical_driver"),
            replace(_bundle("canonical_7iron"), clubhead_asset_relpath=bad_asset),
        )


@pytest.mark.parametrize(
    "bad_stamp", ("not-a-dateZ", "2026-13-45T99:99:99Z", "2026-02-30T00:00:00Z")
)
def test_ac06_rejects_malformed_generated_at_as_contract_error(
    bad_stamp: str,
) -> None:
    with pytest.raises(g.R10StagingBundleError):
        g.build_r10_staging_manifest(
            (_bundle("canonical_driver"), _bundle("canonical_7iron")),
            pinned_driver_head_sha256=PINNED_SHA,
            generated_at_utc=bad_stamp,
            provenance_validator=_prov_ok,
        )


def test_ac07_validator_returning_false_fails_closed() -> None:
    with pytest.raises(g.R10ProvenanceDelegationError):
        g.build_r10_staging_manifest(
            (_bundle("canonical_driver"), _bundle("canonical_7iron")),
            pinned_driver_head_sha256=PINNED_SHA,
            generated_at_utc="2026-12-17T12:00:00Z",
            provenance_validator=cast(Any, lambda _p: False),
        )


def test_ac08_non_bundle_item_raises_contract_error() -> None:
    with pytest.raises(g.R10StagingBundleError):
        _build(_bundle("canonical_driver"), cast(Any, {}))


def test_ac08_non_panel_item_raises_contract_error() -> None:
    drv = _bundle("canonical_driver")
    panels = (cast(Any, {}), *drv.contact_sheet_panels[1:])
    with pytest.raises(g.R10ContactSheetParityError):
        _build(replace(drv, contact_sheet_panels=panels), _bundle("canonical_7iron"))


def test_ac08_non_tuple_keyframe_indices_raise_contract_error() -> None:
    drv = _bundle("canonical_driver")
    p0 = replace(drv.contact_sheet_panels[0], keyframe_indices=cast(Any, None))
    panels = (p0, *drv.contact_sheet_panels[1:])
    with pytest.raises(g.R10ContactSheetParityError):
        _build(replace(drv, contact_sheet_panels=panels), _bundle("canonical_7iron"))


def test_ac08_str_output_path_raises_contract_error() -> None:
    m = _build(_bundle("canonical_driver"), _bundle("canonical_7iron"))
    with pytest.raises(g.R10StagingPathError):
        g.write_r10_staging_manifest(
            m, cast(Any, "out.json"), staging_root=Path("staging")
        )


def test_non_iterable_bundles_raise_the_contract_error() -> None:
    with pytest.raises(g.R10StagingBundleError):
        g.build_r10_staging_manifest(
            cast(Any, 5),
            pinned_driver_head_sha256="a" * 64,
            generated_at_utc="2026-12-18T00:00:00Z",
        )


def test_digest_verifier_rejects_non_manifest_with_the_contract_error() -> None:
    with pytest.raises(g.R10StagingContractError):
        g.verify_r10_staging_manifest_digest(cast(Any, "x"))


def _with_panel0(**changes: object) -> g.StagingClubBundleV1:
    drv = _bundle("canonical_driver")
    p0 = replace(drv.contact_sheet_panels[0], **cast(Any, changes))
    return replace(drv, contact_sheet_panels=(p0, *drv.contact_sheet_panels[1:]))


def test_unhashable_club_id_raises_the_contract_error() -> None:
    bad = replace(_bundle("canonical_driver"), club_id=cast(Any, ["x"]))
    with pytest.raises(g.R10StagingBundleError):
        _build(bad, _bundle("canonical_7iron"))


def test_out_of_float_range_int_pose_spread_raises_the_contract_error() -> None:
    bad = _with_panel0(cross_engine_pose_spread_rad=10**400)
    with pytest.raises(g.R10StagingContractError):
        _build(bad, _bundle("canonical_7iron"))


@pytest.mark.parametrize("ragged", [[[1], [1, 2]], [10**400] * 5])
def test_unconvertible_tile_array_raises_the_contract_error(ragged: object) -> None:
    bad = _with_panel0(tile_pixel_stds=ragged)
    with pytest.raises(g.R10StagingContractError):
        _build(bad, _bundle("canonical_7iron"))


def test_digest_verifier_returns_false_on_a_malformed_seal_or_payload() -> None:
    m = _build(_bundle("canonical_driver"), _bundle("canonical_7iron"))
    assert g.verify_r10_staging_manifest_digest(m) is True
    for bad in (
        replace(m, manifest_sha256=cast(Any, 5)),
        replace(m, manifest_sha256="z" * 64),
        replace(m, clubs={"a": cast(Any, object())}),
        replace(m, clubs={"a": cast(Any, {"x": float("nan")})}),
    ):
        assert g.verify_r10_staging_manifest_digest(bad) is False
    with pytest.raises(g.R10StagingContractError):
        g.write_r10_staging_manifest(
            replace(m, manifest_sha256=cast(Any, 5)),
            Path("unused.json"),
            staging_root=Path("staging"),
        )


def test_forged_manifest_payload_with_valid_hex_seal_is_rejected(
    tmp_path: Path,
) -> None:
    m = _build(_bundle("canonical_driver"), _bundle("canonical_7iron"))
    forged_live = replace(m, live_datastore_write_permitted=True)
    forged_mode = replace(m, write_mode="live")
    forged_clubs = replace(
        m,
        clubs={
            **m.clubs,
            "canonical_driver": {
                **m.clubs["canonical_driver"],
                "max_pose_spread_rad": 9.9,
            },
        },
    )
    for forged in (forged_live, forged_mode, forged_clubs):
        assert g.verify_r10_staging_manifest_digest(forged) is False
        with pytest.raises(g.R10StagingContractError):
            g.write_r10_staging_manifest(
                forged, tmp_path / "forged.json", staging_root=tmp_path
            )


def _reseal(
    m: g.R10StagingIngestManifestV1, **changes: Any
) -> g.R10StagingIngestManifestV1:
    body = asdict(m)
    body.pop("manifest_sha256", None)
    body.update(changes)
    seal = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
            "utf-8"
        )
    ).hexdigest()
    return replace(m, **changes, manifest_sha256=seal)


def _club_edit(club_id: str, **updates: Any) -> Any:
    def _build_patch(m: g.R10StagingIngestManifestV1) -> dict[str, Any]:
        return {
            "clubs": {
                **m.clubs,
                club_id: {**m.clubs[club_id], **updates},
            }
        }

    return _build_patch


def _panel0_edit(club_id: str, **updates: Any) -> Any:
    def _build_patch(m: g.R10StagingIngestManifestV1) -> dict[str, Any]:
        panels = list(
            cast(list[dict[str, Any]], m.clubs[club_id]["contact_sheet_panels"])
        )
        panels[0] = {**panels[0], **updates}
        return {
            "clubs": {
                **m.clubs,
                club_id: {**m.clubs[club_id], "contact_sheet_panels": panels},
            }
        }

    return _build_patch


@pytest.mark.parametrize(
    "changes",
    [
        {"write_mode": "live"},
        {"live_datastore_write_permitted": True},
        {"schema_version": "r10-live-ingest-manifest/9"},
        {"coordinate_frame": "y_up_lh"},
        {"units": "imperial"},
        {"clubs": {}},
        {"clubs": {"canonical_driver": {}, "canonical_7iron": {}}},
        pytest.param(
            _club_edit("canonical_driver", provenance_verified=False),
            id="club-provenance-verified-false",
        ),
        pytest.param(
            _club_edit("canonical_driver", max_pose_spread_rad=10.0),
            id="club-max-pose-spread-exceeded",
        ),
        pytest.param(
            _club_edit("canonical_driver", frame_id="y_up_lh"),
            id="club-frame-id",
        ),
        pytest.param(
            _club_edit("canonical_driver", units="imperial"),
            id="club-units",
        ),
        pytest.param(
            _club_edit("canonical_driver", npz_relpath="live_datastore/r10/driver.npz"),
            id="club-npz-relpath",
        ),
        pytest.param(
            _club_edit("canonical_driver", npz_sha256=g.EMPTY_SHA256),
            id="club-npz-sha256",
        ),
        pytest.param(
            _club_edit("canonical_driver", npz_size_bytes=0),
            id="club-npz-size-bytes",
        ),
        pytest.param(
            _club_edit(
                "canonical_driver",
                provenance_relpath="live_datastore/r10/driver.provenance.json",
            ),
            id="club-provenance-relpath",
        ),
        pytest.param(
            _club_edit("canonical_driver", provenance_sha256="z" * 64),
            id="club-provenance-sha256",
        ),
        pytest.param(
            _club_edit("canonical_driver", provenance_size_bytes=0),
            id="club-provenance-size-bytes",
        ),
        pytest.param(
            _club_edit("canonical_driver", clubhead_access_mode="readwrite"),
            id="club-clubhead-access-mode",
        ),
        pytest.param(
            _club_edit(
                "canonical_driver",
                clubhead_asset_relpath="assets/club_heads/other.xml",
            ),
            id="club-driver-head-relpath",
        ),
        pytest.param(
            _club_edit("canonical_driver", clubhead_asset_sha256="9" * 64),
            id="club-driver-head-sha256",
        ),
        pytest.param(
            _club_edit(
                "canonical_7iron",
                clubhead_asset_relpath="assets/../../etc/passwd.xml",
            ),
            id="club-7iron-asset-traversal",
        ),
        pytest.param(
            _club_edit("canonical_driver", contact_sheet_panels=[]),
            id="club-empty-panels",
        ),
        pytest.param(
            _panel0_edit("canonical_driver", sheet_sha256=g.EMPTY_SHA256),
            id="panel-sheet-sha256",
        ),
        pytest.param(
            _panel0_edit("canonical_driver", sheet_size_bytes=0),
            id="panel-sheet-size-bytes",
        ),
        pytest.param(
            _panel0_edit(
                "canonical_driver",
                contact_sheet_relpath="staging/r10/sheets/bad.png",
            ),
            id="panel-contact-sheet-relpath",
        ),
        pytest.param(
            _panel0_edit("canonical_driver", cross_engine_pose_spread_rad=10.0),
            id="panel-pose-spread-exceeded",
        ),
    ],
)
def test_resealed_invariant_forgery_fails_the_verifier_and_the_writer(
    tmp_path: Path, changes: dict[str, Any] | Any
) -> None:
    m = _build(_bundle("canonical_driver"), _bundle("canonical_7iron"))
    patch = changes(m) if callable(changes) else changes
    forged = _reseal(m, **patch)
    assert forged.manifest_sha256 != m.manifest_sha256
    assert g.verify_r10_staging_manifest_digest(forged) is False
    with pytest.raises(g.R10StagingContractError):
        g.write_r10_staging_manifest(
            forged,
            tmp_path / "staging" / "r10" / "MANIFEST.json",
            staging_root=tmp_path / "staging",
        )


def test_writer_confines_the_destination_to_the_staging_root(tmp_path: Path) -> None:
    m = _build(_bundle("canonical_driver"), _bundle("canonical_7iron"))
    root = tmp_path / "staging"
    for outside in (
        tmp_path / "live" / "datastore" / "MANIFEST.json",
        root / ".." / "live" / "datastore" / "MANIFEST.json",
        root,
    ):
        with pytest.raises(g.R10StagingPathError):
            g.write_r10_staging_manifest(m, outside, staging_root=root)
    with pytest.raises(g.R10StagingPathError):
        g.write_r10_staging_manifest(
            m, root / "MANIFEST.json", staging_root=cast(Any, str(root))
        )
    written = g.write_r10_staging_manifest(
        m, root / "r10" / "MANIFEST.json", staging_root=root
    )
    payload = json.loads(written.read_text(encoding="utf-8"))
    assert payload["write_mode"] == "staging_only"
    assert payload["live_datastore_write_permitted"] is False


@pytest.mark.parametrize(
    ("field", "bad_seq"),
    [
        ("tile_pixel_stds", [True, 14.2, 16.5, 18.1, 19.4]),
        ("adjacent_tile_l1_deltas", (True, 9.4, 11.2, 13.8)),
        ("tile_pixel_stds", np.array([True, 14.2, 16.5, 18.1, 19.4], dtype=object)),
    ],
)
def test_plain_sequence_with_bool_element_is_refused(
    field: str, bad_seq: object
) -> None:
    bad = _with_panel0(**{field: bad_seq})
    with pytest.raises(g.R10StagingContractError):
        _build(bad, _bundle("canonical_7iron"))


def test_unhashable_engine_id_raises_contract_error() -> None:
    bad = _with_panel0(engine_id=["mujoco"])
    with pytest.raises(g.R10ContactSheetParityError):
        _build(bad, _bundle("canonical_7iron"))


# --- Audit #16895 P0 regressions ---


def test_p0_hex64_rejects_trailing_newline() -> None:
    with pytest.raises(g.R10StagingBundleError):
        g._hex64("a" * 64 + "\n", "npz_sha256")
    with pytest.raises(g.R10StagingBundleError):
        g._hex64("a" * 64 + "\r\n", "npz_sha256")


def test_p0_asset_relpath_rejects_trailing_newline() -> None:
    with pytest.raises(g.R10StagingPathError):
        g._asset_relpath("assets/club_heads/raw.c3d\n", "clubhead_asset_relpath")


def test_p0_staging_path_rejects_trailing_newline() -> None:
    with pytest.raises(g.R10StagingPathError):
        g._staging_path("staging/r10/driver/file.c3d\n", "p")
    with pytest.raises(g.R10StagingPathError):
        g._staging_path("staging/r10/driver/file.npz\n", "p")


@pytest.mark.parametrize(
    "bad_stamp",
    (
        "1999-12-31T23:59:59Z",
        "1970-01-01T00:00:00Z",
        "not-a-timestamp",
        "2026-12-17T12:00:00",  # naive, no Z
        "2026-12-17T12:00:00+00:00",
        "",
    ),
)
def test_p0_verify_rejects_resealed_bad_generated_at_utc(bad_stamp: str) -> None:
    m = _build(_bundle("canonical_driver"), _bundle("canonical_7iron"))
    forged = _reseal(m, generated_at_utc=bad_stamp)
    assert g.verify_r10_staging_manifest_digest(forged) is False


def test_p0_verify_rejects_resealed_newline_seal_and_pinned() -> None:
    m = _build(_bundle("canonical_driver"), _bundle("canonical_7iron"))
    assert (
        g.verify_r10_staging_manifest_digest(
            replace(m, manifest_sha256=m.manifest_sha256 + "\n")
        )
        is False
    )
    forged = _reseal(m, pinned_driver_head_sha256=PINNED_SHA + "\n")
    assert g.verify_r10_staging_manifest_digest(forged) is False


def test_p0_write_rejects_non_json_extension(tmp_path: Path) -> None:
    m = _build(_bundle("canonical_driver"), _bundle("canonical_7iron"))
    for name in ("MANIFEST.txt", "MANIFEST", "MANIFEST.json.tmp", "MANIFEST.JSON"):
        with pytest.raises(g.R10StagingPathError):
            g.write_r10_staging_manifest(
                m, tmp_path / "staging" / name, staging_root=tmp_path / "staging"
            )


def test_p0_write_rejects_symlink_staging_root(tmp_path: Path) -> None:
    m = _build(_bundle("canonical_driver"), _bundle("canonical_7iron"))
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    try:
        link.symlink_to(real, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlink creation unavailable")
    with pytest.raises(g.R10StagingPathError):
        g.write_r10_staging_manifest(m, link / "MANIFEST.json", staging_root=link)


def test_p0_write_rejects_symlink_destination(tmp_path: Path) -> None:
    m = _build(_bundle("canonical_driver"), _bundle("canonical_7iron"))
    root = tmp_path / "staging"
    root.mkdir()
    target = root / "target.json"
    target.write_text("keep-me", encoding="utf-8")
    dest = root / "MANIFEST.json"
    try:
        dest.symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip("symlink creation unavailable")
    with pytest.raises(g.R10StagingPathError):
        g.write_r10_staging_manifest(m, dest, staging_root=root)
    assert target.read_text(encoding="utf-8") == "keep-me"


@pytest.mark.parametrize(
    "lossy",
    ([2**53 + 1, 2, 2, 2, 2], [np.uint64(2**64 - 1)] * 5),
)
def test_lossy_int_tile_vector_raises_the_contract_error(lossy: object) -> None:
    bad = _with_panel0(tile_pixel_stds=lossy)
    with pytest.raises(g.R10StagingContractError):
        _build(bad, _bundle("canonical_7iron"))


def test_exact_int_tile_vector_is_accepted() -> None:
    ok = _with_panel0(tile_pixel_stds=[2**53, 2, 2, 2, 2])
    m = _build(ok, _bundle("canonical_7iron"))
    assert g.verify_r10_staging_manifest_digest(m) is True


def test_lossy_int_scalar_raises_the_contract_error() -> None:
    with pytest.raises(g.R10StagingContractError):
        g._f64_scalar(2**53 + 1, "x")
    assert g._f64_scalar(2**53, "x") == float(2**53)


def test_staging_path_rejects_dot_segment() -> None:
    with pytest.raises(g.R10StagingPathError):
        g._staging_path("staging/r10/./bundles/x.npz", "p")


def _resealed_pinned_swap() -> g.R10StagingIngestManifestV1:
    m = _build(_bundle("canonical_driver"), _bundle("canonical_7iron"))
    forged = _reseal(
        m,
        pinned_driver_head_sha256="f" * 64,
        clubs={
            **m.clubs,
            "canonical_driver": {
                **m.clubs["canonical_driver"],
                "clubhead_asset_sha256": "f" * 64,
            },
        },
    )
    return forged


def test_verify_expected_driver_head_rejects_resealed_pinned_swap(
    tmp_path: Path,
) -> None:
    forged = _resealed_pinned_swap()
    assert g.verify_r10_staging_manifest_digest(forged) is False
    for expected in (PINNED_SHA, "f" * 64):
        assert (
            g.verify_r10_staging_manifest_digest(
                forged, expected_driver_head_sha256=expected
            )
            is False
        )
    with pytest.raises(g.R10StagingContractError):
        g.write_r10_staging_manifest(
            forged,
            tmp_path / "staging" / "r10" / "MANIFEST.json",
            staging_root=tmp_path / "staging",
        )


@pytest.mark.parametrize(
    "bad_expected",
    [
        True,
        5,
        1.5,
        float("nan"),
        float("inf"),
        ["1" * 64],
        g.EMPTY_SHA256,
        "1" * 63,
        "1" * 65,
        "G" * 64,
        "1" * 64 + "\n",
        "",
    ],
)
def test_verify_expected_driver_head_rejects_malformed_values(
    bad_expected: object,
) -> None:
    m = _build(_bundle("canonical_driver"), _bundle("canonical_7iron"))
    assert (
        g.verify_r10_staging_manifest_digest(
            m, expected_driver_head_sha256=cast(Any, bad_expected)
        )
        is False
    )


def test_verify_expected_driver_head_accepts_matching_pin() -> None:
    m = _build(_bundle("canonical_driver"), _bundle("canonical_7iron"))
    assert (
        g.verify_r10_staging_manifest_digest(m, expected_driver_head_sha256=PINNED_SHA)
        is True
    )
    assert (
        g.verify_r10_staging_manifest_digest(
            m, expected_driver_head_sha256=g.EMPTY_SHA256
        )
        is False
    )


def _provenance_payload(club_id: str, *, complete: bool = True) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "club_id": club_id,
        "swing_id": f"swing-{club_id}",
        "commit": "0" * 40,
        "command": "python -m unittest",
        "inputs_sha256": "e" * 64,
        "artifacts": [{"sha256": "f" * 64}],
        "regeneration_check": {
            "recorded_metrics_mm": {"marker_rms_mm": 1.0},
            "regenerated_metrics_mm": {"marker_rms_mm": 1.0},
        },
    }
    if not complete:
        payload["artifacts"] = []
    return payload


def test_default_provenance_validator_accepts_and_rejects_without_injection() -> None:
    drv = replace(
        _bundle("canonical_driver"),
        provenance_payload=_provenance_payload("canonical_driver"),
    )
    iron = replace(
        _bundle("canonical_7iron"),
        provenance_payload=_provenance_payload("canonical_7iron"),
    )
    m = g.build_r10_staging_manifest(
        (drv, iron),
        pinned_driver_head_sha256=PINNED_SHA,
        generated_at_utc="2026-12-17T12:00:00Z",
    )
    assert g.verify_r10_staging_manifest_digest(m) is True
    bad = replace(
        drv, provenance_payload=_provenance_payload("canonical_driver", complete=False)
    )
    with pytest.raises(g.R10ProvenanceDelegationError):
        g.build_r10_staging_manifest(
            (bad, iron),
            pinned_driver_head_sha256=PINNED_SHA,
            generated_at_utc="2026-12-17T12:00:00Z",
        )


def test_provenance_payload_club_mismatch_is_rejected() -> None:
    drv = replace(
        _bundle("canonical_driver"),
        provenance_payload={"club_id": "canonical_7iron", "lineage_ok": True},
    )
    with pytest.raises(g.R10ProvenanceDelegationError):
        _build(drv, _bundle("canonical_7iron"))


def test_writer_requires_staging_r10_namespace_and_preserves_live_file(
    tmp_path: Path,
) -> None:
    m = _build(_bundle("canonical_driver"), _bundle("canonical_7iron"))
    ds = tmp_path / "swing-datastore"
    ds.mkdir()
    live_file = ds / "index.json"
    live_file.write_text("live-content", encoding="utf-8")
    with pytest.raises(g.R10StagingPathError):
        g.write_r10_staging_manifest(m, live_file, staging_root=ds)
    assert live_file.read_text(encoding="utf-8") == "live-content"
    with pytest.raises(g.R10StagingPathError):
        g.write_r10_staging_manifest(
            m, ds / "live" / "index.json", staging_root=ds / "live"
        )
    assert live_file.read_text(encoding="utf-8") == "live-content"
    root = tmp_path / "staging"
    with pytest.raises(g.R10StagingPathError):
        g.write_r10_staging_manifest(m, root / "MANIFEST.json", staging_root=root)


def test_writer_io_failures_raise_contract_errors_not_builtins(tmp_path: Path) -> None:
    m = _build(_bundle("canonical_driver"), _bundle("canonical_7iron"))
    root = tmp_path / "staging" / "r10"
    root.mkdir(parents=True)
    blocker = root / "blocker.json"
    blocker.write_text("x", encoding="utf-8")
    with pytest.raises(g.R10StagingContractError):
        g.write_r10_staging_manifest(m, blocker / "MANIFEST.json", staging_root=root)
    dest_dir = root / "MANIFEST.json"
    dest_dir.mkdir()
    with pytest.raises(g.R10StagingContractError):
        g.write_r10_staging_manifest(m, dest_dir, staging_root=root)


def test_writer_rejects_filesystem_root_staging_root(tmp_path: Path) -> None:
    m = _build(_bundle("canonical_driver"), _bundle("canonical_7iron"))
    with pytest.raises(g.R10StagingPathError):
        g.write_r10_staging_manifest(
            m, tmp_path / "MANIFEST.json", staging_root=Path(tmp_path.anchor)
        )


def test_build_rejects_live_write_mode_and_flag() -> None:
    bundles = (_bundle("canonical_driver"), _bundle("canonical_7iron"))
    with pytest.raises(g.R10StagingPathError):
        g.build_r10_staging_manifest(
            bundles,
            pinned_driver_head_sha256=PINNED_SHA,
            generated_at_utc="2026-12-17T12:00:00Z",
            write_mode="live",
            provenance_validator=_prov_ok,
        )
    with pytest.raises(g.R10StagingPathError):
        g.build_r10_staging_manifest(
            bundles,
            pinned_driver_head_sha256=PINNED_SHA,
            generated_at_utc="2026-12-17T12:00:00Z",
            live_datastore_write_permitted=True,
            provenance_validator=_prov_ok,
        )


@pytest.mark.parametrize(
    "bad_pin", [True, 5, "z" * 64, g.EMPTY_SHA256, "short", 1.5, float("nan")]
)
def test_build_rejects_bad_pinned_sha(bad_pin: object) -> None:
    with pytest.raises(g.R10StagingContractError):
        g.build_r10_staging_manifest(
            (_bundle("canonical_driver"), _bundle("canonical_7iron")),
            pinned_driver_head_sha256=cast(Any, bad_pin),
            generated_at_utc="2026-12-17T12:00:00Z",
            provenance_validator=_prov_ok,
        )


@pytest.mark.parametrize(
    ("field", "bad_path"),
    [
        ("npz_relpath", "staging/r10/bundles/canonical_driver.json"),
        ("provenance_relpath", "staging/r10/bundles/canonical_driver.json"),
        (
            "provenance_relpath",
            "/Users/dev/staging/r10/canonical_driver.provenance.json",
        ),
    ],
)
def test_build_rejects_bad_bundle_extensions_and_private_prefix(
    field: str, bad_path: str
) -> None:
    drv = replace(_bundle("canonical_driver"), **cast(Any, {field: bad_path}))
    with pytest.raises(g.R10StagingContractError):
        _build(drv, _bundle("canonical_7iron"))


def test_ac03_rejects_bad_labels_indices_tiles_and_duplicate_sheet() -> None:
    drv, iron = _bundle("canonical_driver"), _bundle("canonical_7iron")
    p0 = drv.contact_sheet_panels[0]
    variants = (
        replace(p0, keyframe_labels=("address", "top")),
        replace(p0, keyframe_indices=(1000, 1012, 1024, 1034, 1048)),
        replace(p0, keyframe_indices=(0, 12, 12, 34, 48)),
        replace(p0, tile_pixel_stds=np.array([0.5, 2.0, 2.0, 2.0, 2.0])),
        replace(p0, adjacent_tile_l1_deltas=np.array([0.5, 2.0, 2.0, 2.0])),
        replace(
            p0,
            contact_sheet_relpath=drv.contact_sheet_panels[1].contact_sheet_relpath,
            sheet_sha256=drv.contact_sheet_panels[1].sheet_sha256,
        ),
        replace(p0, sheet_sha256=drv.contact_sheet_panels[1].sheet_sha256),
    )
    for bad_panel in variants:
        panels = (bad_panel, *drv.contact_sheet_panels[1:])
        with pytest.raises(g.R10ContactSheetParityError):
            _build(
                replace(drv, contact_sheet_panels=panels),
                iron,
            )


def test_plain_tamper_without_reseal_fails_verify() -> None:
    m = _build(_bundle("canonical_driver"), _bundle("canonical_7iron"))
    tampered_stamp = replace(m, generated_at_utc="2026-12-18T12:00:00Z")
    assert g.verify_r10_staging_manifest_digest(tampered_stamp) is False
    tampered_clubs = replace(
        m,
        clubs={
            **m.clubs,
            "canonical_driver": {
                **m.clubs["canonical_driver"],
                "max_pose_spread_rad": 0.0,
            },
        },
    )
    assert g.verify_r10_staging_manifest_digest(tampered_clubs) is False


def test_resealed_max_spread_mismatch_fails_verify() -> None:
    m = _build(_bundle("canonical_driver"), _bundle("canonical_7iron"))
    forged = _reseal(
        m,
        **_club_edit("canonical_driver", max_pose_spread_rad=0.0)(m),
    )
    assert g.verify_r10_staging_manifest_digest(forged) is False


def test_build_rejects_a_pin_that_is_not_the_committed_driver_head() -> None:
    fake = "1" * 64
    drv = replace(_bundle("canonical_driver"), clubhead_asset_sha256=fake)
    with pytest.raises(g.R10HeldAssetViolationError, match="HELD_DRIVER_HEAD"):
        g.build_r10_staging_manifest(
            (drv, _bundle("canonical_7iron")),
            pinned_driver_head_sha256=fake,
            generated_at_utc="2026-12-17T12:00:00Z",
            provenance_validator=_prov_ok,
        )


@pytest.mark.parametrize("existing", ['{"live": true}', "not json", "[1]", "\udcff"])
def test_writer_refuses_to_overwrite_a_non_manifest_file(
    tmp_path: Path, existing: str
) -> None:
    m = _build(_bundle("canonical_driver"), _bundle("canonical_7iron"))
    root = tmp_path / "staging" / "r10"
    root.mkdir(parents=True)
    target = root / "index.json"
    target.write_bytes(existing.encode("utf-8", "surrogateescape"))
    before = target.read_bytes()
    with pytest.raises(g.R10StagingPathError, match="overwrite"):
        g.write_r10_staging_manifest(m, target, staging_root=root)
    assert target.read_bytes() == before


def test_writer_replaces_an_earlier_r10_manifest(tmp_path: Path) -> None:
    m = _build(_bundle("canonical_driver"), _bundle("canonical_7iron"))
    root = tmp_path / "staging" / "r10"
    first = g.write_r10_staging_manifest(m, root / "m.json", staging_root=root)
    assert g.write_r10_staging_manifest(m, first, staging_root=root) == first


def test_writer_rejects_an_r10_folder_outside_a_staging_tree(tmp_path: Path) -> None:
    m = _build(_bundle("canonical_driver"), _bundle("canonical_7iron"))
    live = tmp_path / "swing-datastore"
    with pytest.raises(g.R10StagingPathError, match="namespace"):
        g.write_r10_staging_manifest(m, live / "r10" / "m.json", staging_root=live)
    assert not live.exists()


def test_uncopyable_provenance_payload_is_not_deep_copied() -> None:
    drv = replace(
        _bundle("canonical_driver"),
        provenance_payload={"lineage_ok": True, "handle": threading.Lock()},
    )
    assert g.verify_r10_staging_manifest_digest(_build(drv, _bundle("canonical_7iron")))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("keyframe_labels", ["address"]),
        ("keyframe_indices", [0, 12, 12, 34, 48]),
        ("keyframe_indices", [1, 13, 25, 35, 49]),
        ("tile_pixel_stds", [0.0] * 5),
        ("adjacent_tile_l1_deltas", [0.0] * 4),
    ],
)
def test_sealed_record_keeps_tile_evidence_the_verifier_rechecks(
    field: str, value: object
) -> None:
    built = _build(_bundle("canonical_driver"), _bundle("canonical_7iron"))
    reloaded = json.loads(json.dumps(asdict(built)))
    assert g.verify_r10_staging_manifest_digest(
        g.R10StagingIngestManifestV1(**reloaded)
    )
    panels = reloaded["clubs"]["canonical_driver"]["contact_sheet_panels"]
    assert panels[0]["tile_pixel_stds"] == [14.2, 16.5, 18.1, 19.4, 15.0]
    panels[0][field] = value
    forged = _reseal(built, clubs=reloaded["clubs"])
    assert g.verify_r10_staging_manifest_digest(forged) is False
