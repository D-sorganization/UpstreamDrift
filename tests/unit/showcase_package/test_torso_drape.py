"""Posed chest drape on synthetic cloth (#18408)."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.showcase_package import torso_drape

pytestmark = pytest.mark.unit


def grid(n=21):
    """Front panel facing +x: y lateral, z up, with a pointed bump in the chest."""
    y, z = np.meshgrid(np.linspace(-0.2, 0.2, n), np.linspace(0.0, 0.6, n))
    x = 0.05 * np.exp(-((y - 0.08) ** 2 + (z - 0.4) ** 2) / 0.03**2)
    v = np.stack([x, y, z], -1).reshape(-1, 3)
    i = np.arange(n * n).reshape(n, n)
    a, b, c, d = i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]
    faces = np.concatenate(
        [np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)]
    )
    return v, faces


def test_drape_flattens_a_posed_chest_bump_and_keeps_the_rest() -> None:
    v, faces = grid()
    weight = torso_drape.chest_weight(v)
    out = torso_drape.drape(v, faces, weight)
    assert out[:, 0].max() < 0.4 * v[:, 0].max()
    np.testing.assert_array_equal(out[weight == 0], v[weight == 0])


def test_carried_points_follow_the_cloth() -> None:
    v, faces = grid()
    out = torso_drape.drape(v, faces, torso_drape.chest_weight(v))
    under = v - [0.005, 0.0, 0.0]
    moved = torso_drape.carry(under, v, out)
    assert (moved[:, 0] <= out[:, 0] - 0.004).mean() > 0.95
    far = v - [0.5, 0.0, 0.0]
    np.testing.assert_array_equal(torso_drape.carry(far, v, out), far)


def test_drape_frames_moves_every_posed_frame_and_rejects_a_wrong_rest_shirt() -> None:
    v, faces = grid()
    skins = [{"name": "body_skin_shirt", "va": 0, "vn": len(v), "faces": faces}]
    frames = np.stack([v, v])
    assert torso_drape.drape_frames(skins, frames, v) > 0.02
    assert frames[:, :, 0].max() < 0.4 * v[:, 0].max()
    with pytest.raises(ValueError):
        torso_drape.drape_frames(skins, frames, v[:-1])


def test_trim_stays_on_top_of_the_draped_cloth() -> None:
    v, faces = grid()
    out = torso_drape.drape(v, faces, torso_drape.chest_weight(v))
    centres = v[faces].mean(axis=1)
    trim = centres + [0.002, 0.0, 0.0]
    moved = torso_drape.ride(trim, faces, v, out)
    height = moved[:, 0] - out[faces].mean(axis=1)[:, 0]
    assert height.min() > 0.001


@pytest.fixture
def evaluated_package():
    """Synthetic chest, posed forearm/wrist rings, hands, trim and club samples."""
    v, faces = grid()
    theta = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    ring = np.column_stack([np.zeros(16), np.cos(theta), np.sin(theta)]) * 0.002
    ring += v[np.argmax(v[:, 0])] - [0.005, 0, 0]
    cuff = np.concatenate([ring, ring + [0.01, 0, 0]])
    torso = v - [0.005, 0, 0]
    skin = np.concatenate([torso, cuff])
    trim = v + [0.002, 0, 0]
    i, j = np.arange(16), np.roll(np.arange(16), -1)
    cf = np.concatenate([np.stack([i, j, i + 16], 1), np.stack([j, j + 16, i + 16], 1)])
    topologies = [faces, np.concatenate([faces, cf + len(v)]), faces, cf]
    parts = [v, skin, trim, cuff + [0.02, 0, 0]]
    names = ["body_skin_shirt", "body_skin_skin", "body_skin_placket", "hand_skin_R"]
    skins, offset = [], 0
    for name, part, topology in zip(names, parts, topologies, strict=True):
        skins.append(
            {"name": name, "va": offset, "vn": len(part), "faces": topology.tolist()}
        )
        offset += len(part)
    posed = np.concatenate(parts)
    rest_skin = skin.copy()
    rest_skin[len(v) :, 1] += 0.5  # Forearm bind region is outside the shirt.
    return skins, np.stack([posed, posed + [1, -2, 0.3]]), v, rest_skin


def test_evaluated_wrist_and_contact_geometry_survives_near_chest(evaluated_package):
    import json
    from pathlib import Path

    from src.shared.python.model_appearance.hand_backends.wrist_blend_gate import (
        WristBlendGateConfig,
        measure_cuff_surface_step,
        verify_cuff_surface_step,
    )

    path = (
        Path(__file__).resolve().parents[3] / "scripts/config/hand_visual_quality.json"
    )
    config = json.loads(path.read_text())
    gate = WristBlendGateConfig.from_mapping(config["blended_wrist_gate_15329"])
    skins, frames, rest_shirt, rest_skin = evaluated_package
    before = frames.copy()
    torso_drape.drape_frames(skins, frames, rest_shirt, rest_skin=rest_skin)
    skin = skins[1]
    wrist = slice(skin["va"] + len(rest_shirt), skin["va"] + skin["vn"])
    np.testing.assert_array_equal(frames[:, wrist], before[:, wrist])
    hand = slice(skins[-1]["va"], None)
    np.testing.assert_array_equal(frames[:, hand], before[:, hand])
    # Evaluated seam gaps, forearm edge lengths and hand-to-cuff contact distances.
    for vertices in (before, frames):
        cuff = vertices[:, wrist].reshape(2, 2, 16, 3)
        np.testing.assert_allclose(
            np.linalg.norm(cuff[:, 1] - cuff[:, 0], axis=-1), 0.01
        )
        for proximal, distal in cuff:
            normals = proximal - proximal.mean(axis=0)
            metric = measure_cuff_surface_step(
                proximal_ring_m=proximal,
                distal_ring_m=distal,
                proximal_normals=normals,
                distal_normals=normals,
                rest_edge_length_m=0.01,
                wrist_bend_deg=25.0,
            )
            verify_cuff_surface_step(metric, gate)
        contact = np.linalg.norm(vertices[:, hand] - vertices[:, wrist], axis=-1)
        np.testing.assert_allclose(contact, 0.02)  # No penetration or new gap.
    # This deliberately defective nearest-posed-cloth rule moves the wrist.
    bad = torso_drape.carry(
        before[0, wrist], before[0, : len(rest_shirt)], frames[0, : len(rest_shirt)]
    )
    assert np.linalg.norm(bad - before[0, wrist], axis=-1).max() > 0.01
    assert not np.array_equal(
        frames[:, : len(rest_shirt)], before[:, : len(rest_shirt)]
    )


def test_skin_without_bind_geometry_fails_before_mutation(evaluated_package):
    skins, frames, shirt, _ = evaluated_package
    before = frames.copy()
    with pytest.raises(ValueError, match="rest_skin"):
        torso_drape.drape_frames(skins, frames, shirt)
    np.testing.assert_array_equal(frames, before)


def test_package_command_processes_export_and_preserves_other_arrays(
    tmp_path, evaluated_package
):
    import json

    from scripts.showcase_package.__main__ import main
    from src.shared.python.anatomical_angles.wrist_rom import evaluate_rom

    skins, frames, shirt, skin = evaluated_package
    static, mesh, rest = [tmp_path / n for n in ("static.json", "mesh.npz", "rest.npz")]
    static.write_text(json.dumps({"skins": skins, "geoms": []}), encoding="utf-8")
    np.savez(
        mesh,
        V=frames,
        X=np.zeros((2, 1, 3)),
        R=np.tile(np.eye(3), (2, 1, 1)),
        wrist_angles=np.zeros((2, 2, 3)),
    )
    np.savez(rest, rest_shirt=shirt, rest_skin=skin)
    output = tmp_path / "draped.npz"
    assert main([str(static), str(mesh), str(rest), str(output)]) == 0
    with np.load(output, allow_pickle=False) as draped, np.load(mesh) as source:
        assert not np.array_equal(draped["V"], source["V"])
        for key in ("X", "R", "wrist_angles"):
            np.testing.assert_array_equal(draped[key], source[key])
        assert not evaluate_rom(draped["wrist_angles"].reshape(-1, 3)).violated.any()
        assert main([str(static), str(mesh), str(rest), str(mesh)]) != 0
    receipt = json.loads(output.with_suffix(".json").read_text())
    assert receipt["status"] == "appearance-only-unvalidated"
    assert len(receipt["source_sha256"]) == 64
