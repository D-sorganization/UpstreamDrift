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
