"""SFace embedding adapter: checkpoint pinning, alignment input and refusals
(#16719). OpenCV is injected, so no weight file or photograph is needed here.
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.shared.python.model_appearance import face_embedding
from src.shared.python.model_appearance.face_determinism import (
    SFACE_ALIGNMENT_TEMPLATE,
    pin_from_manifest,
)
from src.shared.python.model_appearance.face_embedding import (
    SFACE_EMBEDDING_SIZE,
    FaceEmbeddingError,
    open_sface_embedder,
)
from src.shared.python.model_appearance.face_qc import cosine_similarity

pytestmark = pytest.mark.unit

WEIGHTS = b"stand-in checkpoint bytes"
# Eye pair, nose tip, mouth corners: subject's right first, image y down.
LANDMARKS = np.array(SFACE_ALIGNMENT_TEMPLATE) * 2.0 + 10.0
IMAGE = np.random.default_rng(16719).integers(0, 256, (260, 300, 3), dtype=np.uint8)


class FakeCv2:
    """Records what the adapter hands to OpenCV and keeps a global thread count."""

    __version__ = "4.13.0"
    dnn = SimpleNamespace(DNN_BACKEND_OPENCV=3, DNN_TARGET_CPU=0)

    def __init__(self) -> None:
        self.threads = 8
        self.threads_seen: list[int] = []
        self.rows: list[np.ndarray] = []
        self.created: list[tuple[Any, ...]] = []
        self.feature_out: Any = None
        self.honour_threads = True
        self.FaceRecognizerSF = SimpleNamespace(create=self._create)

    def getBuildInformation(self) -> str:  # noqa: N802 - OpenCV name
        return "General configuration for OpenCV 4.13.0"

    def getNumThreads(self) -> int:  # noqa: N802 - OpenCV name
        return self.threads

    def setNumThreads(self, count: int) -> None:  # noqa: N802 - OpenCV name
        if self.honour_threads:
            self.threads = count

    def _create(self, *args: Any) -> FakeCv2:
        self.created.append(args)
        return self

    def alignCrop(self, image: np.ndarray, row: np.ndarray) -> np.ndarray:  # noqa: N802
        self.rows.append(row)
        return image[:112, :112]

    def feature(self, crop: np.ndarray) -> Any:
        self.threads_seen.append(self.threads)
        if self.feature_out is not None:
            return self.feature_out
        flat = crop.astype(np.float32).ravel()[:SFACE_EMBEDDING_SIZE]
        return (flat + 1.0).reshape(1, -1)


@pytest.fixture
def weights(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A file whose hash the (substituted) manifest pin matches."""
    path = tmp_path / "sface.onnx"
    path.write_bytes(WEIGHTS)
    digest = hashlib.sha256(WEIGHTS).hexdigest()
    monkeypatch.setattr(face_embedding, "_pinned_sha256", lambda: digest)
    return path


def test_unpinned_checkpoint_never_reaches_opencv(tmp_path: Path) -> None:
    path = tmp_path / "other.onnx"
    path.write_bytes(WEIGHTS)
    cv2 = FakeCv2()
    with pytest.raises(FaceEmbeddingError, match="sha256"):
        open_sface_embedder(path, cv2_module=cv2)
    with pytest.raises(FaceEmbeddingError, match="cannot read"):
        open_sface_embedder(tmp_path / "missing.onnx", cv2_module=cv2)
    assert cv2.created == []


def test_verified_bytes_are_what_opencv_loads_on_cpu(weights: Path) -> None:
    cv2 = FakeCv2()
    embedder = open_sface_embedder(weights, thread_count=2, cv2_module=cv2)
    ((framework, model, config, backend, target),) = cv2.created
    assert (framework, backend, target) == ("onnx", 3, 0)
    assert model.tobytes() == WEIGHTS and config.size == 0
    build = hashlib.sha256(cv2.getBuildInformation().encode()).hexdigest()[:16]
    assert embedder.pin == pin_from_manifest(
        opencv_build=f"4.13.0 build {build}", thread_count=2
    )


def test_embedding_is_gate_ready_and_restores_threads(weights: Path) -> None:
    cv2 = FakeCv2()
    embedder = open_sface_embedder(weights, cv2_module=cv2)
    first, second = embedder.embed(IMAGE, LANDMARKS), embedder.embed(IMAGE, LANDMARKS)
    assert first.shape == (SFACE_EMBEDDING_SIZE,) and first.dtype == np.float64
    np.testing.assert_array_equal(first, second)
    assert cosine_similarity(first, second) == pytest.approx(1.0)
    assert cv2.threads_seen == [1, 1] and cv2.threads == 8
    row = cv2.rows[0]
    assert row.shape == (1, 15) and row.dtype == np.float32
    np.testing.assert_allclose(row[0, 4:14].reshape(5, 2), LANDMARKS, rtol=1e-6)


@pytest.mark.parametrize(
    "landmarks",
    [
        LANDMARKS[[1, 0, 2, 4, 3]],  # left and right swapped: a mirrored crop
        np.column_stack([LANDMARKS[:, 0], np.full(5, 20.0)]),  # collinear
        LANDMARKS[:4],
        LANDMARKS + 500.0,  # outside the image
        np.where(LANDMARKS[2, 0] == LANDMARKS, np.nan, LANDMARKS),
        LANDMARKS > 0.0,
    ],
    ids=["mirrored", "collinear", "four", "outside", "nan", "bool"],
)
def test_bad_landmarks_are_refused(weights: Path, landmarks: np.ndarray) -> None:
    cv2 = FakeCv2()
    embedder = open_sface_embedder(weights, cv2_module=cv2)
    with pytest.raises(ValueError, match="landmarks"):
        embedder.embed(IMAGE, landmarks)
    assert cv2.rows == []


@pytest.mark.parametrize(
    "image",
    [IMAGE[..., 0], IMAGE / 255.0, IMAGE[:0], np.dstack([IMAGE, IMAGE[..., :1]])],
    ids=["grey", "float", "empty", "alpha"],
)
def test_non_bgr8_image_is_refused(weights: Path, image: np.ndarray) -> None:
    embedder = open_sface_embedder(weights, cv2_module=FakeCv2())
    with pytest.raises(ValueError, match="image"):
        embedder.embed(image, LANDMARKS)


@pytest.mark.parametrize(
    "output",
    [
        np.zeros((1, SFACE_EMBEDDING_SIZE)),
        np.full((1, SFACE_EMBEDDING_SIZE), np.nan),
        np.ones((1, 64)),
    ],
    ids=["zero", "nan", "short"],
)
def test_unusable_network_output_fails_closed(weights: Path, output: Any) -> None:
    cv2 = FakeCv2()
    embedder = open_sface_embedder(weights, cv2_module=cv2)
    cv2.feature_out = output
    with pytest.raises(FaceEmbeddingError, match="embedding"):
        embedder.embed(IMAGE, LANDMARKS)
    assert cv2.threads == 8


def test_thread_pin_must_be_valid_and_honoured(weights: Path) -> None:
    for bad in (0, True, 1.0):
        with pytest.raises((TypeError, ValueError), match="thread_count"):
            open_sface_embedder(weights, thread_count=bad, cv2_module=FakeCv2())  # type: ignore[arg-type]
    cv2 = FakeCv2()
    embedder = open_sface_embedder(weights, cv2_module=cv2)
    cv2.honour_threads = False
    with pytest.raises(FaceEmbeddingError, match="thread"):
        embedder.embed(IMAGE, LANDMARKS)


def test_importing_the_adapter_does_not_import_opencv() -> None:
    code = (
        "import sys, src.shared.python.model_appearance.face_embedding;"
        "sys.exit('cv2' in sys.modules)"
    )
    root = Path(__file__).resolve().parents[3]
    done = subprocess.run([sys.executable, "-c", code], cwd=root, timeout=50)
    assert done.returncode == 0
