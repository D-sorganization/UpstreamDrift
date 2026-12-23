"""OpenCV Zoo SFace embeddings for the likeness QC gate (#16719).

:func:`face_qc.score_likeness` compares two injected SFace embeddings and
:class:`face_determinism.DeterminismPin` names what a host must hold fixed for
that verdict to be comparable. This adapter produces both from one object: it
opens the ONNX checkpoint only when its SHA-256 equals the provenance
manifest's pin, runs it on the CPU at a fixed thread count, and reports the pin
it actually ran under.

The five landmarks are supplied by the caller in the order of
:data:`face_determinism.SFACE_ALIGNMENT_TEMPLATE`; no detector runs here. The
crop is OpenCV's own ``FaceRecognizerSF.alignCrop``, which holds that template
internally, so the pinned template digest is the declared one and is not read
back from the installed build. OpenCV is an optional dependency and is imported
only when an embedder is opened. The checkpoint is never downloaded here.
"""

from __future__ import annotations

import hashlib
import importlib
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.shared.python.model_appearance.face_determinism import (
    DeterminismPin,
    pin_from_manifest,
)

SFACE_EMBEDDING_SIZE = 128
# FaceDetectorYN row: box (0-3), five x, y landmarks (4-13), score (14).
_ROW_SIZE = 15
_ROW_LANDMARKS = slice(4, 14)


class FaceEmbeddingError(RuntimeError):
    """The checkpoint, OpenCV or its output cannot support a likeness verdict."""


def _pinned_sha256() -> str:
    """The manifest's SFace checkpoint hash."""
    return pin_from_manifest(opencv_build="unused", thread_count=1).sface_onnx_sha256


def _load_cv2() -> Any:
    try:
        return importlib.import_module("cv2")
    except ImportError as exc:
        raise FaceEmbeddingError(
            "SFace embeddings need OpenCV (install the 'analysis' extra)"
        ) from exc


def _verified_bytes(model_path: Path) -> bytes:
    """The checkpoint's bytes, refused unless they hash to the manifest pin."""
    try:
        data = model_path.read_bytes()
    except OSError as exc:
        raise FaceEmbeddingError("cannot read the SFace checkpoint") from exc
    if hashlib.sha256(data).hexdigest() != _pinned_sha256():
        raise FaceEmbeddingError("SFace checkpoint sha256 differs from the manifest")
    return data


def _bgr_image(image: object) -> NDArray[np.uint8]:
    array = np.asarray(image)
    if array.dtype != np.uint8 or array.ndim != 3 or array.shape[2] != 3:
        raise ValueError("image must be an (H, W, 3) uint8 BGR array")
    if array.size == 0:
        raise ValueError("image must not be empty")
    return np.ascontiguousarray(array)


def _landmarks(value: object, height: int, width: int) -> NDArray[np.float64]:
    """Five in-image points that wind like the template (not mirrored or flat)."""
    raw = np.asarray(value)
    if raw.shape != (5, 2) or raw.dtype.kind not in "iuf":
        raise ValueError("landmarks must be a real (5, 2) pixel array")
    points = raw.astype(np.float64)
    if not np.isfinite(points).all():
        raise ValueError("landmarks must be finite")
    if (points < 0.0).any() or (points > (width - 1, height - 1)).any():
        raise ValueError("landmarks must lie inside the image")
    right_eye, left_eye, _, right_mouth, left_mouth = points
    eyes = left_eye - right_eye
    down = (right_mouth + left_mouth - right_eye - left_eye) / 2.0
    if eyes[0] * down[1] - eyes[1] * down[0] <= 0.0:
        raise ValueError(
            "landmarks are mirrored or collinear; expected right eye, left eye, "
            "nose tip, right mouth corner, left mouth corner"
        )
    return points


@contextmanager
def _pinned_threads(cv2: Any, count: int) -> Iterator[None]:
    """Hold OpenCV's process-wide thread count at ``count``, then restore it."""
    previous = cv2.getNumThreads()
    cv2.setNumThreads(count)
    try:
        if cv2.getNumThreads() != count:
            raise FaceEmbeddingError(f"OpenCV did not accept a thread count of {count}")
        yield
    finally:
        cv2.setNumThreads(previous)


@dataclass(frozen=True)
class SFaceEmbedder:
    """An opened, hash-verified SFace network; build with :func:`open_sface_embedder`."""

    pin: DeterminismPin
    _cv2: Any
    _recognizer: Any

    def embed(self, image: object, landmarks: object) -> NDArray[np.float64]:
        """The SFace embedding of one face.

        Preconditions: ``image`` is ``(H, W, 3)`` uint8 BGR; ``landmarks`` are
        five in-image pixel points ordered subject's right eye, left eye, nose
        tip, right mouth corner, left mouth corner. Postcondition: a finite,
        non-zero float64 vector of :data:`SFACE_EMBEDDING_SIZE` values, computed
        at ``pin.thread_count`` threads. The thread count is process-wide in
        OpenCV, so do not run other OpenCV work concurrently.
        """
        pixels = _bgr_image(image)
        points = _landmarks(landmarks, *pixels.shape[:2])
        row = np.zeros((1, _ROW_SIZE), dtype=np.float32)
        row[0, _ROW_LANDMARKS] = points.ravel()
        with _pinned_threads(self._cv2, self.pin.thread_count):
            crop = self._recognizer.alignCrop(pixels, row)
            output = self._recognizer.feature(crop)
        vector = np.array(output, dtype=np.float64).ravel()
        if vector.size != SFACE_EMBEDDING_SIZE:
            raise FaceEmbeddingError(f"SFace embedding has {vector.size} values")
        if not np.isfinite(vector).all() or not vector.any():
            raise FaceEmbeddingError("SFace embedding is non-finite or zero")
        return vector


def open_sface_embedder(
    model_path: Path, *, thread_count: int = 1, cv2_module: Any = None
) -> SFaceEmbedder:
    """Open the pinned SFace checkpoint on the CPU.

    Preconditions: ``model_path`` holds exactly the manifest's checkpoint and
    ``thread_count`` is a positive int. The bytes that were hashed are the bytes
    OpenCV loads. ``cv2_module`` replaces the lazily imported ``cv2``. Raises
    :class:`FaceEmbeddingError` for an unreadable or unpinned checkpoint or a
    missing OpenCV.
    """
    data = _verified_bytes(model_path)
    cv2 = _load_cv2() if cv2_module is None else cv2_module
    build = hashlib.sha256(cv2.getBuildInformation().encode("utf-8")).hexdigest()
    pin = pin_from_manifest(
        opencv_build=f"{cv2.__version__} build {build[:16]}",
        thread_count=thread_count,
    )
    recognizer = cv2.FaceRecognizerSF.create(
        "onnx",
        np.frombuffer(data, dtype=np.uint8),
        np.empty(0, dtype=np.uint8),
        cv2.dnn.DNN_BACKEND_OPENCV,
        cv2.dnn.DNN_TARGET_CPU,
    )
    return SFaceEmbedder(pin, cv2, recognizer)
