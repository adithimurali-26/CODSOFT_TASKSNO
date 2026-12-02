"""
face_comparator.py  (Stage 3 — Face Comparison via Pretrained Embeddings)
------------------------------------------------------------------------
Compares two consent-based face images by:
1. Detecting faces with the existing MediaPipe detector (`face_detector.py`).
2. Validating single-face presence (or optionally selecting the largest face
   with an explicit warning) to avoid ambiguous comparisons.
3. Preparing a square-padded 112x112 BGR face crop for each detected face.
4. Extracting 128-D face embeddings using a modular `FaceEmbedder` interface
   backed by OpenCV Zoo's pretrained SFace model (Apache 2.0 license).
5. Computing cosine similarity and comparing against SFace's published
   cosine threshold (0.363).

Privacy:
- All images and embeddings stay strictly in memory for the current request.
- No biometric images or embeddings are persisted to disk or a database.
"""

from __future__ import annotations

import urllib.request
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, NamedTuple, Optional, Tuple

import cv2
import numpy as np

from face_detector import (
    DEFAULT_MIN_CONFIDENCE,
    DEFAULT_MODEL_SELECTION,
    FaceResult,
    bgr_to_rgb,
    detect_faces,
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SFACE_MODEL_FILENAME = "face_recognition_sface_2021dec.onnx"
SFACE_MODEL_URL = (
    "https://huggingface.co/opencv/face_recognition_sface/resolve/main/"
    "face_recognition_sface_2021dec.onnx"
)
SFACE_MODEL_PATH = Path(__file__).resolve().parent / "models" / SFACE_MODEL_FILENAME

# OpenCV SFace official cosine similarity threshold (from OpenCV FaceRecognizerSF docs)
DEFAULT_COSINE_THRESHOLD: float = 0.363
SFACE_INPUT_SIZE: Tuple[int, int] = (112, 112)
CROP_PADDING_RATIO: float = 0.15


# ---------------------------------------------------------------------------
# Structured result
# ---------------------------------------------------------------------------

class ComparisonResult(NamedTuple):
    """Outcome of comparing two face images."""
    cosine_similarity: float
    is_similar: bool
    threshold: float
    face1: FaceResult
    face2: FaceResult
    annotated_img1: np.ndarray   # BGR
    annotated_img2: np.ndarray   # BGR
    crop1_rgb: np.ndarray        # 112x112 RGB
    crop2_rgb: np.ndarray        # 112x112 RGB
    warnings: List[str]


# ---------------------------------------------------------------------------
# Modular Embedder Interface
# ---------------------------------------------------------------------------

class FaceEmbedder(ABC):
    """Abstract base class so the embedding model can be swapped independently."""

    @abstractmethod
    def embed(self, face_bgr_112: np.ndarray) -> np.ndarray:
        """Return a 1-D L2-normalized embedding vector for a 112x112 BGR face crop."""


class SFaceEmbedder(FaceEmbedder):
    """
    OpenCV Zoo SFace embedder (`cv2.FaceRecognizerSF`, Apache 2.0 license).
    Produces 128-D embeddings and requires no external deep-learning runtime.
    """

    def __init__(self, model_path: Path = SFACE_MODEL_PATH) -> None:
        if not hasattr(cv2, "FaceRecognizerSF"):
            raise RuntimeError(
                "cv2.FaceRecognizerSF is not available in this OpenCV build. "
                "Please install opencv-python>=4.9.0."
            )
        resolved = self._ensure_model(model_path)
        self._recognizer = cv2.FaceRecognizerSF.create(resolved, "")

    @staticmethod
    def _ensure_model(model_path: Path) -> str:
        if model_path.exists() and model_path.stat().st_size > 0:
            return str(model_path)

        model_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            import ssl
            import subprocess
            try:
                import certifi
                ctx = ssl.create_default_context(cafile=certifi.where())
            except ImportError:
                ctx = ssl.create_default_context()

            try:
                with urllib.request.urlopen(SFACE_MODEL_URL, context=ctx, timeout=120) as resp:
                    model_path.write_bytes(resp.read())
            except urllib.error.URLError:
                # Fallback to system curl (uses macOS SecureTransport / Keychain certs)
                subprocess.run(
                    ["curl", "-L", "-sS", "--fail", "-o", str(model_path), SFACE_MODEL_URL],
                    check=True,
                    timeout=120,
                )
        except Exception as exc:
            raise RuntimeError(
                f"Could not download SFace model '{SFACE_MODEL_FILENAME}': {exc}\n"
                f"Download manually from:\n  {SFACE_MODEL_URL}\n"
                f"and save to:\n  {model_path}"
            ) from exc
        return str(model_path)

    def embed(self, face_bgr_112: np.ndarray) -> np.ndarray:
        if face_bgr_112.shape[:2] != SFACE_INPUT_SIZE:
            face_bgr_112 = cv2.resize(
                face_bgr_112, SFACE_INPUT_SIZE, interpolation=cv2.INTER_AREA
            )
        feat = self._recognizer.feature(face_bgr_112)
        vec = np.asarray(feat, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec


# ---------------------------------------------------------------------------
# Face preparation & similarity helpers
# ---------------------------------------------------------------------------

def prepare_face_crop(
    image_bgr: np.ndarray,
    box: Tuple[int, int, int, int],
    padding_ratio: float = CROP_PADDING_RATIO,
    output_size: Tuple[int, int] = SFACE_INPUT_SIZE,
) -> np.ndarray:
    """
    Extract a square-padded BGR crop around `box` and resize to `output_size`.
    """
    ih, iw = image_bgr.shape[:2]
    x, y, w, h = box
    cx = x + w / 2.0
    cy = y + h / 2.0
    side = max(w, h) * (1.0 + 2.0 * padding_ratio)

    x1 = max(0, int(round(cx - side / 2.0)))
    y1 = max(0, int(round(cy - side / 2.0)))
    x2 = min(iw, int(round(cx + side / 2.0)))
    y2 = min(ih, int(round(cy + side / 2.0)))

    crop = image_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        raise ValueError("Detected face region is empty after clamping to image bounds.")

    return cv2.resize(crop, output_size, interpolation=cv2.INTER_AREA)


def cosine_similarity(emb1: np.ndarray, emb2: np.ndarray) -> float:
    """Compute cosine similarity in [-1.0, 1.0] between two 1-D embeddings."""
    v1 = np.asarray(emb1, dtype=np.float32).reshape(-1)
    v2 = np.asarray(emb2, dtype=np.float32).reshape(-1)
    denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
    if denom == 0.0:
        return 0.0
    return float(np.dot(v1, v2) / denom)


def _select_single_face(
    faces: List[FaceResult],
    image_label: str,
    allow_largest_on_multi: bool,
    warnings: List[str],
) -> FaceResult:
    """Validate that a face is present and handle multi-face ambiguity."""
    if not faces:
        raise ValueError(
            f"No face was detected in {image_label}. "
            "Please upload a clear, front-facing photo or lower Min Confidence."
        )

    if len(faces) > 1:
        if not allow_largest_on_multi:
            raise ValueError(
                f"{len(faces)} faces were detected in {image_label}. "
                "To avoid ambiguous comparisons, please upload an image with a single face "
                "(or enable 'Auto-select largest face' below)."
            )
        # Pick the face with the largest bounding-box area
        chosen = max(faces, key=lambda fr: fr.box[2] * fr.box[3])
        warnings.append(
            f"{image_label} contains {len(faces)} faces; automatically selected the largest face."
        )
        return chosen

    return faces[0]


# ---------------------------------------------------------------------------
# Public Comparison API
# ---------------------------------------------------------------------------

def compare_faces(
    image1_bgr: np.ndarray,
    image2_bgr: np.ndarray,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    model_selection: int = DEFAULT_MODEL_SELECTION,
    threshold: float = DEFAULT_COSINE_THRESHOLD,
    allow_largest_on_multi: bool = False,
    embedder: Optional[FaceEmbedder] = None,
) -> ComparisonResult:
    """
    Detect faces in both images, compute embeddings, and compare them.

    Raises
    ------
    ValueError : If either image has 0 faces, or >1 faces when `allow_largest_on_multi` is False.
    """
    ann1, faces1 = detect_faces(
        image1_bgr,
        min_confidence=min_confidence,
        model_selection=model_selection,
    )
    ann2, faces2 = detect_faces(
        image2_bgr,
        min_confidence=min_confidence,
        model_selection=model_selection,
    )

    warnings: List[str] = []
    face1 = _select_single_face(faces1, "Image 1", allow_largest_on_multi, warnings)
    face2 = _select_single_face(faces2, "Image 2", allow_largest_on_multi, warnings)

    crop1_bgr = prepare_face_crop(image1_bgr, face1.box)
    crop2_bgr = prepare_face_crop(image2_bgr, face2.box)

    active_embedder = embedder if embedder is not None else SFaceEmbedder()
    emb1 = active_embedder.embed(crop1_bgr)
    emb2 = active_embedder.embed(crop2_bgr)

    score = cosine_similarity(emb1, emb2)
    is_similar = score >= threshold

    return ComparisonResult(
        cosine_similarity=score,
        is_similar=is_similar,
        threshold=threshold,
        face1=face1,
        face2=face2,
        annotated_img1=ann1,
        annotated_img2=ann2,
        crop1_rgb=bgr_to_rgb(crop1_bgr),
        crop2_rgb=bgr_to_rgb(crop2_bgr),
        warnings=warnings,
    )
