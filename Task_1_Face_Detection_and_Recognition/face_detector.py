"""
face_detector.py  (Stage 1 — MediaPipe Tasks Face Detection)
------------------------------------------------------------
Detection engine powered by Google MediaPipe's BlazeFace deep-learning model
via the MediaPipe Tasks Vision API (`mediapipe.tasks.python.vision.FaceDetector`).

Why MediaPipe BlazeFace?
- Trained on millions of faces across diverse angles, lighting, and skin tones.
- Returns a calibrated confidence score per detection.
- Virtually eliminates false positives on clothing or background textures.
- Supports a Group-Photo Multi-Tile mode (2x2 overlapping crops + NMS) so
  smaller faces in wide group photos are detected reliably.

Public API:
    detect_faces(image_bgr, min_confidence, model_selection) -> (annotated_bgr, faces)
    bgr_to_rgb(image_bgr)                                    -> rgb_array
    bytes_to_bgr(image_bytes)                                -> bgr_array | None
"""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import List, NamedTuple, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BOX_COLOR: Tuple[int, int, int] = (0, 200, 0)   # green in BGR
BOX_THICKNESS: int = 2

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE: float = 0.55
FONT_THICKNESS: int = 2

DEFAULT_MIN_CONFIDENCE: float = 0.5
# 0 = Standard single-pass | 1 = Group-photo multi-tile pass
DEFAULT_MODEL_SELECTION: int = 1
DEFAULT_SUPPRESSION_THRESHOLD: float = 0.3
NMS_IOU_THRESHOLD: float = 0.35

MODEL_FILENAME = "blaze_face_short_range.tflite"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
)
MODEL_PATH = Path(__file__).resolve().parent / "models" / MODEL_FILENAME


# ---------------------------------------------------------------------------
# Structured result type
# ---------------------------------------------------------------------------

class FaceResult(NamedTuple):
    """Represents one detected face."""
    box: Tuple[int, int, int, int]   # (x, y, width, height) in pixels
    confidence: float                # 0.0 - 1.0


# ---------------------------------------------------------------------------
# Model & detector helpers
# ---------------------------------------------------------------------------

def _ensure_model() -> str:
    """
    Return the local path to the BlazeFace TFLite model, downloading it from
    Google's official MediaPipe storage if not already present.
    """
    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 0:
        return str(MODEL_PATH)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        import ssl
        import subprocess
        try:
            import certifi
            ctx = ssl.create_default_context(cafile=certifi.where())
        except ImportError:
            ctx = ssl.create_default_context()

        try:
            with urllib.request.urlopen(MODEL_URL, context=ctx, timeout=60) as resp:
                MODEL_PATH.write_bytes(resp.read())
        except urllib.error.URLError:
            # Fallback to system curl (uses macOS SecureTransport / Keychain certs)
            subprocess.run(
                ["curl", "-L", "-sS", "--fail", "-o", str(MODEL_PATH), MODEL_URL],
                check=True,
                timeout=60,
            )
    except Exception as exc:
        raise RuntimeError(
            f"Could not download MediaPipe model '{MODEL_FILENAME}': {exc}\n"
            f"You can download it manually from:\n  {MODEL_URL}\n"
            f"and save it to:\n  {MODEL_PATH}"
        ) from exc

    return str(MODEL_PATH)


def create_detector(min_confidence: float = DEFAULT_MIN_CONFIDENCE) -> vision.FaceDetector:
    """Instantiate a MediaPipe Tasks FaceDetector for single-image inference."""
    model_path = _ensure_model()
    options = vision.FaceDetectorOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.IMAGE,
        min_detection_confidence=min_confidence,
        min_suppression_threshold=DEFAULT_SUPPRESSION_THRESHOLD,
    )
    return vision.FaceDetector.create_from_options(options)


def _detect_on_rgb(
    detector: vision.FaceDetector,
    image_rgb: np.ndarray,
    offset_x: int = 0,
    offset_y: int = 0,
) -> List[FaceResult]:
    """Run MediaPipe FaceDetector on an RGB array and shift boxes by (offset_x, offset_y)."""
    # Ensure contiguous uint8 array for MediaPipe Image
    rgb_contig = np.ascontiguousarray(image_rgb, dtype=np.uint8)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_contig)
    result = detector.detect(mp_image)

    hits: List[FaceResult] = []
    if not result.detections:
        return hits

    for det in result.detections:
        score = float(det.categories[0].score) if det.categories else 0.0
        bbox = det.bounding_box
        x = int(bbox.origin_x) + offset_x
        y = int(bbox.origin_y) + offset_y
        w = int(bbox.width)
        h = int(bbox.height)
        if w > 0 and h > 0:
            hits.append(FaceResult(box=(x, y, w, h), confidence=score))

    return hits


# ---------------------------------------------------------------------------
# Non-Maximum Suppression (deduplication across tiles)
# ---------------------------------------------------------------------------

def _iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    """Intersection-over-Union for two (x, y, w, h) rectangles."""
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax1 + aw, bx1 + bw), min(ay1 + ah, by1 + bh)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def _nms(
    results: List[FaceResult],
    iou_threshold: float = NMS_IOU_THRESHOLD,
) -> List[FaceResult]:
    """Keep highest-confidence box when detections overlap beyond iou_threshold."""
    if not results:
        return []

    ordered = sorted(results, key=lambda fr: fr.confidence, reverse=True)
    kept: List[FaceResult] = []
    for cand in ordered:
        if not any(_iou(cand.box, k.box) > iou_threshold for k in kept):
            kept.append(cand)
    return kept


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

def _draw_boxes(
    image_bgr: np.ndarray,
    results: List[FaceResult],
) -> np.ndarray:
    """Draw numbered green bounding boxes with confidence percentages on a copy."""
    out = image_bgr.copy()
    ih, iw = out.shape[:2]

    # Scale stroke and font with image resolution so boxes stay visible on 4K photos
    res_scale = max(1.0, min(4.0, max(ih, iw) / 800.0))
    thickness = max(BOX_THICKNESS, int(round(BOX_THICKNESS * res_scale)))
    font_scale = FONT_SCALE * res_scale
    font_thickness = max(FONT_THICKNESS, int(round(FONT_THICKNESS * res_scale)))
    pad = max(4, int(round(4 * res_scale)))

    for idx, fr in enumerate(results, start=1):
        x, y, w, h = fr.box
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(iw, x + w)
        y2 = min(ih, y + h)

        cv2.rectangle(out, (x1, y1), (x2, y2), BOX_COLOR, thickness)

        label = f"Face {idx}  {fr.confidence * 100:.0f}%"
        (tw, th), baseline = cv2.getTextSize(label, FONT, font_scale, font_thickness)
        label_y = max(y1 - pad, th + baseline)

        cv2.rectangle(
            out,
            (x1, label_y - th - baseline),
            (x1 + tw + pad, label_y + baseline),
            BOX_COLOR,
            cv2.FILLED,
        )
        cv2.putText(
            out,
            label,
            (x1 + pad // 2, label_y),
            FONT,
            font_scale,
            (255, 255, 255),
            font_thickness,
            cv2.LINE_AA,
        )
    return out


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def detect_faces_with_detector(
    detector: vision.FaceDetector,
    image_bgr: np.ndarray,
    model_selection: int = DEFAULT_MODEL_SELECTION,
) -> Tuple[np.ndarray, List[FaceResult]]:
    """
    Detect faces in a BGR image using an already-open MediaPipe FaceDetector.

    Useful for video processing where reusing one detector across all frames
    avoids reloading the TFLite model on every frame.
    """
    h_img, w_img = image_bgr.shape[:2]
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    raw_hits: List[FaceResult] = _detect_on_rgb(detector, image_rgb)

    # Group-photo boost: 2x2 overlapping tiles (20% overlap) for smaller faces
    if model_selection == 1 and w_img >= 200 and h_img >= 200:
        tile_w = int(w_img * 0.6)
        tile_h = int(h_img * 0.6)
        x_offsets = [0, w_img - tile_w]
        y_offsets = [0, h_img - tile_h]

        for oy in y_offsets:
            for ox in x_offsets:
                crop = image_rgb[oy : oy + tile_h, ox : ox + tile_w]
                raw_hits.extend(_detect_on_rgb(detector, crop, offset_x=ox, offset_y=oy))

    faces = _nms(raw_hits, iou_threshold=NMS_IOU_THRESHOLD)
    faces.sort(key=lambda fr: fr.box[0])

    annotated = _draw_boxes(image_bgr, faces)
    return annotated, faces


def detect_faces(
    image_bgr: np.ndarray,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    model_selection: int = DEFAULT_MODEL_SELECTION,
) -> Tuple[np.ndarray, List[FaceResult]]:
    """
    Detect faces in a BGR image using MediaPipe Face Detection.

    Parameters
    ----------
    image_bgr       : Input image in BGR colour space (from cv2.imdecode).
    min_confidence  : Minimum confidence score in [0.0, 1.0].
    model_selection : 0 = Standard single-pass (fast, portraits / medium groups).
                      1 = Group-photo multi-tile pass (full image + 2x2 overlapping
                          tiles + NMS deduplication for smaller/distant faces).

    Returns
    -------
    annotated : BGR copy of the image with green bounding boxes & confidence labels.
    faces     : List of FaceResult(box=(x, y, w, h), confidence=float) sorted left-to-right.
    """
    with create_detector(min_confidence) as detector:
        return detect_faces_with_detector(
            detector,
            image_bgr,
            model_selection=model_selection,
        )


def bgr_to_rgb(image_bgr: np.ndarray) -> np.ndarray:
    """Convert BGR numpy array to RGB for Streamlit / Pillow display."""
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def bytes_to_bgr(image_bytes: bytes) -> Optional[np.ndarray]:
    """
    Decode raw upload bytes into a BGR numpy array.
    Returns None if the data is not a valid image.
    """
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)
