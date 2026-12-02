"""
video_processor.py  (Stage 2 — Video Face Detection)
----------------------------------------------------
Reads an uploaded video frame-by-frame with OpenCV, runs MediaPipe face
detection (reusing face_detector.py), writes annotated frames directly to an
output MP4 file, and returns the output bytes alongside video statistics.

Memory & resource safety:
- Frames are streamed one at a time (never buffered in a Python list).
- A single MediaPipe FaceDetector instance is reused across all frames.
- Temporary input/output files are always removed in a `finally` block.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Callable, NamedTuple, Optional, Tuple

import cv2

from face_detector import (
    DEFAULT_MIN_CONFIDENCE,
    DEFAULT_MODEL_SELECTION,
    create_detector,
    detect_faces_with_detector,
)


SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi"}
DEFAULT_FALLBACK_FPS: float = 24.0
# Preferred codecs for browser-playable MP4 output (H.264 first, MPEG-4 fallback)
OUTPUT_CODECS: Tuple[str, ...] = ("avc1", "mp4v")


class VideoStats(NamedTuple):
    """Summary metrics for a processed video."""
    duration_seconds: float
    fps: float
    width: int
    height: int
    frames_processed: int
    max_faces_in_frame: int
    total_face_detections: int   # sum of per-frame detections, NOT unique people


def _open_video_writer(
    out_path: str,
    fps: float,
    width: int,
    height: int,
) -> cv2.VideoWriter:
    """Open an MP4 VideoWriter, trying H.264 ('avc1') first then 'mp4v'."""
    for codec in OUTPUT_CODECS:
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))
        if writer.isOpened():
            return writer
        writer.release()

    raise RuntimeError(
        "Could not initialize an OpenCV VideoWriter for MP4 output. "
        "Ensure OpenCV FFmpeg/VideoToolbox support is available."
    )


def _safe_unlink(path: Optional[str]) -> None:
    """Remove a temporary file if it exists, ignoring OS cleanup errors."""
    if path and os.path.exists(path):
        try:
            os.unlink(path)
        except OSError:
            pass


def process_video_bytes(
    video_bytes: bytes,
    filename: str = "upload.mp4",
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    model_selection: int = DEFAULT_MODEL_SELECTION,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> Tuple[bytes, VideoStats]:
    """
    Detect faces in an uploaded video and return (output_mp4_bytes, VideoStats).

    Parameters
    ----------
    video_bytes       : Raw bytes of the uploaded MP4, MOV, or AVI file.
    filename          : Original filename (used to preserve extension for OpenCV).
    min_confidence    : MediaPipe detection confidence threshold in [0.0, 1.0].
    model_selection   : 0 = Standard single-pass, 1 = Group-photo multi-tile pass.
    progress_callback : Optional callback(frames_done, estimated_total_frames).

    Raises
    ------
    ValueError   : If the file is empty, unsupported, or cannot be decoded as video.
    RuntimeError : If video writing or MediaPipe initialization fails.
    """
    if not video_bytes:
        raise ValueError("The uploaded video file is empty.")

    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_VIDEO_EXTENSIONS:
        raise ValueError(
            f"Unsupported video format '{suffix or 'unknown'}'. "
            "Please upload an MP4, MOV, or AVI file."
        )

    in_path: Optional[str] = None
    out_path: Optional[str] = None
    cap: Optional[cv2.VideoCapture] = None
    writer: Optional[cv2.VideoWriter] = None

    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as in_tmp:
            in_tmp.write(video_bytes)
            in_path = in_tmp.name

        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as out_tmp:
            out_path = out_tmp.name

        cap = cv2.VideoCapture(in_path)
        if not cap.isOpened():
            raise ValueError(
                "Could not open the uploaded video. "
                "The file may be corrupted or use an unsupported codec."
            )

        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        fps = raw_fps if 1.0 <= raw_fps <= 120.0 else DEFAULT_FALLBACK_FPS
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        estimated_total = max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0), 0)

        # Read first frame to verify stream integrity and dimensions if metadata was 0
        ok, first_frame = cap.read()
        if not ok or first_frame is None:
            raise ValueError(
                "No readable video frames were found. "
                "Please upload a valid MP4, MOV, or AVI video."
            )

        if width <= 0 or height <= 0:
            height, width = first_frame.shape[:2]

        writer = _open_video_writer(out_path, fps, width, height)

        frames_processed = 0
        max_faces = 0
        total_detections = 0

        with create_detector(min_confidence) as detector:
            frame = first_frame
            while True:
                if frame.shape[1] != width or frame.shape[0] != height:
                    frame = cv2.resize(frame, (width, height))

                annotated_frame, faces = detect_faces_with_detector(
                    detector,
                    frame,
                    model_selection=model_selection,
                )
                writer.write(annotated_frame)

                face_count = len(faces)
                frames_processed += 1
                total_detections += face_count
                if face_count > max_faces:
                    max_faces = face_count

                if progress_callback is not None:
                    progress_callback(
                        frames_processed,
                        max(estimated_total, frames_processed),
                    )

                ok, frame = cap.read()
                if not ok or frame is None:
                    break

        cap.release()
        cap = None
        writer.release()
        writer = None

        output_bytes = Path(out_path).read_bytes()
        if not output_bytes:
            raise RuntimeError("Processed video output is empty.")

        duration_seconds = frames_processed / fps if fps > 0 else 0.0
        stats = VideoStats(
            duration_seconds=duration_seconds,
            fps=fps,
            width=width,
            height=height,
            frames_processed=frames_processed,
            max_faces_in_frame=max_faces,
            total_face_detections=total_detections,
        )
        return output_bytes, stats

    finally:
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()
        _safe_unlink(in_path)
        _safe_unlink(out_path)

