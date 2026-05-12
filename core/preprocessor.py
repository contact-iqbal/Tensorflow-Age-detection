"""
core/preprocessor.py
────────────────────
Responsible for:
  1. Detecting faces in an image with OpenCV Haar Cascades.
  2. Cropping, resizing, and normalising each face for the model.

The preprocessing pipeline mirrors what MobileNetV2 expects:
  • Resize to IMAGE_SIZE (224 × 224)
  • Scale pixel values from [0, 255] → [−1, 1]   (tf.keras.applications.mobilenet_v2.preprocess_input)
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import tensorflow as tf

from config import FACE_CASCADE_PATH, FACE_PADDING, IMAGE_SIZE, MIN_FACE_SIZE

logger = logging.getLogger(__name__)


# ── Data container ─────────────────────────────────────────────────────────

@dataclass
class DetectedFace:
    """Holds a detected face bounding box and its preprocessed tensor."""
    x: int
    y: int
    w: int
    h: int
    tensor: np.ndarray  # shape (1, 224, 224, 3), dtype float32, range [−1, 1]


# ── Helper: cascade loader ─────────────────────────────────────────────────

def _load_cascade() -> cv2.CascadeClassifier:
    """Load the Haar Cascade XML for frontal faces."""
    if FACE_CASCADE_PATH and Path(FACE_CASCADE_PATH).exists():
        path = FACE_CASCADE_PATH
    else:
        # cv2 ships cascade files alongside its package
        path = str(
            Path(cv2.__file__).parent / "data" / "haarcascade_frontalface_default.xml"
        )

    cascade = cv2.CascadeClassifier(path)
    if cascade.empty():
        raise FileNotFoundError(
            f"Could not load Haar cascade from '{path}'. "
            "Ensure opencv-python is installed correctly."
        )
    logger.debug("Haar cascade loaded from '%s'.", path)
    return cascade


# Singleton cascade (loaded once per process)
_CASCADE: Optional[cv2.CascadeClassifier] = None


def _get_cascade() -> cv2.CascadeClassifier:
    global _CASCADE
    if _CASCADE is None:
        _CASCADE = _load_cascade()
    return _CASCADE


# ── Core functions ─────────────────────────────────────────────────────────

def detect_faces(bgr_image: np.ndarray) -> List[Tuple[int, int, int, int]]:
    """
    Detect frontal faces in a BGR image using Haar Cascades.

    Args:
        bgr_image: OpenCV image in BGR format.

    Returns:
        List of (x, y, w, h) bounding boxes for each detected face.
    """
    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)  # improve contrast for better detection

    cascade = _get_cascade()
    rects = cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=MIN_FACE_SIZE,
    )

    if len(rects) == 0:
        return []

    return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in rects]


def preprocess_face(bgr_image: np.ndarray, rect: Tuple[int, int, int, int]) -> np.ndarray:
    """
    Crop, pad, resize, and normalise a face region for MobileNetV2.

    Args:
        bgr_image: Full BGR image.
        rect:      (x, y, w, h) face bounding box.

    Returns:
        numpy array of shape (1, 224, 224, 3) with values in [−1, 1].
    """
    x, y, w, h = rect
    ih, iw = bgr_image.shape[:2]

    # Add padding around the detected face
    pad_x = int(w * FACE_PADDING)
    pad_y = int(h * FACE_PADDING)

    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(iw, x + w + pad_x)
    y2 = min(ih, y + h + pad_y)

    face_bgr = bgr_image[y1:y2, x1:x2]
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)

    # Resize to model input size
    face_resized = cv2.resize(face_rgb, IMAGE_SIZE, interpolation=cv2.INTER_AREA)

    # Apply MobileNetV2 preprocessing: uint8 [0,255] → float32 [−1,1]
    face_array = np.expand_dims(face_resized, axis=0).astype(np.float32)
    face_array = tf.keras.applications.mobilenet_v2.preprocess_input(face_array)

    return face_array


def extract_faces(bgr_image: np.ndarray) -> List[DetectedFace]:
    """
    High-level helper: detect all faces and return preprocessed tensors.

    Args:
        bgr_image: OpenCV BGR image.

    Returns:
        List of DetectedFace objects (bounding box + tensor).
    """
    rects = detect_faces(bgr_image)
    results: List[DetectedFace] = []

    for (x, y, w, h) in rects:
        tensor = preprocess_face(bgr_image, (x, y, w, h))
        results.append(DetectedFace(x=x, y=y, w=w, h=h, tensor=tensor))

    logger.debug("Detected %d face(s).", len(results))
    return results
