"""
core/predictor.py
─────────────────
Responsible for:
  1. Running the Keras model on a preprocessed face tensor.
  2. Wrapping raw output into a clean, typed result object.
  3. Providing batch inference for images with multiple faces.
"""

import logging
from dataclasses import dataclass
from typing import List

import numpy as np
import tensorflow as tf

from core.preprocessor import DetectedFace, extract_faces

logger = logging.getLogger(__name__)


# ── Data container ─────────────────────────────────────────────────────────

@dataclass
class AgeResult:
    """Result for a single detected face."""
    face_index: int          # 0-based index in the image
    predicted_age: float     # raw regression output (years)
    age_rounded: int         # rounded to nearest integer
    x: int                   # bounding-box coordinates (pixels)
    y: int
    w: int
    h: int

    def __str__(self) -> str:
        return (
            f"Face #{self.face_index} → "
            f"Predicted age: {self.predicted_age:.1f} yrs "
            f"(≈ {self.age_rounded}) "
            f"at [{self.x}, {self.y}, {self.w}×{self.h}]"
        )


# ── Predictor class ────────────────────────────────────────────────────────

class AgePredictor:
    """
    Thin wrapper around a loaded Keras model.

    Usage:
        predictor = AgePredictor(model)
        results   = predictor.predict_image(bgr_image)
        for r in results:
            print(r)
    """

    def __init__(self, model: tf.keras.Model) -> None:
        self._model = model
        logger.info("AgePredictor initialised.")

    # ── Single face ────────────────────────────────────────────────────────

    def predict_face(self, face: DetectedFace, index: int = 0) -> AgeResult:
        """
        Run inference on one preprocessed DetectedFace.

        Args:
            face:  DetectedFace with a ready tensor.
            index: Position index for labelling.

        Returns:
            AgeResult with predicted age.
        """
        raw_output = self._model.predict(face.tensor, verbose=0)

        # Model output may be [[age]] or [age]; handle both
        predicted_age = float(np.squeeze(raw_output))
        predicted_age = max(0.0, predicted_age)   # clamp negatives

        return AgeResult(
            face_index=index,
            predicted_age=predicted_age,
            age_rounded=round(predicted_age),
            x=face.x,
            y=face.y,
            w=face.w,
            h=face.h,
        )

    # ── Full image ─────────────────────────────────────────────────────────

    def predict_image(self, bgr_image: np.ndarray) -> List[AgeResult]:
        """
        Detect all faces in *bgr_image* and predict an age for each.

        Args:
            bgr_image: OpenCV BGR image (numpy array).

        Returns:
            List of AgeResult objects (one per detected face).
            Empty list if no faces found.
        """
        faces = extract_faces(bgr_image)

        if not faces:
            logger.info("No faces detected in image.")
            return []

        results = [
            self.predict_face(face, index=i) for i, face in enumerate(faces)
        ]

        for r in results:
            logger.info(str(r))

        return results

    # ── Batch images ───────────────────────────────────────────────────────

    def predict_batch(
        self, bgr_images: List[np.ndarray]
    ) -> List[List[AgeResult]]:
        """
        Run predict_image over a list of images.

        Args:
            bgr_images: List of OpenCV BGR images.

        Returns:
            List of result lists (one list per input image).
        """
        return [self.predict_image(img) for img in bgr_images]
