"""Face detector using OpenCV's built-in Haar cascade (no extra deps)."""

from __future__ import annotations

from pathlib import Path
from typing import List

import cv2
import numpy as np
from PIL import Image

from config.settings import FACE_MIN_NEIGHBORS, FACE_MIN_SIZE, FACE_SCALE_FACTOR
from detectors.base_detector import BaseDetector, Detection


class FaceDetector(BaseDetector):
    """Detects frontal faces using OpenCV haarcascade_frontalface_default.xml."""

    def __init__(
        self,
        scale_factor: float = FACE_SCALE_FACTOR,
        min_neighbors: int = FACE_MIN_NEIGHBORS,
        min_size: tuple = FACE_MIN_SIZE,
    ) -> None:
        self._scale_factor = scale_factor
        self._min_neighbors = min_neighbors
        self._min_size = min_size
        self._cascade = None

    def name(self) -> str:
        return "face"

    def load(self) -> None:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._cascade = cv2.CascadeClassifier(cascade_path)
        if self._cascade.empty():
            raise RuntimeError(f"Failed to load Haar cascade from {cascade_path}")

    def detect(self, image: Image.Image, path: Path) -> List[Detection]:
        if self._cascade is None:
            raise RuntimeError("FaceDetector.load() must be called before detect().")

        gray = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY)
        faces = self._cascade.detectMultiScale(
            gray,
            scaleFactor=self._scale_factor,
            minNeighbors=self._min_neighbors,
            minSize=self._min_size,
        )

        detections: List[Detection] = []
        if len(faces) == 0:
            return detections

        for x, y, w, h in faces:
            detections.append(
                Detection(
                    label="face",
                    confidence=1.0,  # Haar cascades don't return confidence scores
                    bbox=(float(x), float(y), float(x + w), float(y + h)),
                    source="face",
                )
            )
        return detections
