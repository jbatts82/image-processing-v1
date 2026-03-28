"""YOLOv8 object/person detector using the ultralytics library."""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional

import numpy as np
from PIL import Image

from config.settings import YOLO_CONF_DEFAULT, YOLO_MODEL_DEFAULT
from detectors.base_detector import BaseDetector, Detection


class YOLODetector(BaseDetector):
    """Runs YOLOv8 inference and optionally saves annotated images."""

    def __init__(
        self,
        model_name: str = YOLO_MODEL_DEFAULT,
        conf: float = YOLO_CONF_DEFAULT,
        annotated_dir: Optional[Path] = None,
        person_only: bool = True,
    ) -> None:
        self._model_name = model_name
        self._conf = conf
        self._annotated_dir = annotated_dir
        self._person_only = person_only
        self._model = None

    # ------------------------------------------------------------------
    # BaseDetector interface
    # ------------------------------------------------------------------

    def name(self) -> str:
        return "yolo"

    def load(self) -> None:
        from ultralytics import YOLO  # lazy import so startup is fast if YOLO unused

        self._model = YOLO(self._model_name)

    def detect(self, image: Image.Image, path: Path) -> List[Detection]:
        if self._model is None:
            raise RuntimeError("YOLODetector.load() must be called before detect().")

        results = self._model(image, conf=self._conf, verbose=False)
        detections: List[Detection] = []

        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                cls_id = int(box.cls[0])
                label = result.names[cls_id]
                if self._person_only and label != "person":
                    continue
                conf = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                detections.append(
                    Detection(
                        label=label,
                        confidence=conf,
                        bbox=(x1, y1, x2, y2),
                        source=self.name(),
                    )
                )

            # Save annotated image if requested
            if self._annotated_dir is not None:
                self._save_annotated(result, path)

        return detections

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _save_annotated(self, result, original_path: Path) -> Optional[Path]:
        """Save the YOLO-annotated image to disk and return its path."""
        self._annotated_dir.mkdir(parents=True, exist_ok=True)
        out_path = self._annotated_dir / original_path.name
        # result.plot() returns an RGB numpy array
        annotated_array = result.plot()
        annotated_img = Image.fromarray(annotated_array[..., ::-1])  # BGR→RGB
        annotated_img.save(out_path)
        return out_path
