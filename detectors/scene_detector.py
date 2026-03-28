"""Hugging Face scene classifier (ViT) and BLIP image captioner."""

from __future__ import annotations

from pathlib import Path
from typing import List

from PIL import Image

from config.settings import (
    CAPTION_MODEL,
    SCENE_CLASSIFIER_MODEL,
    SCENE_CLASSIFIER_TOP_N,
)
from detectors.base_detector import BaseDetector, Detection


class SceneDetector(BaseDetector):
    """Runs scene classification and/or BLIP captioning on each image."""

    def __init__(self, run_caption: bool = True) -> None:
        self._run_caption = run_caption
        self._classifier = None
        self._blip_processor = None
        self._blip_model = None

    # ------------------------------------------------------------------
    # BaseDetector interface
    # ------------------------------------------------------------------

    def name(self) -> str:
        return "scene"

    def load(self) -> None:
        from transformers import pipeline  # lazy import

        self._classifier = pipeline(
            "image-classification",
            model=SCENE_CLASSIFIER_MODEL,
            top_k=SCENE_CLASSIFIER_TOP_N,
        )

        if self._run_caption:
            # Use BLIP directly — transformers v5 dropped image-to-text pipeline
            from transformers import BlipProcessor, BlipForConditionalGeneration

            self._blip_processor = BlipProcessor.from_pretrained(CAPTION_MODEL)
            self._blip_model = BlipForConditionalGeneration.from_pretrained(CAPTION_MODEL)
            self._blip_model.eval()

    def detect(self, image: Image.Image, path: Path) -> List[Detection]:
        if self._classifier is None:
            raise RuntimeError("SceneDetector.load() must be called before detect().")

        detections: List[Detection] = []

        # --- Classification ---
        try:
            classifications = self._classifier(image)
            for item in classifications:
                detections.append(
                    Detection(
                        label=item["label"],
                        confidence=float(item["score"]),
                        source="scene_classify",
                    )
                )
        except Exception as exc:
            raise RuntimeError(f"Scene classification failed: {exc}") from exc

        # --- Caption (non-fatal: append nothing if it fails) ---
        if self._run_caption and self._blip_processor is not None:
            try:
                import torch

                inputs = self._blip_processor(image, return_tensors="pt")
                with torch.no_grad():
                    out = self._blip_model.generate(**inputs, max_new_tokens=50)
                caption = self._blip_processor.decode(out[0], skip_special_tokens=True)
                detections.append(
                    Detection(
                        label=caption,
                        confidence=1.0,
                        source="scene_caption",
                        meta={"caption": caption},
                    )
                )
            except Exception as exc:
                # Caption failure is non-fatal; classifications already appended
                import warnings
                warnings.warn(f"BLIP captioning failed for {path.name}: {exc}")

        return detections
