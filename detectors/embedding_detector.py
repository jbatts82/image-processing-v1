"""Compute 512-d face embeddings using FaceNet (InceptionResnetV1)."""

from __future__ import annotations

import numpy as np
from PIL import Image

from config.settings import (
    EMBEDDING_IMG_SIZE,
    EMBEDDING_MIN_FACE_PX,
    EMBEDDING_MODEL,
)
from pipeline.aggregator import AggregatedResults


class EmbeddingDetector:
    """Not a BaseDetector — operates on AggregatedResults after the runner."""

    def load(self) -> None:
        import torch
        from facenet_pytorch import InceptionResnetV1

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._device = device
        self._model = (
            InceptionResnetV1(pretrained=EMBEDDING_MODEL)
            .eval()
            .to(device)
        )

    def embed_image_results(self, results: AggregatedResults) -> None:
        """Fill det.meta['embedding'] for every qualifying face detection."""
        import torch

        for img_result in results.image_results:
            if not img_result.face_detections:
                continue
            try:
                img = Image.open(img_result.path).convert("RGB")
            except Exception:
                continue

            orig_w, orig_h = img.size

            for det in img_result.face_detections:
                if not det.bbox:
                    continue
                x1, y1, x2, y2 = det.bbox
                w = x2 - x1
                h = y2 - y1
                if min(w, h) < EMBEDDING_MIN_FACE_PX:
                    continue
                try:
                    crop = img.crop((
                        max(0, int(x1)), max(0, int(y1)),
                        min(orig_w, int(x2)), min(orig_h, int(y2)),
                    ))
                    crop = crop.resize(
                        (EMBEDDING_IMG_SIZE, EMBEDDING_IMG_SIZE), Image.BILINEAR
                    )
                    # Normalize to [-1, 1]
                    arr = np.array(crop, dtype=np.float32) / 127.5 - 1.0
                    tensor = (
                        torch.from_numpy(arr)
                        .permute(2, 0, 1)
                        .unsqueeze(0)
                        .to(self._device)
                    )
                    with torch.no_grad():
                        emb = self._model(tensor).squeeze(0).cpu().numpy()
                    # L2-normalise
                    norm = np.linalg.norm(emb)
                    if norm > 0:
                        emb = emb / norm
                    det.meta["embedding"] = emb
                except Exception:
                    pass
