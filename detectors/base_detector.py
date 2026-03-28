"""Abstract base classes and shared data types for all detectors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional, Tuple

from PIL import Image


@dataclass
class Detection:
    """A single detection result from any detector."""

    label: str
    confidence: float
    # (x1, y1, x2, y2) in pixel coords, or None for whole-image detections
    bbox: Optional[Tuple[float, float, float, float]] = None
    # Which detector produced this result
    source: str = ""
    # Arbitrary extra info (caption text, raw logits, etc.)
    meta: dict = field(default_factory=dict)


class BaseDetector(ABC):
    """All detectors must implement this interface."""

    @abstractmethod
    def load(self) -> None:
        """Load model weights into memory. Called once before the first detect()."""

    @abstractmethod
    def detect(self, image: Image.Image, path: Path) -> List[Detection]:
        """Run inference on a single PIL image and return detections."""

    @abstractmethod
    def name(self) -> str:
        """Human-readable detector name (used in Detection.source and logs)."""
