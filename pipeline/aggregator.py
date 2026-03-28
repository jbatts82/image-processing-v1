"""Accumulate per-image results and compute aggregate statistics."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from detectors.base_detector import Detection


@dataclass
class ImageResult:
    """All detections for a single image."""

    path: Path
    detections: List[Detection] = field(default_factory=list)
    annotated_image_path: Optional[Path] = None
    date: Optional[datetime] = None

    @property
    def person_count(self) -> int:
        return sum(1 for d in self.detections if d.source == "yolo" and d.label == "person")

    @property
    def face_count(self) -> int:
        return sum(1 for d in self.detections if d.source == "face")

    @property
    def person_detections(self) -> List[Detection]:
        return [d for d in self.detections if d.source == "yolo" and d.label == "person"]

    @property
    def face_detections(self) -> List[Detection]:
        return [d for d in self.detections if d.source == "face"]

    @property
    def scene_labels(self) -> List[str]:
        return [d.label for d in self.detections if d.source == "scene_classify"]

    @property
    def face_cluster_ids(self) -> List[int]:
        """Deduplicated sorted list of cluster IDs from face detections."""
        ids = {
            d.meta["cluster_id"]
            for d in self.face_detections
            if "cluster_id" in d.meta
        }
        return sorted(ids)

    @property
    def caption(self) -> Optional[str]:
        for d in self.detections:
            if d.source == "scene_caption":
                return d.meta.get("caption", d.label)
        return None


@dataclass
class AggregatedResults:
    """Statistics accumulated across all processed images."""

    total_person_count: int = 0
    total_face_count: int = 0
    images_with_people: List[Path] = field(default_factory=list)
    images_with_faces: List[Path] = field(default_factory=list)
    # Per-image results list (in processing order)
    image_results: List[ImageResult] = field(default_factory=list)
    # Set by person_clusterer after embedding pass
    unique_person_count: int = 0
    person_clusters: Dict[int, List[Path]] = field(default_factory=dict)

    def add(self, result: ImageResult) -> None:
        self.image_results.append(result)
        self.total_person_count += result.person_count
        self.total_face_count += result.face_count
        if result.person_count > 0:
            self.images_with_people.append(result.path)
        if result.face_count > 0:
            self.images_with_faces.append(result.path)

    def sort_by_date(self) -> None:
        """Sort image_results chronologically. Images without a date go last."""
        self.image_results.sort(key=lambda r: (r.date is None, r.date or 0))

    @property
    def total_images(self) -> int:
        return len(self.image_results)
