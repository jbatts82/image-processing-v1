"""Orchestrate detectors across all images in a folder."""

from __future__ import annotations

from pathlib import Path
from typing import List

from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)

from detectors.base_detector import BaseDetector
from pipeline.aggregator import AggregatedResults, ImageResult
from pipeline.image_loader import iter_images

console = Console()


class DetectionRunner:
    """Load detectors once, then run them over every image in a folder."""

    def __init__(self, detectors: List[BaseDetector]) -> None:
        self._detectors = detectors

    def run(self, input_folder: Path, annotated_dir: Path | None = None) -> AggregatedResults:
        """Process all images and return aggregated results."""

        # Load all detectors once
        console.print("\n[bold cyan]Loading models…[/bold cyan]")
        for det in self._detectors:
            console.print(f"  • {det.name()}")
            det.load()
        console.print("[green]All models loaded.[/green]\n")

        results = AggregatedResults()

        image_paths = list(
            p for p in Path(input_folder).rglob("*")
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif"}
        )

        if not image_paths:
            console.print(f"[yellow]No images found in {input_folder}[/yellow]")
            return results

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            task = progress.add_task("Processing images", total=len(image_paths))

            for path, image, exif_date in iter_images(Path(input_folder)):
                progress.update(task, description=f"[cyan]{path.name}[/cyan]")

                img_result = ImageResult(path=path, date=exif_date)

                # Check if YOLO annotated image exists
                if annotated_dir is not None:
                    annotated_path = annotated_dir / path.name
                    if annotated_path.exists():
                        img_result.annotated_image_path = annotated_path

                for det in self._detectors:
                    try:
                        detections = det.detect(image, path)
                        img_result.detections.extend(detections)
                    except Exception as exc:
                        console.print(
                            f"[yellow]  {det.name()} failed on {path.name}:[/yellow] {exc}"
                        )

                # After all detectors, check for annotated path again (YOLO may have just saved it)
                if annotated_dir is not None:
                    annotated_path = annotated_dir / path.name
                    if annotated_path.exists():
                        img_result.annotated_image_path = annotated_path

                results.add(img_result)
                progress.advance(task)

        return results
