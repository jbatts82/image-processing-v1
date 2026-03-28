"""CLI entry point for image_processing_v1."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rich.console import Console

from config.settings import (
    OUTPUT_DIR_DEFAULT,
    ANNOTATED_SUBDIR,
    YOLO_CONF_DEFAULT,
    YOLO_MODEL_DEFAULT,
)

console = Console()


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="image_processor",
        description="Detect people and faces in a folder of images.",
    )
    parser.add_argument(
        "--input", "-i", required=True, metavar="DIR",
        help="Path to folder containing images (searched recursively).",
    )
    parser.add_argument(
        "--output", "-o", default=OUTPUT_DIR_DEFAULT, metavar="DIR",
        help=f"Output directory for the HTML report and annotated images. Default: {OUTPUT_DIR_DEFAULT}",
    )
    parser.add_argument(
        "--yolo-model", default=YOLO_MODEL_DEFAULT, metavar="MODEL",
        help=f"YOLOv8 model variant (yolov8n/s/m/l/x). Default: {YOLO_MODEL_DEFAULT}",
    )
    parser.add_argument(
        "--conf", type=float, default=YOLO_CONF_DEFAULT, metavar="FLOAT",
        help=f"Confidence threshold for YOLO person detection (0-1). Default: {YOLO_CONF_DEFAULT}",
    )
    parser.add_argument(
        "--no-html", action="store_true",
        help="Skip HTML report generation.",
    )
    parser.add_argument(
        "--scene", action="store_true",
        help="Also run scene classification and BLIP captioning (slower).",
    )
    parser.add_argument(
        "--no-cluster", action="store_true",
        help="Skip face embedding + clustering (faster; unique person count will be 0).",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    input_folder = Path(args.input).expanduser().resolve()
    output_dir = Path(args.output).expanduser().resolve()
    annotated_dir = output_dir / ANNOTATED_SUBDIR

    if not input_folder.is_dir():
        console.print(f"[red]Error:[/red] --input path does not exist or is not a directory: {input_folder}")
        return 1

    # ── Build detector list ──────────────────────────────────────────
    from detectors.yolo_detector import YOLODetector
    from detectors.face_detector import FaceDetector

    detectors = [
        YOLODetector(
            model_name=args.yolo_model,
            conf=args.conf,
            annotated_dir=annotated_dir,
            person_only=True,
        ),
        FaceDetector(),
    ]

    if args.scene:
        from detectors.scene_detector import SceneDetector
        detectors.append(SceneDetector(run_caption=True))

    # ── Run pipeline ─────────────────────────────────────────────────
    from pipeline.runner import DetectionRunner

    runner = DetectionRunner(detectors)
    results = runner.run(input_folder, annotated_dir=annotated_dir)

    # ── Face embedding + clustering ──────────────────────────────────
    if not args.no_cluster:
        from detectors.embedding_detector import EmbeddingDetector
        from pipeline.person_clusterer import cluster_persons

        embedder = EmbeddingDetector()
        embedder.load()
        embedder.embed_image_results(results)
        cluster_persons(results)
        console.print(f"[bold cyan]Unique individuals:[/bold cyan] {results.unique_person_count}")

    results.sort_by_date()

    # ── Terminal report ──────────────────────────────────────────────
    from reporting import terminal_reporter
    terminal_reporter.report(results)

    # ── HTML report ──────────────────────────────────────────────────
    if not args.no_html:
        from reporting import html_reporter
        report_path = html_reporter.render(results, output_dir)
        console.print(f"\n[bold green]HTML report:[/bold green] {report_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
