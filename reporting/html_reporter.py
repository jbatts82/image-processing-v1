"""Generate a self-contained HTML report focused on people and faces."""

from __future__ import annotations

import base64
import io
import json
from datetime import datetime
from pathlib import Path
from typing import Optional

from jinja2 import Environment, FileSystemLoader
from PIL import Image, ImageDraw

from config.settings import HTML_REPORT_NAME
from pipeline.aggregator import AggregatedResults, ImageResult


def _tojson(value) -> str:
    return json.dumps(value)


def _thumbnail_b64(img_result: ImageResult, max_size: tuple = (400, 300)) -> Optional[str]:
    """Return a base64 JPEG thumbnail with face bounding boxes and cluster labels."""
    src = img_result.annotated_image_path or img_result.path
    try:
        with Image.open(src) as img:
            img = img.convert("RGB")
            if img_result.face_detections:
                orig_w, orig_h = img.size
                img.thumbnail(max_size, Image.LANCZOS)
                thumb_w, thumb_h = img.size
                scale_x = thumb_w / orig_w
                scale_y = thumb_h / orig_h
                draw = ImageDraw.Draw(img)
                for det in img_result.face_detections:
                    if det.bbox:
                        x1, y1, x2, y2 = det.bbox
                        sx1 = x1 * scale_x
                        sy1 = y1 * scale_y
                        sx2 = x2 * scale_x
                        sy2 = y2 * scale_y
                        draw.rectangle([sx1, sy1, sx2, sy2], outline="#a855f7", width=3)
                        cluster_id = det.meta.get("cluster_id")
                        if cluster_id is not None:
                            label = f"P{cluster_id + 1}"
                            text_y = max(0, sy1 - 14)
                            draw.text((sx1, text_y), label, fill="#a855f7")
            else:
                img.thumbnail(max_size, Image.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=75)
            return base64.b64encode(buf.getvalue()).decode()
    except Exception:
        return None


def render(results: AggregatedResults, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)

    templates_dir = Path(__file__).parent.parent / "templates"
    env = Environment(loader=FileSystemLoader(str(templates_dir)), autoescape=False)
    env.filters["tojson"] = _tojson
    template = env.get_template("report.html.j2")

    # ── Per-image context ────────────────────────────────────────────
    images_ctx = []
    image_names = []
    person_counts = []
    face_counts = []

    for img_result in results.image_results:
        thumbnail = _thumbnail_b64(img_result)
        image_names.append(img_result.path.name)
        person_counts.append(img_result.person_count)
        face_counts.append(img_result.face_count)
        images_ctx.append({
            "filename": img_result.path.name,
            "thumbnail": thumbnail,
            "person_count": img_result.person_count,
            "face_count": img_result.face_count,
            "face_cluster_ids": img_result.face_cluster_ids,
            "caption": img_result.caption,
            "date": img_result.date.strftime("%Y-%m-%d %H:%M") if img_result.date else None,
        })

    html = template.render(
        generated_at=datetime.now().strftime("%Y-%m-%d %H:%M"),
        total_images=results.total_images,
        total_person_count=results.total_person_count,
        total_face_count=results.total_face_count,
        images_with_people=len(results.images_with_people),
        images_with_faces=len(results.images_with_faces),
        unique_person_count=results.unique_person_count,
        image_names=image_names,
        person_counts=person_counts,
        face_counts=face_counts,
        images=images_ctx,
    )

    out_path = output_dir / HTML_REPORT_NAME
    out_path.write_text(html, encoding="utf-8")
    return out_path
