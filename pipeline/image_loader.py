"""Recursively discover and validate image files in a folder."""

from __future__ import annotations

import warnings
from datetime import datetime
from pathlib import Path
from typing import Generator, Optional, Tuple

from PIL import Image, UnidentifiedImageError
from rich.console import Console

from config.settings import SUPPORTED_EXTENSIONS

console = Console(stderr=True)

# EXIF tag IDs for date fields (preference order)
_EXIF_DATE_TAGS = [
    36867,  # DateTimeOriginal  (when the shutter fired)
    36868,  # DateTimeDigitized
    306,    # DateTime          (file modification time fallback)
]
_EXIF_DATE_FMT = "%Y:%m:%d %H:%M:%S"


def get_exif_date(img: Image.Image) -> Optional[datetime]:
    """Return the best available date from EXIF, or None."""
    try:
        exif = img.getexif()
        if not exif:
            return None
        for tag_id in _EXIF_DATE_TAGS:
            raw = exif.get(tag_id)
            if raw:
                try:
                    return datetime.strptime(raw.strip(), _EXIF_DATE_FMT)
                except (ValueError, AttributeError):
                    continue
    except Exception:
        pass
    return None


def iter_images(folder: Path) -> Generator[Tuple[Path, Image.Image, Optional[datetime]], None, None]:
    """Yield (path, PIL.Image, exif_date) for every valid image found recursively.

    exif_date is None when no EXIF date is available.
    Corrupt or unsupported files are skipped with a warning.
    """
    if not folder.is_dir():
        raise ValueError(f"Input path is not a directory: {folder}")

    paths = sorted(
        p for p in folder.rglob("*") if p.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not paths:
        console.print(f"[yellow]Warning:[/yellow] No supported images found in {folder}")
        return

    for path in paths:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                img = Image.open(path)
                date = get_exif_date(img)
                img = img.convert("RGB")
                img.load()
            yield path, img, date
        except (UnidentifiedImageError, OSError, Exception) as exc:
            console.print(f"[yellow]Skipping[/yellow] {path.name}: {exc}")
