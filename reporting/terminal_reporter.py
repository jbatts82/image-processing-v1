"""Rich terminal output: summary panel, per-image people/face table."""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from pipeline.aggregator import AggregatedResults

console = Console()


def report(results: AggregatedResults) -> None:
    """Print a formatted summary of *results* to stdout."""

    # ── Summary panel ────────────────────────────────────────────────
    summary_lines = [
        f"[bold]Images processed:[/bold]   {results.total_images}",
        f"[bold]Images with people:[/bold] {len(results.images_with_people)}",
        f"[bold]Images with faces:[/bold]  {len(results.images_with_faces)}",
        f"[bold]Total people (YOLO):[/bold] {results.total_person_count}",
        f"[bold]Total faces detected:[/bold] {results.total_face_count}",
        f"[bold]Unique individuals:[/bold]   {results.unique_person_count}",
    ]
    console.print(
        Panel("\n".join(summary_lines), title="[bold green]Summary[/bold green]", expand=False)
    )

    # ── Per-image breakdown ──────────────────────────────────────────
    if results.image_results:
        table = Table(title="Per-Image Results", show_lines=True)
        table.add_column("Image", style="cyan", no_wrap=True)
        table.add_column("Date", style="green", no_wrap=True)
        table.add_column("People\n(YOLO)", justify="center", style="bold yellow")
        table.add_column("Faces\n(Haar)", justify="center", style="bold magenta")
        table.add_column("Caption", style="dim")

        for img in results.image_results:
            date_str = img.date.strftime("%Y-%m-%d %H:%M") if img.date else "[dim]no date[/dim]"
            people = str(img.person_count) if img.person_count else "[dim]0[/dim]"
            faces  = str(img.face_count)  if img.face_count  else "[dim]0[/dim]"
            caption = (img.caption or "")[:60]
            table.add_row(img.path.name, date_str, people, faces, caption)

        console.print(table)
