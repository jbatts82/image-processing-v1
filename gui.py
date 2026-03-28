"""Tkinter GUI for image_processing_v1 — no extra dependencies required."""

from __future__ import annotations

import os
import queue
import re
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

_DESKTOP = Path.home() / "Desktop"
_DEFAULT_INPUT = str(_DESKTOP / "test_photos") if (_DESKTOP / "test_photos").is_dir() else ""
_DEFAULT_OUTPUT = (
    str(_DESKTOP / "output") if (_DESKTOP / "output").is_dir()
    else str(Path(__file__).parent / "output")
)
YOLO_MODELS = ["yolov8n", "yolov8s", "yolov8m", "yolov8l", "yolov8x"]


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("People & Face Analyzer")
        self.resizable(True, True)
        self.minsize(620, 520)
        self._last_report: Path | None = None
        self._proc: subprocess.Popen | None = None
        self._log_queue: queue.Queue = queue.Queue()
        self._progress_var = tk.IntVar(value=0)
        self._build_ui()
        self._poll_log()

    # ──────────────────────────────────────────────────────────────────
    # UI construction
    # ──────────────────────────────────────────────────────────────────

    def _build_ui(self):
        pad = {"padx": 10, "pady": 4}

        # ── Input folder ─────────────────────────────────────────────
        frm_input = ttk.LabelFrame(self, text="Input folder")
        frm_input.pack(fill="x", **pad)

        self._input_var = tk.StringVar(value=_DEFAULT_INPUT)
        ttk.Entry(frm_input, textvariable=self._input_var, width=50).pack(
            side="left", padx=6, pady=6, fill="x", expand=True
        )
        ttk.Button(frm_input, text="Browse…", command=self._browse_input).pack(
            side="left", padx=(0, 6), pady=6
        )
        self._img_count_lbl = ttk.Label(frm_input, text="", foreground="gray")
        self._img_count_lbl.pack(side="left", padx=(0, 6))
        self._input_var.trace_add("write", lambda *_: self._update_image_count())
        self._update_image_count()

        # ── Output folder ─────────────────────────────────────────────
        frm_output = ttk.LabelFrame(self, text="Output folder")
        frm_output.pack(fill="x", **pad)

        self._output_var = tk.StringVar(value=_DEFAULT_OUTPUT)
        ttk.Entry(frm_output, textvariable=self._output_var, width=55).pack(
            side="left", padx=6, pady=6, fill="x", expand=True
        )
        ttk.Button(frm_output, text="Browse…", command=self._browse_output).pack(
            side="left", padx=(0, 6), pady=6
        )

        # ── Options ───────────────────────────────────────────────────
        frm_opts = ttk.LabelFrame(self, text="Options")
        frm_opts.pack(fill="x", **pad)

        # Row 1: YOLO model + confidence
        row1 = ttk.Frame(frm_opts)
        row1.pack(fill="x", padx=6, pady=4)

        ttk.Label(row1, text="YOLO model:").pack(side="left")
        self._model_var = tk.StringVar(value="yolov8n")
        ttk.Combobox(
            row1, textvariable=self._model_var, values=YOLO_MODELS,
            state="readonly", width=10
        ).pack(side="left", padx=(4, 20))

        ttk.Label(row1, text="Confidence:").pack(side="left")
        self._conf_var = tk.DoubleVar(value=0.25)
        ttk.Scale(
            row1, from_=0.05, to=0.95, variable=self._conf_var,
            orient="horizontal", length=140,
            command=lambda _: self._conf_label.config(
                text=f"{self._conf_var.get():.2f}"
            )
        ).pack(side="left", padx=(4, 4))
        self._conf_label = ttk.Label(row1, text="0.25", width=4)
        self._conf_label.pack(side="left")

        # Row 2: checkboxes
        row2 = ttk.Frame(frm_opts)
        row2.pack(fill="x", padx=6, pady=(0, 6))

        self._scene_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            row2, text="Include scene analysis (slower)",
            variable=self._scene_var
        ).pack(side="left", padx=(0, 20))

        self._no_html_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            row2, text="Skip HTML report",
            variable=self._no_html_var
        ).pack(side="left", padx=(0, 20))

        self._no_cluster_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            row2, text="Skip face clustering",
            variable=self._no_cluster_var
        ).pack(side="left")

        # ── Buttons ───────────────────────────────────────────────────
        frm_btns = ttk.Frame(self)
        frm_btns.pack(fill="x", padx=10, pady=6)

        self._run_btn = ttk.Button(
            frm_btns, text="Run", command=self._run, style="Accent.TButton"
        )
        self._run_btn.pack(side="left", padx=(0, 8))

        self._stop_btn = ttk.Button(
            frm_btns, text="Stop", command=self._stop, state="disabled"
        )
        self._stop_btn.pack(side="left", padx=(0, 8))

        self._open_btn = ttk.Button(
            frm_btns, text="Open Report", command=self._open_report, state="disabled"
        )
        self._open_btn.pack(side="left")

        self._status_var = tk.StringVar(value="Ready")
        ttk.Label(frm_btns, textvariable=self._status_var, foreground="gray").pack(
            side="right"
        )

        # ── Progress bar ──────────────────────────────────────────────
        frm_prog = ttk.Frame(self)
        frm_prog.pack(fill="x", padx=10, pady=(0, 2))

        self._progressbar = ttk.Progressbar(
            frm_prog, orient="horizontal", mode="determinate",
            variable=self._progress_var,
        )
        self._progressbar.pack(side="left", fill="x", expand=True, padx=(0, 8))

        self._prog_label_var = tk.StringVar(value="")
        ttk.Label(frm_prog, textvariable=self._prog_label_var, width=10).pack(side="left")

        # ── Log ───────────────────────────────────────────────────────
        frm_log = ttk.LabelFrame(self, text="Output")
        frm_log.pack(fill="both", expand=True, **pad)

        self._log = tk.Text(
            frm_log, wrap="word", state="disabled",
            bg="#1e1e1e", fg="#d4d4d4", font=("Consolas", 9),
            relief="flat", borderwidth=0,
        )
        self._log.pack(side="left", fill="both", expand=True, padx=4, pady=4)

        sb = ttk.Scrollbar(frm_log, command=self._log.yview)
        sb.pack(side="right", fill="y")
        self._log.config(yscrollcommand=sb.set)

        # colour tags
        self._log.tag_config("warn", foreground="#e5c07b")
        self._log.tag_config("err",  foreground="#e06c75")
        self._log.tag_config("ok",   foreground="#98c379")

    # ──────────────────────────────────────────────────────────────────
    # Actions
    # ──────────────────────────────────────────────────────────────────

    def _update_image_count(self):
        from config.settings import SUPPORTED_EXTENSIONS
        path = Path(self._input_var.get().strip())
        if path.is_dir():
            count = sum(
                1 for f in path.rglob("*")
                if f.suffix.lower() in SUPPORTED_EXTENSIONS
            )
            self._img_count_lbl.config(text=f"{count} image{'s' if count != 1 else ''} found")
        else:
            self._img_count_lbl.config(text="")

    def _browse_input(self):
        d = filedialog.askdirectory(title="Select image folder")
        if d:
            self._input_var.set(d)

    def _browse_output(self):
        d = filedialog.askdirectory(title="Select output folder")
        if d:
            self._output_var.set(d)

    def _run(self):
        input_path = self._input_var.get().strip()
        if not input_path:
            messagebox.showerror("Missing input", "Please select an input folder.")
            return
        if not Path(input_path).is_dir():
            messagebox.showerror("Invalid input", f"Folder not found:\n{input_path}")
            return

        output_path = self._output_var.get().strip() or OUTPUT_DEFAULT

        cmd = [
            sys.executable, "main.py",
            "--input", input_path,
            "--output", output_path,
            "--yolo-model", self._model_var.get(),
            "--conf", f"{self._conf_var.get():.2f}",
        ]
        if self._scene_var.get():
            cmd.append("--scene")
        if self._no_html_var.get():
            cmd.append("--no-html")
        if self._no_cluster_var.get():
            cmd.append("--no-cluster")

        self._last_report = Path(output_path) / "report.html"
        self._open_btn.config(state="disabled")
        self._run_btn.config(state="disabled")
        self._stop_btn.config(state="normal")
        self._status_var.set("Running…")
        self._progress_var.set(0)
        self._progressbar.config(maximum=100)
        self._prog_label_var.set("")
        self._log_clear()

        threading.Thread(target=self._worker, args=(cmd,), daemon=True).start()

    def _stop(self):
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
            self._log_append("[ stopped by user ]\n", "warn")
        self._finish()

    def _open_report(self):
        if self._last_report and self._last_report.exists():
            webbrowser.open(self._last_report.as_uri())
        else:
            messagebox.showinfo("No report", "HTML report not found.")

    # ──────────────────────────────────────────────────────────────────
    # Background worker
    # ──────────────────────────────────────────────────────────────────

    def _worker(self, cmd: list):
        script_dir = Path(__file__).parent
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                encoding="utf-8",
                errors="replace",
                cwd=str(script_dir),
                env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"},
            )
            for line in self._proc.stdout:
                self._log_queue.put(("line", line))
            self._proc.wait()
            rc = self._proc.returncode
            if rc == 0:
                self._log_queue.put(("done_ok", None))
            else:
                self._log_queue.put(("done_err", rc))
        except Exception as exc:
            self._log_queue.put(("exception", str(exc)))

    # ──────────────────────────────────────────────────────────────────
    # Log helpers (thread-safe via queue)
    # ──────────────────────────────────────────────────────────────────

    def _poll_log(self):
        try:
            while True:
                msg_type, payload = self._log_queue.get_nowait()
                if msg_type == "line":
                    # Simple colour heuristics
                    tag = ""
                    low = payload.lower()
                    if any(w in low for w in ("error", "traceback", "failed")):
                        tag = "err"
                    elif any(w in low for w in ("warning", "skipping")):
                        tag = "warn"
                    self._log_append(payload, tag)
                    # Progress: parse first "N/M" pattern in the line
                    m = re.search(r"\b(\d+)/(\d+)\b", payload)
                    if m:
                        done, total = int(m.group(1)), int(m.group(2))
                        if total > 0:
                            self._progressbar.config(maximum=total)
                            self._progress_var.set(done)
                            self._prog_label_var.set(f"{done}/{total}")
                elif msg_type == "done_ok":
                    self._log_append("\n[DONE] Finished successfully.\n", "ok")
                    self._status_var.set("Done")
                    if not self._no_html_var.get():
                        self._open_btn.config(state="normal")
                        if self._last_report and self._last_report.exists():
                            webbrowser.open(self._last_report.as_uri())
                    self._finish()
                elif msg_type == "done_err":
                    self._log_append(f"\n[FAILED] Exited with code {payload}.\n", "err")
                    self._status_var.set(f"Failed (exit {payload})")
                    self._finish()
                elif msg_type == "exception":
                    self._log_append(f"\n[ERROR] {payload}\n", "err")
                    self._status_var.set("Error")
                    self._finish()
        except queue.Empty:
            pass
        self.after(100, self._poll_log)

    def _log_append(self, text: str, tag: str = ""):
        self._log.config(state="normal")
        self._log.insert("end", text, tag or ())
        self._log.see("end")
        self._log.config(state="disabled")

    def _log_clear(self):
        self._log.config(state="normal")
        self._log.delete("1.0", "end")
        self._log.config(state="disabled")

    def _finish(self):
        self._run_btn.config(state="normal")
        self._stop_btn.config(state="disabled")


def main():
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()
