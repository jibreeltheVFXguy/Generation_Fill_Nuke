#!/usr/bin/env python3
"""Generation Fill — desktop UI.

Load a plate EXR + a matte EXR, describe the target scene, and inpaint it with the
local FLUX.2 [klein] 4B engine — the SAME pipelines as worker_genfill.py — with a
real per-step progress bar and a before/after preview.

  * Colour spaces: "aces" (ACES2065-1 plate, matte 0..10000) or "scene-linear".
  * Progress is REAL: every denoising step emits a ProgressEvent through the
    engine's own callback registry (mflux callbacks), nothing is simulated.
  * The model is loaded ONCE at launch and kept warm for repeated runs.

Run (from the repo root):
  .venv/bin/python engine/genfill_ui.py
"""
from __future__ import annotations

import os
import queue
import sys
import time
import random
import threading
import traceback
from pathlib import Path

import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk

ENGINE_DIR = Path(__file__).resolve().parent   # this file's folder (engine/)
sys.path.insert(0, str(ENGINE_DIR))
PROJECT_DIR = ENGINE_DIR.parent                # repo root

from worker import (  # noqa: E402
    read_exr_rgb, write_exr_rgb, prepare_job, composite_linear,
    load_model, inpaint, srgb_oetf,
)

PREVIEW_WIDTH = 620          # px per preview panel
# The model performs an ANCHORED edit: the masked region starts from the source
# pixels + conditioning, so the PROMPT decides how much to change it. A concrete
# target-scene caption gives it a target and repaints the subject away; a vague
# meta-instruction ("describe the scene as it should look...") gives it no target
# and the subject SURVIVES. Always describe WHAT should appear in the masked area.
DEFAULT_PROMPT = (
    "Empty temperate deciduous woodland in dormant season: tall slender smooth-barked "
    "tree trunks rising vertically with bare sparsely-leafed branches overhead, gentle "
    "grassy slope covered in short green grass littered with fallen brown leaves, "
    "scattered twigs and fallen branches, weathered tree stump in mid-ground, patches of "
    "broad-leaved understory plants on the forest floor, pale overcast blue-white sky "
    "glowing through the lattice of bare branches, cool diffuse hazy daylight, moody "
    "desaturated cinematic film still with muted blues slate grays and deep forest greens, "
    "photorealistic"
)


class GenerationFillUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("Generation Fill — FLUX.2 [klein] 4B inpainting")
        root.geometry("1320x880")

        # --- shared state (guarded by self.lock) ---
        self.lock = threading.Lock()
        self.model = None
        self.model_ready = False
        self.model_error = None
        self.running = False
        self.progress = {"pct": 0.0, "message": "Starting…"}
        self.preview_version = 0
        self._last_preview_version = 0
        self.preview_before = None      # PIL.Image
        self.preview_after = None       # PIL.Image
        self._photo_before = None       # keep Tk references (GC)
        self._photo_after = None
        self.last_output = None

        # --- tk variables ---
        self.image_var = tk.StringVar()
        self.alpha_var = tk.StringVar()
        self.outdir_var = tk.StringVar(value=str(PROJECT_DIR / "outputs"))
        self.colorspace_var = tk.StringVar(value="aces")
        self.steps_var = tk.StringVar(value="5")
        self.seed_var = tk.StringVar(value=str(random.randint(0, 2**31 - 1)))

        self._build_ui()
        self.root.after(100, self._poll)

        # MLX registers Metal/CPU streams per-OS-thread, so a model loaded on one
        # thread CANNOT be used on another ("There is no Stream (...) in current
        # thread"). ONE dedicated engine thread therefore owns the model and runs
        # BOTH the load and every generation for the lifetime of the process. The
        # Tk main thread stays responsive; work is handed over via a queue.
        self.job_queue: "queue.Queue" = queue.Queue()
        threading.Thread(target=self._engine_loop, daemon=True).start()
        self.job_queue.put(("load", None))

    # ------------------------------------------------------------------ UI ---
    def _build_ui(self):
        pad = {"padx": 8, "pady": 4}
        top = ttk.Frame(self.root)
        top.pack(fill="x", padx=12, pady=(12, 4))
        top.columnconfigure(1, weight=1)

        ttk.Label(top, text="Plate EXR:").grid(row=0, column=0, sticky="e", **pad)
        ttk.Entry(top, textvariable=self.image_var).grid(row=0, column=1, sticky="we", **pad)
        ttk.Button(top, text="Browse…", command=self._browse_image).grid(row=0, column=2, **pad)

        ttk.Label(top, text="Matte EXR:").grid(row=1, column=0, sticky="e", **pad)
        ttk.Entry(top, textvariable=self.alpha_var).grid(row=1, column=1, sticky="we", **pad)
        ttk.Button(top, text="Browse…", command=self._browse_alpha).grid(row=1, column=2, **pad)

        ttk.Label(top, text="Prompt:").grid(row=2, column=0, sticky="ne", **pad)
        self.prompt_text = tk.Text(top, width=60, height=3, wrap="word")
        self.prompt_text.grid(row=2, column=1, columnspan=2, sticky="we", **pad)
        self.prompt_text.insert("1.0", DEFAULT_PROMPT)
        ttk.Label(
            top,
            text="Describe the target scene — what should appear in the masked area "
                 "(lighting, textures, perspective), not an edit instruction.",
            foreground="#777",
        ).grid(row=3, column=1, columnspan=2, sticky="w", padx=8)

        opt = ttk.Frame(top)
        opt.grid(row=4, column=0, columnspan=3, sticky="we", **pad)
        ttk.Label(opt, text="Colour space:").pack(side="left")
        ttk.Combobox(opt, textvariable=self.colorspace_var,
                     values=["aces", "scene-linear"], state="readonly",
                     width=14).pack(side="left", padx=(4, 2))
        ttk.Label(opt, text="(match your input EXR)", foreground="#777").pack(side="left", padx=(0, 18))
        ttk.Label(opt, text="Steps:").pack(side="left")
        ttk.Spinbox(opt, from_=1, to=20, textvariable=self.steps_var,
                    width=4).pack(side="left", padx=(4, 18))
        ttk.Label(opt, text="Seed:").pack(side="left")
        ttk.Entry(opt, textvariable=self.seed_var, width=12).pack(side="left", padx=(4, 4))
        ttk.Button(opt, text="🎲", width=3, command=self._randomize_seed).pack(side="left", padx=(0, 18))

        ttk.Label(top, text="Output folder:").grid(row=5, column=0, sticky="e", **pad)
        ttk.Entry(top, textvariable=self.outdir_var).grid(row=5, column=1, sticky="we", **pad)
        ttk.Button(top, text="Browse…", command=self._browse_outdir).grid(row=5, column=2, **pad)

        btnrow = ttk.Frame(self.root)
        btnrow.pack(fill="x", padx=12, pady=6)
        self.gen_btn = ttk.Button(btnrow, text="Generate", command=self._on_generate,
                                  state="disabled")
        self.gen_btn.pack(side="left")
        ttk.Button(btnrow, text="Reveal output in Finder", command=self._open_output).pack(side="left", padx=8)
        self.status_label = ttk.Label(btnrow, text="Starting…", foreground="#333")
        self.status_label.pack(side="left", padx=12)

        progrow = ttk.Frame(self.root)
        progrow.pack(fill="x", padx=12, pady=(0, 6))
        self.pbar = ttk.Progressbar(progrow, mode="determinate", maximum=100)
        self.pbar.pack(side="left", fill="x", expand=True)
        self.pct_label = ttk.Label(progrow, text="0%", width=5)
        self.pct_label.pack(side="left", padx=(8, 0))

        prev = ttk.Frame(self.root)
        prev.pack(fill="both", expand=True, padx=12, pady=(6, 12))
        prev.columnconfigure(0, weight=1)
        prev.columnconfigure(1, weight=1)
        ttk.Label(prev, text="Input plate  (matte highlighted)").grid(row=0, column=0)
        ttk.Label(prev, text="Result").grid(row=0, column=1)
        self.before_label = ttk.Label(prev, text="(preview appears here)", anchor="center")
        self.before_label.grid(row=1, column=0, padx=4, pady=4)
        self.after_label = ttk.Label(prev, text="(preview appears here)", anchor="center")
        self.after_label.grid(row=1, column=1, padx=4, pady=4)

    # ------------------------------------------------------------- polling ---
    def _poll(self):
        with self.lock:
            pct = self.progress["pct"]
            msg = self.progress["message"]
            model_ready = self.model_ready
            pv = self.preview_version
        self.pbar["value"] = pct * 100.0
        self.pct_label.config(text=f"{pct * 100:.0f}%")
        self.status_label.config(text=msg)
        if model_ready and not self.running:
            self.gen_btn.config(state="normal")
        if pv != self._last_preview_version:
            self._last_preview_version = pv
            self._show_preview()
        self.root.after(100, self._poll)

    def _set_progress(self, pct: float, message: str):
        with self.lock:
            self.progress["pct"] = pct
            self.progress["message"] = message

    # ------------------------------------------------- engine thread (MLX) ---
    # ALL MLX work (model load + every generation) runs on this single thread.
    # MLX keeps Metal/CPU streams thread-local, so load and use MUST share one
    # thread — otherwise generation raises "There is no Stream in current thread".
    def _engine_loop(self):
        while True:
            kind, payload = self.job_queue.get()
            try:
                if kind == "load":
                    self._engine_load()
                elif kind == "generate":
                    self._engine_generate(*payload)
            except Exception:  # pragma: no cover - the engine must never die
                traceback.print_exc()
            finally:
                self.job_queue.task_done()

    def _engine_load(self):
        try:
            self._set_progress(0.0, "Loading FLUX.2 [klein] 4B model (~11 s)…")
            model, load_s = load_model()
            with self.lock:
                self.model = model
                self.model_ready = True
            self._set_progress(0.0, f"Model ready in {load_s:.0f}s — load a plate + matte, then Generate.")
        except Exception as e:  # pragma: no cover
            traceback.print_exc()
            with self.lock:
                self.model_error = str(e)
            self._set_progress(0.0, f"Model load FAILED: {e}")
            self.root.after(0, lambda: messagebox.showerror("Model load failed", str(e)))

    # ------------------------------------------------------------- actions ---
    def _browse_image(self):
        p = filedialog.askopenfilename(title="Choose plate EXR",
                                       filetypes=[("EXR", "*.exr"), ("Images", "*.png;*.tif;*.tiff;*.jpg;*.jpeg"), ("All files", "*")])
        if p:
            self.image_var.set(p)

    def _browse_alpha(self):
        p = filedialog.askopenfilename(title="Choose matte EXR",
                                       filetypes=[("EXR", "*.exr"), ("Images", "*.png;*.tif;*.tiff;*.jpg;*.jpeg"), ("All files", "*")])
        if p:
            self.alpha_var.set(p)

    def _browse_outdir(self):
        p = filedialog.askdirectory(title="Choose output folder")
        if p:
            self.outdir_var.set(p)

    def _randomize_seed(self):
        self.seed_var.set(str(random.randint(0, 2**31 - 1)))

    def _open_output(self):
        if self.last_output and os.path.exists(self.last_output):
            os.system(f'open -R "{self.last_output}"')

    def _on_generate(self):
        if self.running:
            return
        with self.lock:
            if not self.model_ready:
                messagebox.showinfo("Not ready",
                                    "The model is still loading — try again in a few seconds.")
                return

        image = self.image_var.get().strip()
        alpha = self.alpha_var.get().strip()
        prompt = self.prompt_text.get("1.0", "end").strip()
        colorspace = self.colorspace_var.get()
        try:
            steps = max(1, int(self.steps_var.get()))
        except ValueError:
            steps = 5
            self.steps_var.set("5")
        try:
            seed = int(self.seed_var.get())
        except ValueError:
            seed = random.randint(0, 2**31 - 1)
            self.seed_var.set(str(seed))
        outdir = self.outdir_var.get().strip() or str(PROJECT_DIR / "outputs")

        if not image or not os.path.isfile(image):
            messagebox.showerror("Missing plate", "Choose a valid plate EXR file.")
            return
        if not alpha or not os.path.isfile(alpha):
            messagebox.showerror("Missing matte", "Choose a valid matte EXR file.")
            return
        if not prompt:
            messagebox.showerror("Missing prompt",
                                 "Enter a prompt describing the target scene.")
            return

        out_path = Path(outdir) / f"genfill_{colorspace}_{time.strftime('%Y%m%d-%H%M%S')}.exr"

        self.running = True
        self.gen_btn.config(state="disabled")
        self._set_progress(0.0, "Starting…")
        # Hand the job to the single engine thread (load + generate share it).
        self.job_queue.put(("generate", (image, alpha, prompt, colorspace, steps, seed, out_path)))

    # ----------------------------------------------------------- generate ---
    def _engine_generate(self, image, alpha, prompt, colorspace, steps, seed, out_path):
        t0 = time.time()
        try:
            workdir = PROJECT_DIR / "work" / "ui"
            workdir.mkdir(parents=True, exist_ok=True)

            self._set_progress(0.02, "Preparing inputs…")
            if colorspace == "aces":
                from worker_aces import prepare_job_aces, composite_aces
                job = prepare_job_aces(image, alpha, workdir, tag=f"ui_seed{seed}")
            else:
                job = prepare_job(image, alpha, workdir, tag=f"ui_seed{seed}")

            model = self.model
            callbacks = getattr(model, "callbacks", None)
            unsub = None
            if callbacks is not None and hasattr(callbacks, "subscribe_progress"):
                def on_progress(event):
                    if event.phase == "denoise" and event.total_steps > 0:
                        frac = event.step / event.total_steps
                        # denoise occupies 10% .. 88% of the bar
                        self._set_progress(0.10 + 0.78 * frac,
                                           f"Generating — step {event.step}/{event.total_steps}")
                    elif event.phase in ("start", "encode"):
                        self._set_progress(0.06, "Encoding prompt / image…")
                    elif event.phase in ("decode", "post", "complete"):
                        self._set_progress(0.90, "Decoding…")
                unsub = callbacks.subscribe_progress(on_progress)

            self._set_progress(0.08, "Generating…")
            gen_u8, gen_t, wall_t = inpaint(model, job, prompt, seed=seed, steps=steps)
            if unsub is not None:
                unsub()

            self._set_progress(0.93, "Compositing over plate…")
            if colorspace == "aces":
                comp = composite_aces(gen_u8, job)
            else:
                comp = composite_linear(gen_u8, job)

            self._set_progress(0.96, "Writing EXR…")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            write_exr_rgb(out_path, comp)

            self._set_progress(0.98, "Building preview…")
            before, after = self._make_previews(image, comp, colorspace, job)

            elapsed = time.time() - t0
            with self.lock:
                self.preview_before = before
                self.preview_after = after
                self.preview_version += 1
                self.last_output = str(out_path)
            self._set_progress(
                1.0,
                f"Done in {elapsed:.0f}s  →  {out_path.name}   "
                f"(seed {seed}, {steps} steps, {colorspace})",
            )
        except Exception as e:  # pragma: no cover
            traceback.print_exc()
            self._set_progress(0.0, f"FAILED: {e}")
        finally:
            self.running = False

    # ------------------------------------------------------------- preview ---
    def _make_previews(self, image_path, comp, colorspace, job):
        plate = read_exr_rgb(image_path)
        if colorspace == "aces":
            from worker_aces import aces_to_display_u8
            plate_u8 = aces_to_display_u8(plate)
            comp_u8 = aces_to_display_u8(comp)
        else:
            plate_u8 = (np.clip(srgb_oetf(plate), 0, 1) * 255).astype(np.uint8)
            comp_u8 = (np.clip(srgb_oetf(comp), 0, 1) * 255).astype(np.uint8)

        # Highlight the matte region on the "before" panel.
        before = plate_u8.astype(np.float32)
        matte = job.binary  # H x W bool, unpadded
        before[..., 0] = np.where(matte, before[..., 0] * 0.55 + 255 * 0.45, before[..., 0])
        before[..., 1] = np.where(matte, before[..., 1] * 0.55, before[..., 1])
        before[..., 2] = np.where(matte, before[..., 2] * 0.55, before[..., 2])
        before_u8 = before.astype(np.uint8)

        return self._down(before_u8), self._down(comp_u8)

    def _down(self, u8: np.ndarray, width: int = PREVIEW_WIDTH) -> Image.Image:
        img = Image.fromarray(u8)
        w, h = img.size
        nh = max(1, int(round(h * width / w)))
        return img.resize((width, nh), Image.LANCZOS)

    def _show_preview(self):
        with self.lock:
            before = self.preview_before
            after = self.preview_after
        if before is None or after is None:
            return
        self._photo_before = ImageTk.PhotoImage(before)
        self._photo_after = ImageTk.PhotoImage(after)
        self.before_label.config(image=self._photo_before, text="")
        self.after_label.config(image=self._photo_after, text="")


def main() -> int:
    root = tk.Tk()
    GenerationFillUI(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())