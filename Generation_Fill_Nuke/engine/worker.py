#!/usr/bin/env python3
"""Generation Fill — inpainting worker core.

Local FLUX.2 [klein] 4B masked inpainting via MLX-Gen (RePaint-style
per-step latent compositing, ported from diffusers Flux2KleinInpaintPipeline).
Runs entirely from the local snapshot in models/flux2-klein-4B — nothing downloads.

Color pipeline (scene-linear EXR <-> display-referred model):
  input  : scene-linear RGB float32 EXR -> sRGB OETF -> uint8 display PNG
  model  : flux2.inpaint (mask: white = repaint, black = preserve)
  output : uint8 display PNG -> sRGB EOTF -> scene-linear RGB float32

Compositing: the generated patch is blended back over the original plate
through the source alpha matte, so pixels where alpha == 0 stay bit-identical
(Nuke roto+merge semantics).

This module is the engine a Nuke "Generation Fill" node shells out to.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import OpenImageIO as oiio
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parents[1]  # repo root (this file lives in engine/)
MODEL_DIR = PROJECT_DIR / "models" / "flux2-klein-4B"
PAD_MULTIPLE = 16  # FLUX.2 latent grid: height/width must divide by 16


# ---------------------------------------------------------------- color ----

def srgb_oetf(linear: np.ndarray) -> np.ndarray:
    """Scene-linear -> sRGB display (encode)."""
    lin = np.clip(np.asarray(linear, dtype=np.float64), 0.0, None)
    lo = lin * 12.92
    hi = 1.055 * np.power(np.clip(lin, 0.0031308, None), 1.0 / 2.4) - 0.055
    return np.where(lin <= 0.0031308, lo, hi)


def srgb_eotf(display: np.ndarray) -> np.ndarray:
    """sRGB display -> scene-linear (decode)."""
    d = np.clip(np.asarray(display, dtype=np.float64), 0.0, 1.0)
    lo = d / 12.92
    hi = np.power((np.clip(d, 0.04045, None) + 0.055) / 1.055, 2.4)
    return np.where(d <= 0.04045, lo, hi)


# --------------------------------------------------------------- EXR I/O ----

def read_exr_rgb(path: str | Path) -> np.ndarray:
    """Read an EXR as HWC float32 RGB. Raises on missing alpha/channels."""
    inp = oiio.ImageInput.open(str(path))
    if not inp:
        raise IOError(f"cannot open {path}")
    try:
        spec = inp.spec()
        arr = np.array(inp.read_image()).astype(np.float32)
    finally:
        inp.close()
    if arr.ndim == 2:  # single channel -> RGB
        arr = np.stack([arr] * 3, axis=-1)
    if arr.ndim == 3 and arr.shape[-1] == 4:  # drop alpha
        arr = arr[..., :3]
    if arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError(f"expected HWC RGB, got {arr.shape} for {path}")
    return arr


def write_exr_rgb(path: str | Path, arr: np.ndarray) -> None:
    """Write HWC float32 RGB as EXR (channels R, G, B)."""
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError(f"expected HWC RGB, got {arr.shape}")
    h, w, _ = arr.shape
    out = oiio.ImageOutput.create(str(path))
    if not out:
        raise IOError(f"cannot create output {path}")
    spec = oiio.ImageSpec(w, h, 3, oiio.TypeFloat)
    if not out.open(str(path), spec):
        raise IOError(f"cannot open {path} for writing")
    try:
        out.write_image(arr)
    finally:
        out.close()


# ------------------------------------------------------------------- job ----

@dataclass
class Job:
    """Prepared inpainting job: padded model inputs + data needed to composite back."""
    image_png: Path          # display-referred (sRGB OETF) uint8 PNG, padded to /16
    mask_png: Path           # binary 0/255 RGB PNG (white = repaint), padded
    img_lin: np.ndarray      # original scene-linear float32 HWC (unpadded)
    alpha: np.ndarray        # source matte H float32 0..1 (unpadded) — blend matte
    binary: np.ndarray       # alpha > 0.5 bool HxW (unpadded) — model repaint region
    h: int                   # original height
    w: int                   # original width
    ph: int                  # padded height
    pw: int                  # padded width
    top: int                 # pad offsets (image edge-padded, mask zero-padded)
    left: int
    meta: dict = field(default_factory=dict)


def prepare_job(image_exr: str | Path, alpha_exr: str | Path, workdir: str | Path,
                tag: str = "job") -> Job:
    """Read plate + matte, convert to model inputs, pad to /16 divisibility."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    img_lin = read_exr_rgb(image_exr)                 # HWC float32 scene-linear
    alpha = read_exr_rgb(alpha_exr)[..., 0].astype(np.float32)  # H (matte ch 0)
    h, w = alpha.shape
    if img_lin.shape[:2] != (h, w):
        raise ValueError(f"image {img_lin.shape[:2]} vs matte {(h, w)} size mismatch")

    binary = alpha > 0.5
    ph = ((h + PAD_MULTIPLE - 1) // PAD_MULTIPLE) * PAD_MULTIPLE
    pw = ((w + PAD_MULTIPLE - 1) // PAD_MULTIPLE) * PAD_MULTIPLE
    top = (ph - h) // 2
    bottom = ph - h - top
    left = (pw - w) // 2
    right = pw - w - left

    # display-referred uint8 image (sRGB OETF), edge-padded
    disp = (np.clip(srgb_oetf(img_lin), 0.0, 1.0) * 255.0).round().astype(np.uint8)
    disp_pad = np.pad(disp, ((top, bottom), (left, right), (0, 0)), mode="edge")
    mask_pad = np.pad(binary.astype(np.uint8) * 255, ((top, bottom), (left, right)),
                      mode="constant", constant_values=0)

    image_png = workdir / f"{tag}_image_srgb.png"
    mask_png = workdir / f"{tag}_mask_binary.png"
    Image.fromarray(disp_pad).save(image_png)
    Image.fromarray(np.stack([mask_pad] * 3, axis=-1)).save(mask_png)

    return Job(image_png=image_png, mask_png=mask_png, img_lin=img_lin, alpha=alpha,
               binary=binary, h=h, w=w, ph=ph, pw=pw, top=top, left=left,
               meta={"source": str(image_exr), "matte": str(alpha_exr)})


# ------------------------------------------------------------ inference ----

def load_model():
    """Load Flux2KleinInpaint from the LOCAL snapshot. Returns (model, load_seconds)."""
    from mflux.models.common.config import ModelConfig
    from mflux.models.flux2.variants.edit.flux2_klein_inpaint import Flux2KleinInpaint

    t0 = time.perf_counter()
    model = Flux2KleinInpaint(model_path=str(MODEL_DIR),
                              model_config=ModelConfig.flux2_klein_4b())
    return model, time.perf_counter() - t0


def inpaint(model, job: Job, prompt: str, seed: int, steps: int):
    """Run one masked inpaint. Returns (display_u8 HWC uint8 padded, generation_time_s,
    wall_time_s). guidance/negative defaults are distilled-correct (1.0 / none)."""
    t0 = time.perf_counter()
    gen = model.generate_image(
        seed=seed,
        prompt=prompt,
        image_path=str(job.image_png),
        mask_path=str(job.mask_png),
        num_inference_steps=steps,
        height=job.ph,
        width=job.pw,
    )
    wall = time.perf_counter() - t0
    arr = np.asarray(gen.image.convert("RGB"), dtype=np.uint8)
    if arr.shape[:2] != (job.ph, job.pw):
        raise ValueError(f"model returned {arr.shape[:2]}, expected {(job.ph, job.pw)}")
    return arr, float(gen.generation_time), wall


# ----------------------------------------------------------- composite ----

def composite_linear(gen_disp_u8: np.ndarray, job: Job) -> np.ndarray:
    """Model output (display uint8, padded) -> scene-linear float32, cropped,
    blended over the original plate through the source alpha matte.
    Pixels where alpha == 0 are bit-identical to the source."""
    lin = srgb_eotf(gen_disp_u8.astype(np.float64) / 255.0)
    lin = lin[job.top:job.top + job.h, job.left:job.left + job.w]  # crop pads
    a = job.alpha[..., None]
    out = job.img_lin.astype(np.float64) * (1.0 - a) + lin * a
    return out.astype(np.float32)


def verify_composite(out_lin: np.ndarray, job: Job) -> dict:
    """Sanity checks on a composited result. Returns dict of pass/fail + stats."""
    src = job.img_lin
    checks = {}
    checks["shape_ok"] = out_lin.shape == src.shape
    checks["finite"] = bool(np.isfinite(out_lin).all())
    outside = job.alpha == 0.0
    checks["outside_bitexact"] = bool(np.array_equal(out_lin[outside], src[outside])) if outside.any() else True
    inside = job.binary
    diff = np.abs(out_lin - src).max(axis=-1)
    checks["inside_changed_mean"] = float(diff[inside].mean()) if inside.any() else 0.0
    checks["inside_changed_ok"] = checks["inside_changed_mean"] > 0.005
    return checks