#!/usr/bin/env python3
"""Generation Fill — ACES color-managed inpainting worker.

Same FLUX.2 [klein] 4B engine as worker.py, but color management runs through
the ACES v2.0 Studio OCIO config (configs/*.ocio):
  input  : ACES2065-1 EXR -> ACES 2.0 view transform (RRT+ODT) -> sRGB uint8 model input
  model  : flux2.inpaint (white = repaint)
  output : sRGB uint8 -> inverse view -> ACES2065-1 -> composite -> ACEScg EXR

Compositing happens in ACES2065-1 (plate-native) so pixels where alpha == 0 are
bit-identical to the source plate; the composited frame is then converted to
ACEScg (scene_linear role) for output.
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Dict, Any

import numpy as np
from PIL import Image

# OCIO config must be set before PyOpenColorIO loads.
PROJECT_DIR = Path(__file__).resolve().parents[1]  # repo root (this file lives in engine/)
OCIO_CONFIG = PROJECT_DIR / "configs" / "studio-config-all-views-v3.0.0_aces-v2.0_ocio-v2.4.ocio"
os.environ["OCIO"] = str(OCIO_CONFIG)

import PyOpenColorIO as ocio

# Reuse color-agnostic parts from the base worker.
from worker import (
    Job, read_exr_rgb, write_exr_rgb, load_model, inpaint,
    PAD_MULTIPLE, MODEL_DIR,
)

DISPLAY = "sRGB - Display"
VIEW = "ACES 2.0 - SDR 100 nits (Rec.709)"
SRC_INTERCHANGE = "ACES2065-1"   # aces_interchange role
SRC_SCENE = "ACEScg"             # scene_linear role


def _make_proc(src: str, direction: ocio.TransformDirection):
    dvt = ocio.DisplayViewTransform(src=src, display=DISPLAY, view=VIEW, direction=direction)
    vp = ocio.LegacyViewingPipeline()
    vp.setDisplayViewTransform(dvt)
    return vp.getProcessor(ocio.GetCurrentConfig()).getDefaultCPUProcessor()


_FWD = None
_INV = None
_INV_ACESCG = None


def _procs():
    global _FWD, _INV, _INV_ACESCG
    if _FWD is None:
        _FWD = _make_proc(SRC_INTERCHANGE, ocio.TransformDirection.TRANSFORM_DIR_FORWARD)
        _INV = _make_proc(SRC_INTERCHANGE, ocio.TransformDirection.TRANSFORM_DIR_INVERSE)
        _INV_ACESCG = _make_proc(SRC_SCENE, ocio.TransformDirection.TRANSFORM_DIR_INVERSE)
    return _FWD, _INV, _INV_ACESCG


def aces_to_display_u8(img_aces: np.ndarray) -> np.ndarray:
    """ACES2065-1 scene-linear -> ACES 2.0 view -> sRGB uint8 (model input)."""
    fwd, _, _ = _procs()
    a = np.array(img_aces, dtype=np.float32)  # np.array always copies (ascontiguousarray would NOT)
    fwd.applyRGB(a)  # in place -> sRGB display-referred float
    return (np.clip(a, 0.0, 1.0) * 255.0).round().astype(np.uint8)


def display_u8_to_aces(img_u8: np.ndarray) -> np.ndarray:
    """sRGB uint8 -> inverse view -> ACES2065-1 scene-linear float32."""
    _, inv, _ = _procs()
    a = np.ascontiguousarray(img_u8.astype(np.float32) / 255.0)
    inv.applyRGB(a)  # in place -> ACES2065-1
    return a.astype(np.float32)


_CS_PROC_CACHE: dict = {}


def _cs_proc(src: str, dst: str):
    """Clean scene-referred colour-space conversion (pure primaries CSC).

    Uses OCIO ColorSpaceTransform -- NOT a display/view round-trip. This is the
    only correct way to convert ACES2065-1 <-> ACEScg: routing through a display
    view tone-maps HDR and gamut-compresses saturated colours, which is lossy
    (round-trip error up to ~1.0 on saturated pixels) and produces a global
    colour cast. The ColorSpaceTransform is linear and lossless (round-trip
    error ~1e-7), so untouched plate pixels keep their exact colour.
    """
    key = (src, dst)
    if key not in _CS_PROC_CACHE:
        cst = ocio.ColorSpaceTransform()
        cst.setSrc(src)
        cst.setDst(dst)
        _CS_PROC_CACHE[key] = ocio.GetCurrentConfig().getProcessor(cst).getDefaultCPUProcessor()
    return _CS_PROC_CACHE[key]


def aces_to_acescg(img_aces: np.ndarray) -> np.ndarray:
    """ACES2065-1 -> ACEScg: clean scene-referred primaries conversion (AP0 -> AP1).

    Lossless and linear -- no tone mapping, no gamut clipping, no colour cast.
    """
    proc = _cs_proc(SRC_INTERCHANGE, SRC_SCENE)
    a = np.array(img_aces, dtype=np.float32)  # np.array always copies (applyRGB is in-place)
    proc.applyRGB(a)
    return a.astype(np.float32)


def acescg_to_aces(img_acescg: np.ndarray) -> np.ndarray:
    """ACEScg -> ACES2065-1: clean inverse of aces_to_acescg."""
    proc = _cs_proc(SRC_SCENE, SRC_INTERCHANGE)
    a = np.array(img_acescg, dtype=np.float32)
    proc.applyRGB(a)
    return a.astype(np.float32)


def prepare_job_aces(image_exr: str | Path, alpha_exr: str | Path, workdir: str | Path, tag: str = "job_aces") -> Job:
    """Load ACES2065-1 plate + alpha, normalize alpha to 0-1, forward-view to sRGB uint8, pad."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    img_aces = read_exr_rgb(image_exr)  # HWC float32 ACES2065-1
    alpha_raw = read_exr_rgb(alpha_exr)[..., 0].astype(np.float32)
    # Normalize alpha: binary matte at 0-10000 scale -> 0-1.
    alpha_max = alpha_raw.max()
    if alpha_max > 1.0:
        alpha = alpha_raw / alpha_max
    else:
        alpha = alpha_raw

    h, w = alpha.shape
    if img_aces.shape[:2] != (h, w):
        raise ValueError(f"size mismatch: image {img_aces.shape[:2]} vs alpha {(h, w)}")

    binary = alpha > 0.5
    ph = ((h + PAD_MULTIPLE - 1) // PAD_MULTIPLE) * PAD_MULTIPLE
    pw = ((w + PAD_MULTIPLE - 1) // PAD_MULTIPLE) * PAD_MULTIPLE
    top = (ph - h) // 2
    bottom = ph - h - top
    left = (pw - w) // 2
    right = pw - w - left

    disp = aces_to_display_u8(img_aces)  # uint8 sRGB
    disp_pad = np.pad(disp, ((top, bottom), (left, right), (0, 0)), mode="edge")
    mask_pad = np.pad(
        (binary.astype(np.uint8) * 255),
        ((top, bottom), (left, right)),
        mode="constant",
        constant_values=0,
    )

    image_png = workdir / f"{tag}_image_srgb.png"
    mask_png = workdir / f"{tag}_mask_binary.png"
    Image.fromarray(disp_pad).save(image_png)
    Image.fromarray(np.stack([mask_pad] * 3, axis=-1)).save(mask_png)

    return Job(
        image_png=image_png,
        mask_png=mask_png,
        img_lin=img_aces,  # ACES2065-1 (not scene-linear sRGB, but structurally the same)
        alpha=alpha,
        binary=binary,
        h=h,
        w=w,
        ph=ph,
        pw=pw,
        top=top,
        left=left,
        meta={"source": str(image_exr), "matte": str(alpha_exr), "colorspace": "ACES2065-1"},
    )


def composite_aces(gen_disp_u8: np.ndarray, job: Job) -> np.ndarray:
    """Model output (sRGB uint8, padded) -> ACES2065-1 -> crop -> composite over plate.

    alpha==0 pixels bit-identical to plate (in ACES2065-1 space).
    Returns ACES2065-1 composite (written directly as the output -- matches the plate).
    """
    patch_aces = display_u8_to_aces(gen_disp_u8)  # ACES2065-1, padded
    patch_aces = patch_aces[job.top:job.top + job.h, job.left:job.left + job.w]  # crop

    a = job.alpha[..., None]
    comp_aces = job.img_lin.astype(np.float64) * (1.0 - a) + patch_aces.astype(np.float64) * a
    comp_aces = comp_aces.astype(np.float32)
    return comp_aces


def run_aces_pipeline(
    image_exr: str,
    alpha_exr: str,
    out_exr: str,
    prompt: str,
    seed: int = 42,
    steps: int = 4,
    workdir: str = "work",
) -> Dict[str, Any]:
    """Full ACES inpainting pipeline: load plate, inpaint, composite in ACES2065-1, write ACES2065-1 (matches the input plate's colour space so it drops into Nuke with no hue shift)."""
    t0 = time.time()

    # Prepare job (ACES).
    job = prepare_job_aces(image_exr, alpha_exr, workdir, tag=f"aces_seed{seed}")

    # Load model.
    model, load_s = load_model()

    # Inpaint -> (uint8 sRGB display array padded, gen_time, wall_time).
    gen_u8, gen_t, wall_t = inpaint(model, job, prompt, seed=seed, steps=steps)

    # Composite in ACES2065-1.
    comp_aces = composite_aces(gen_u8, job)

    # Write ACES2065-1 directly -- SAME colour space as the input plate. Nuke's OCIO
    # file-rules read untagged EXRs as ACES2065-1, so this drops into the comp with no
    # hue shift. (Writing ACEScg made Nuke misread it as ACES2065-1 -- work/nuke_mismatch.py.)
    out_path = Path(out_exr)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_exr_rgb(out_path, comp_aces)

    t1 = time.time()
    return {
        "seed": seed,
        "steps": steps,
        "prompt": prompt,
        "output": str(out_path),
        "time_s": t1 - t0,
        "load_s": load_s,
        "gen_s": gen_t,
        "wall_s": wall_t,
        "colorspace_out": "ACES2065-1",
        "composited_in": "ACES2065-1",
    }