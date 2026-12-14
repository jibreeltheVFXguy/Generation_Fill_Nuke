#!/usr/bin/env python3
"""Generation Fill — UNIFIED inpainting worker (single entry point for the Nuke node).

One pipeline, two colour layers, selected by --colorspace:

  scene-linear  the "regular" pipeline. Plate + matte are scene-linear sRGB EXR.
                scene-linear -> sRGB OETF -> model -> EOTF -> scene-linear.
                Output written in the SAME scene-linear space as the input.
                Colour layer: worker.py (srgb_oetf / srgb_eotf).

  aces          ACES 2.0 pipeline. Plate is ACES2065-1 EXR (untagged interchange),
                matte 0..10000. ACES2065-1 -> sRGB display (OCIO forward view) ->
                model -> inverse view -> ACES2065-1 composite -> ACES2065-1 output
                (same space as the plate, so it drops into Nuke with no hue shift).
                Colour layer: worker_aces.py (PyOpenColorIO, user's studio config).

Both layers share the engine (worker.load_model / worker.inpaint) and the Job /
EXR-I/O / compositing core. Compositing is always done in the PLATE's native space
so pixels where alpha == 0 stay bit-identical to the source (Nuke roto+merge).

Usage:
  worker_genfill.py --image plate.exr --alpha matte.exr --out out.exr \
      --prompt "..." [--colorspace scene-linear|aces] [--seed 42] [--steps 4] \
      [--workdir work] [--verify]

The Nuke "Generation Fill" node shells out to this with the venv python.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

# Core engine + scene-linear colour layer.
from worker import (
    read_exr_rgb, write_exr_rgb, prepare_job, load_model, inpaint,
    composite_linear, verify_composite,
)

PROJECT_DIR = Path(__file__).resolve().parent

COLORSPACES = ("scene-linear", "aces")


# ------------------------------------------------------- scene-linear run ----

def run_scene_linear_pipeline(
    image_exr: str, alpha_exr: str, out_exr: str, prompt: str,
    seed: int = 42, steps: int = 4, workdir: str = "work",
) -> Dict[str, Any]:
    """Full scene-linear inpainting pipeline (mirrors run_aces_pipeline)."""
    t0 = time.time()
    job = prepare_job(image_exr, alpha_exr, workdir, tag=f"seed{seed}")
    model, load_s = load_model()
    gen_u8, gen_t, wall_t = inpaint(model, job, prompt, seed=seed, steps=steps)
    out_lin = composite_linear(gen_u8, job)          # scene-linear float32
    checks = verify_composite(out_lin, job)
    out_path = Path(out_exr)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_exr_rgb(out_path, out_lin)
    return {
        "seed": seed, "steps": steps, "prompt": prompt, "output": str(out_path),
        "time_s": time.time() - t0, "load_s": load_s, "gen_s": gen_t, "wall_s": wall_t,
        "colorspace_in": "scene-linear sRGB", "colorspace_out": "scene-linear sRGB",
        "composited_in": "scene-linear sRGB", "checks": checks,
    }


# ------------------------------------------------------------- dispatch ----

def run_job(
    image_exr: str, alpha_exr: str, out_exr: str, prompt: str,
    colorspace: str = "scene-linear", seed: int = 42, steps: int = 4,
    workdir: str = "work", verify: bool = False,
) -> Dict[str, Any]:
    """Run the selected colour pipeline. Returns a result dict."""
    colorspace = colorspace.strip().lower()
    if colorspace == "aces":
        from worker_aces import run_aces_pipeline
        result = run_aces_pipeline(image_exr, alpha_exr, out_exr, prompt,
                                   seed=seed, steps=steps, workdir=workdir)
        result["colorspace_in"] = "ACES2065-1"
    elif colorspace in ("scene-linear", "srgb-linear", "rec709", "srgb"):
        result = run_scene_linear_pipeline(image_exr, alpha_exr, out_exr, prompt,
                                           seed=seed, steps=steps, workdir=workdir)
        result.setdefault("colorspace_in", "scene-linear sRGB")
    else:
        raise ValueError(f"unknown colorspace {colorspace!r}; choose from {COLORSPACES}")

    if verify:
        result["verify"] = _verify_bitexact(image_exr, alpha_exr, out_exr, colorspace)
    return result


def _verify_bitexact(image_exr, alpha_exr, out_exr, colorspace) -> Dict[str, Any]:
    """Re-read plate + output and confirm alpha==0 pixels are bit-identical."""
    plate = read_exr_rgb(image_exr)
    alpha_raw = read_exr_rgb(alpha_exr)[..., 0].astype(np.float32)
    alpha = alpha_raw / alpha_raw.max()
    out = read_exr_rgb(out_exr)
    # ACES output is written as ACES2065-1 -- the SAME space as the plate -- so the
    # comparison is direct (no conversion). Scene-linear output is also plate-native.
    outside = alpha == 0.0
    if not outside.any():
        return {"outside_px": 0, "bitexact": True}
    diff = np.abs(out[outside] - plate[outside]).max()
    return {"outside_px": int(outside.sum()), "max_diff": float(diff),
            "bitexact": bool(diff == 0.0)}


# ------------------------------------------------------------------ CLI ----

def main() -> int:
    ap = argparse.ArgumentParser(description="Generation Fill unified inpainting worker")
    ap.add_argument("--image", required=True, help="input plate EXR (RGB float32)")
    ap.add_argument("--alpha", required=True, help="matte EXR (single channel)")
    ap.add_argument("--out", required=True, help="output EXR path")
    ap.add_argument("--prompt", required=True, help="target-scene caption")
    ap.add_argument("--colorspace", default="scene-linear", choices=list(COLORSPACES))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--workdir", default="work")
    ap.add_argument("--verify", action="store_true", help="re-read + bit-exact check")
    ap.add_argument("--json", action="store_true", help="print result as JSON")
    args = ap.parse_args()

    result = run_job(args.image, args.alpha, args.out, args.prompt,
                     colorspace=args.colorspace, seed=args.seed, steps=args.steps,
                     workdir=args.workdir, verify=args.verify)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"colorspace : {args.colorspace}")
        print(f"output     : {result['output']}")
        print(f"timings    : load {result['load_s']:.1f}s | gen {result['gen_s']:.1f}s | "
              f"wall {result['wall_s']:.1f}s | total {result['time_s']:.1f}s")
        if "verify" in result:
            v = result["verify"]
            print(f"verify     : outside {v['outside_px']} px bit-exact={v.get('bitexact')} "
                  f"(max diff {v.get('max_diff', 0):.6f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())