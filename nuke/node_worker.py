#!/usr/bin/env python3
"""Generation Fill — Nuke node engine worker with REAL progress output.

This is the bridge between the Nuke "GenerationFill" node and the existing,
already-validated FLUX.2 [klein] 4B engine. It reuses the EXACT engine code
(`worker.py` / `worker_aces.py`: prepare_job / load_model / inpaint /
composite / write_exr_rgb) so nothing about how the engine works is compromised.
The only addition over `worker_genfill.py` is machine-readable progress:

    PROGRESS<TAB><fraction 0..1><TAB><message>     (emitted many times)
    RESULT<TAB><json>                              (emitted once on success)
    ERROR<TAB><message>                            (emitted once on failure)

The Nuke node runs this as a SUBPROCESS with the repo's .venv python
(Nuke bundles Python 3.11; the engine needs the venv's Python 3.13 + MLX
wheels), reads the PROGRESS lines, and drives a nuke.ProgressTask.

CLI:
    .venv/bin/python nuke/node_worker.py \
        --image plate.exr --alpha matte.exr --out out.exr \
        --prompt "..." --colorspace aces --seed 123 --steps 5 --workdir work/nuke
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

# Repo root = parent of this file's folder (nuke/); the engine modules
# (worker.py, worker_aces.py, worker_genfill.py) live in the sibling engine/.
PROJECT_DIR = Path(__file__).resolve().parent.parent
ENGINE_DIR = PROJECT_DIR / "engine"
for _p in (str(ENGINE_DIR), str(PROJECT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from worker import (  # noqa: E402  (path set above)
    prepare_job, load_model, inpaint, composite_linear, write_exr_rgb,
)


def emit(progress, message):
    """One machine-readable progress line. fraction is 0..1."""
    sys.stdout.write("PROGRESS\t%.4f\t%s\n" % (float(progress), str(message)))
    sys.stdout.flush()


def fail(message):
    sys.stdout.write("ERROR\t%s\n" % str(message))
    sys.stdout.flush()


def run(image, alpha, out, prompt, colorspace, seed, steps, workdir):
    t0 = time.time()
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    out_path = Path(out)

    emit(0.02, "Preparing inputs…")
    if colorspace == "aces":
        from worker_aces import prepare_job_aces, composite_aces
        job = prepare_job_aces(image, alpha, workdir, tag=f"nuke_seed{seed}")
    else:
        job = prepare_job(image, alpha, workdir, tag=f"nuke_seed{seed}")

    emit(0.04, "Loading FLUX.2 [klein] 4B model…")
    model, load_s = load_model()
    emit(0.08, "Model loaded in %.1fs — generating…" % load_s)

    # REAL per-step progress, straight from the engine's own callback registry
    # (same mechanism the standalone UI uses — nothing is simulated).
    callbacks = getattr(model, "callbacks", None)
    unsub = None
    if callbacks is not None and hasattr(callbacks, "subscribe_progress"):
        def on_progress(event):
            if event.phase == "denoise" and event.total_steps > 0:
                frac = event.step / event.total_steps
                # denoise occupies 10% .. 88% of the bar (matches the UI).
                emit(0.10 + 0.78 * frac,
                     "Generating — step %d/%d" % (event.step, event.total_steps))
            elif event.phase in ("start", "encode"):
                emit(0.09, "Encoding prompt / image…")
            elif event.phase in ("decode", "post", "complete"):
                emit(0.90, "Decoding…")
        unsub = callbacks.subscribe_progress(on_progress)

    gen_u8, gen_t, wall_t = inpaint(model, job, prompt, seed=seed, steps=steps)
    if unsub is not None:
        unsub()

    emit(0.93, "Compositing over plate…")
    if colorspace == "aces":
        comp = composite_aces(gen_u8, job)
    else:
        comp = composite_linear(gen_u8, job)

    emit(0.96, "Writing EXR…")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_exr_rgb(out_path, comp)

    elapsed = time.time() - t0
    emit(1.0, "Done in %.0fs" % elapsed)
    result = {
        "output": str(out_path),
        "seed": int(seed),
        "steps": int(steps),
        "colorspace": colorspace,
        "time_s": round(elapsed, 1),
        "load_s": round(load_s, 1),
        "gen_s": round(gen_t, 1),
        "wall_s": round(wall_t, 1),
    }
    sys.stdout.write("RESULT\t" + json.dumps(result) + "\n")
    sys.stdout.flush()
    return result


def main():
    ap = argparse.ArgumentParser(description="Generation Fill Nuke node worker")
    ap.add_argument("--image", required=True, help="plate EXR (read directly by the engine)")
    ap.add_argument("--alpha", required=True, help="matte EXR (grayscale; engine normalises)")
    ap.add_argument("--out", required=True, help="output composited EXR")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--colorspace", default="scene-linear",
                    choices=["scene-linear", "aces"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--workdir", default=str(PROJECT_DIR / "work" / "nuke"))
    args = ap.parse_args()

    try:
        run(args.image, args.alpha, args.out, args.prompt, args.colorspace,
            args.seed, args.steps, args.workdir)
        return 0
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        fail("%s: %s" % (type(exc).__name__, exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())