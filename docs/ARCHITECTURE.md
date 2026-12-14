# Architecture

## Pipeline

```
Nuke (its own Python)                         .venv (Python 3.13, Apple MLX)
┌──────────────────────────────┐  subprocess  ┌─────────────────────────────────┐
│ GenerationFill node (nuke/)  │ ───────────► │ nuke/node_worker.py             │
│  - renders plate @ playhead  │   argv       │   ├─ worker.py        core I/O  │
│  - writes plate+matte EXR    │              │   ├─ worker_aces.py   ACES I/O  │
│  - drives ProgressTask bar   │ ◄─────────── │   └─ worker_genfill.py (CLI)    │
│  - loads result, flips Switch│  PROGRESS /  │  mlx-gen flux2.inpaint          │
│                              │  RESULT /    │  FLUX.2 [klein] 4B (models/)    │
└──────────────────────────────┘  ERROR lines └─────────────────────────────────┘
```

Why a subprocess: Nuke embeds its own Python (3.11) and the engine needs the venv's Python 3.13 + MLX wheels; the engine is also free to crash without taking Nuke down. The node scrubs `PYTHONPATH` / `VIRTUAL_ENV` / `PYTHONHOME` from the child environment and parses a tab-separated stdout protocol:

```
PROGRESS<TAB>0..1<TAB>message      (many)
RESULT<TAB>{json}                  (once, on success)
ERROR<TAB>message                  (once, on failure - child is reaped)
```

Progress is real: the engine's own callback registry (`model.callbacks.subscribe_progress`) fires per denoise step; nothing is simulated.

## Colour management (pixel-validated)

- **Untagged EXR plates** are a bit-exact passthrough (a Read labelled `default (scene_linear)` is treated as raw; Write is raw) — verified `max_diff 0.0`.
- **aces mode**: the engine converts plate ACEScg → ACES2065-1 (PyOpenColorIO, bundled config), inpaints, converts back, and writes **true ACES2065-1, untagged**. The result Read is then pinned to `aces_interchange` — **after** `reload()` (reload re-introspects the file and would undo an earlier pin).
- **scene-linear mode**: output shares the plate's own space; the result Read is left untouched.
- **Matte**: the engine reads channel 0, normalises, binarises at 0.5. A matte whose alpha channel is missing is detected and its first channel used (avoids the all-black matte trap).
- OCIO gotcha that shaped the code: `applyRGB` mutates in place — arrays are copied before use.

## Engine

- `mlx-gen` 0.41.1, `flux2.inpaint` route, local snapshot loaded with `--base-model flux2`.
- FLUX.2 [klein] 4B is distilled: **guidance 1.0, no negative prompt, 5 steps** is the validated configuration.
- The model is loaded per subprocess run; the standalone GUI loads it once and keeps it warm.
- Latent grid: height/width must divide by 16 (the worker pads).

## Model

`black-forest-labs/FLUX.2-klein-4B` — 25 files, Apache-2.0. The engine consumes the standard layout (`model_index.json` → `transformer/`, `text_encoder/`, `vae/`, `tokenizer/`, `scheduler/`). The repo's top-level single-file checkpoint (`flux-2-klein-4b.safetensors`) is downloaded as well so the local snapshot is byte-identical to the validated one; the engine does not read it.

## Packaged copies vs the validated original

The repo copies are functionally identical to the validated originals; the only differences are path plumbing so the repo works from any location:

| File | Change |
|---|---|
| `nuke/generationfill_node.py` | `PROJECT_DIR` derived from `__file__` (repo root) with `GENERATION_FILL_DIR` override; worker path `nuke/node_worker.py`; two docstring path references |
| `nuke/node_worker.py` | `engine/` added to `sys.path`; docstring path references |
| `engine/worker.py` | `PROJECT_DIR = Path(__file__).resolve().parents[1]` (repo root from `engine/`) |
| `engine/worker_aces.py` | same one-line change |
| `engine/genfill_ui.py` | `ENGINE_DIR` (own folder, for imports) split from `PROJECT_DIR` (repo root, for outputs/work); docstring run command |
| `engine/worker_genfill.py` | byte-identical |
| `configs/*.ocio` | byte-identical |

All engine logic, colour handling, knob behaviour and the node graph are unchanged.

## Known limitations

- Unmasked-region drift (~0.038) is handled by re-compositing over the original plate — outside the mask is bit-exact.
- 2560×1440 timing (~2–2.5 min/frame, ~16–20 GB RSS) is an estimate, not benchmarked.
- Sequence work is per-frame at the playhead.