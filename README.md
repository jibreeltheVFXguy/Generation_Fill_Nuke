# Generation Fill — generative inpainting for Nuke on Apple Silicon

Tutorial: https://youtu.be/OcH67qi2cuE

A free, local alternative to Photoshop's **Generative Fill**, built as a Nuke node.

Mask a region with a Roto, describe the scene that should appear there, and **GenerationFill** runs [FLUX.2 [klein] 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) locally on your Mac's GPU (Apple MLX), then composites the result back into your graph — **bit-exact outside the mask**.

Works on stills, EXR sequences and MOV clips: the node freezes the timeline playhead frame, inpaints it, and hands you back a full-frame result.

## What you get

- A Nuke node (`GenerationFill`) with real per-step progress, tile-colour status indicators, and automatic result loading via an internal Switch.
- Two colour pipelines: **ACES** (result written as true ACES2065-1) and **scene-linear** — both pixel-verified.
- One-command setup that installs the engine and downloads the model automatically.

## Requirements

| | |
|---|---|
| Hardware | Apple Silicon Mac (M1–M4+), 32 GB+ unified memory recommended (developed on a Mac Studio M4 Max, 64 GB RAM) |
| OS | macOS (developed on macOS 27) |
| Nuke | Any recent Nuke (developed on Nuke 17.0v1). The engine runs outside Nuke, so the node uses only long-stable API. |
| Python | 3.10+ for the engine virtualenv (`brew install python@3.13` or python.org) |
| Disk | ~50 GB free (recommended) |
| Internet | First setup only (engine + model downloads) |

## Quickstart

Download `Generation_Fill_Nuke.zip` from the [Releases page](https://github.com/jibreeltheVFXguy/Generation_Fill_Nuke/releases/latest), then run:

```bash
# 1. Unzip and move to your home folder
cd ~/Downloads
unzip Generation_Fill_Nuke.zip
mv Generation_Fill_Nuke ~/
cd ~/Generation_Fill_Nuke

# 2. One-shot setup: venv + engine + model download + Nuke plugin install
chmod +x setup.sh
./setup.sh

# 3. Restart Nuke -> Nodes menu -> GenerationFill
```

Then see [docs/USAGE.md](docs/USAGE.md).

## Uninstalling the plugin

```bash
./uninstall.sh          # removes the plugin hooks from ~/.nuke/ (keeps model + venv)
./uninstall.sh --purge  # also deletes the model + venv
```

Restart Nuke afterwards — the node disappears from the Nodes menu.

## Repository layout

```
nuke/          Nuke node + subprocess bridge + installer template
engine/        FLUX.2 engine workers + requirements.txt
configs/       ACES Studio Config (OCIO) used by the ACES pipeline
docs/          INSTALL / USAGE / ARCHITECTURE
setup.sh       One-shot installer (venv, deps, model, plugin)
uninstall.sh   Clean removal
```

The model weights and the Python venv are **not** part of this repo — `setup.sh` downloads/creates them (`models/`, `.venv/`, both git-ignored). The repo itself is a few hundred KB.

## Performance (reference: Mac Studio M4 Max, 64 GB RAM)

Approx. 1.5 minutes per Generate at 2048×1080, 5 steps (includes model load). 2560×1440 ≈ 2–2.5 min/frame (estimate, not benchmarked). Recommended maximum working resolution: 2560×1440.

## Licensing

- **This repo's code**: [GPL-3.0](LICENSE) — free to use, modify, and share; all forks and derivative works must remain open source under GPL-3.0 and retain original attribution.
- **Model**: FLUX.2 [klein] 4B, Apache License 2.0, © Black Forest Labs — downloaded at setup, not redistributed here.
- **Engine**: mlx-gen (MIT, © Laurentiu Palbou / Filip Strand) + MLX (MIT, © Apple) and other permissive-licensed dependencies — installed via pip at setup.
- Full attribution in [THIRD-PARTY-LICENSES.md](THIRD-PARTY-LICENSES.md).

*Not legal advice. Not affiliated with Adobe, Black Forest Labs, The Foundry, Apple, or the Academy of Motion Picture Arts and Sciences.*

## Credits

Developed by Jibreel Mahmood. Engine: [mlx-gen](https://github.com/lpalbou/mlx-gen). Model: [FLUX.2 [klein] 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B). Colour: [OpenColorIO](https://opencolorio.org) + the ACES Studio Config (All Views) by the Academy of Motion Picture Arts and Sciences.
