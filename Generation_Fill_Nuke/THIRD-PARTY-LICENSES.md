# Third-party licences and attribution

This repository's own code is licensed under GNU General Public License v3.0
(GPL-3.0) (see `LICENSE`). Every component it installs, downloads, or bundles
remains under its own licence.
Nothing in this file grants rights in any third-party component.

## Downloaded / installed at setup time (NOT redistributed in this repo)

| Component | Licence | Copyright | Used for |
|---|---|---|---|
| FLUX.2 [klein] 4B model | Apache License 2.0 | © Black Forest Labs | The inpainting model. Repo: https://huggingface.co/black-forest-labs/FLUX.2-klein-4B (public — no login). Downloaded by `setup.sh` into `models/` |
| mlx-gen 0.41.1 | MIT License | © Laurentiu Palbou / Filip Strand (upstream mflux) | FLUX.2 runtime on Apple MLX. https://github.com/lpalbou/mlx-gen |
| mlx / mlx-metal 0.32.5 | MIT License | © Apple Inc. | MLX array framework + Metal backend (mlx-gen dependencies) |
| PyTorch 2.15.0 | BSD-3-Clause | © PyTorch Contributors | mlx-gen dependency |
| transformers 5.24.1 / tokenizers 0.23.3 / safetensors 0.8.0 | Apache License 2.0 | Hugging Face / contributors | Text-encoder stack (mlx-gen dependencies) |
| OpenImageIO 3.2.3.0 | Apache License 2.0 | © OpenImageIO contributors | EXR I/O |
| opencolorio (PyOpenColorIO) 2.6.0 | Apache License 2.0 | © contributors to the OpenColorIO Project | ACES colour transforms |
| NumPy 2.5.5 | BSD-3-Clause | © NumPy Developers | Arrays |
| Pillow 13.0.0 | MIT-CMU | © Jeffrey A. Clark et al. | Image decoding |
| opencv-python 4.14.0.94 | Apache License 2.0 | © contributors | mlx-gen dependency |
| huggingface_hub 1.33.0 | Apache License 2.0 | © Hugging Face | Model download CLI (`hf download`) |

## Bundled in this repository

| Component | Licence / terms | Copyright |
|---|---|---|
| ACES Studio Config (All Views) v3.0.0, ACES v2.0, OCIO v2.4 — `configs/studio-config-all-views-v3.0.0_aces-v2.0_ocio-v2.4.ocio` | Distributed by the Academy of Motion Picture Arts and Sciences as part of the Academy Color Encoding System; bundled unmodified | © Academy of Motion Picture Arts and Sciences |

## Notes

- The full text of each licence is available from the component's official
  repository or package page (PyPI / Hugging Face / GitHub).
- Versions shown are the validated dependency set recorded in
  `engine/requirements.txt`.
- This project is not affiliated with, or endorsed by, Adobe, Black Forest Labs,
  The Foundry, Apple, or the Academy of Motion Picture Arts and Sciences.