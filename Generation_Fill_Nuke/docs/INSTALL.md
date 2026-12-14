# Installation

Everything runs locally on your Apple Silicon Mac. Nothing is uploaded; the only network use is the one-time download of the engine (pip) and the model (Hugging Face).

## 1. Prerequisites

- **Apple Silicon Mac** (M1 or newer) — the engine uses Apple's MLX; it will not run on Intel Macs.
- **macOS** — developed on macOS 27.
- **32 GB+ unified memory recommended** (developed/validated on a Mac Studio M4 Max, 64 GB RAM).
- **~50 GB free disk (recommended)**.
- **Nuke** — developed on Nuke 17.0v1; the node uses only long-stable Nuke API, and the engine runs in a separate virtualenv, so other recent Nuke versions should work.
- **Python 3.10+** — `brew install python@3.13` or https://www.python.org/downloads (the macOS system Python may be too old).

## 2. One-shot install

```bash
cd Generation_Fill_Nuke     # wherever you cloned/unzipped it
./setup.sh
```

The script will:

1. Check platform + find Python ≥ 3.10
2. Create `.venv/` and install the pinned engine dependencies (`engine/requirements.txt`)
3. Download **FLUX.2 [klein] 4B** (`black-forest-labs/FLUX.2-klein-4B`, public — no login) into `models/flux2-klein-4B/` (resumable)
4. Install the Nuke plugin into `~/.nuke/` (backs up any existing `GenerationFill.py` / `menu.py` with a timestamp)

Re-running is safe — existing downloads are skipped and backups are timestamped.

## 3. What setup.sh does to Nuke (manual equivalent)

setup.sh writes `~/.nuke/GenerationFill.py` from `nuke/GenerationFill.py.template` (baking in your repo path) and appends the installer block to `~/.nuke/menu.py`. Manual equivalent:

```bash
REPO="$HOME/Generation_Fill_Nuke"        # <- your actual repo path
mkdir -p ~/.nuke
sed "s|__REPO__|$REPO|" "$REPO/nuke/GenerationFill.py.template" > ~/.nuke/GenerationFill.py

# Append the installer block to ~/.nuke/menu.py (create it if missing):
cat >> ~/.nuke/menu.py <<'EOF'
# BEGIN GENERATION FILL INSTALLER BLOCK
try:
    import nuke
    import os as _gf_os
    _gf_plugin_path = _gf_os.path.expanduser("~/.nuke")
    try:
        if _gf_plugin_path not in nuke.pluginPath():
            nuke.pluginAddPath(_gf_plugin_path)
    except Exception:
        nuke.pluginAddPath(_gf_plugin_path)
    import GenerationFill
    GenerationFill.install()
except Exception:
    import traceback
    _gf_error = traceback.format_exc()
    print("[Generation Fill] Startup import failed:\n" + _gf_error)
    try:
        with open(__import__('os').path.expanduser('~/.nuke/GenerationFill-startup.log'), 'a', encoding='utf-8') as _gf_log:
            _gf_log.write(_gf_error + '\n')
    except Exception:
        pass
# END GENERATION FILL INSTALLER BLOCK
EOF
```

> If `~/.nuke/menu.py` already exists, **append** — never overwrite. setup.sh detects the block and won't duplicate it.

## 4. Colour management (recommended)

The ACES pipeline is validated against the bundled **ACES Studio Config (All Views) v3.0.0 / ACES v2.0 / OCIO v2.4** (`configs/`). The engine always uses it internally. For Nuke's own colour management, point it at the same config when you launch Nuke:

```bash
export OCIO="$HOME/Generation_Fill_Nuke/configs/studio-config-all-views-v3.0.0_aces-v2.0_ocio-v2.4.ocio"
# then launch Nuke from this terminal, e.g.:
"/Applications/Nuke17.0v1/Nuke17.0v1.app/Contents/MacOS/Nuke17.0v1"
```

(Adjust the app path to your Nuke version.) Any OCIO config with ACES2065-1/ACEScg will usually work, but only the bundled config is fully validated — the node aborts with a clear message if a colour space it needs cannot be resolved.

## 5. Verify

1. Restart Nuke.
2. **Nodes menu → GenerationFill**.
3. Optional end-to-end check: open any plate, add a Roto, short prompt, **Generate** — the first run includes model load (~30–60 s extra).

If the node is missing from the menu, check `~/.nuke/GenerationFill-startup.log` for the import error.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `No Python >= 3.10 found` | `brew install python@3.13` (or python.org installer), re-run `./setup.sh` |
| pip can't find a wheel for a pinned version | setup.sh automatically retries with latest compatible versions; the pinned set is validated on Python 3.13 |
| Model download stalls / fails | Re-run `./setup.sh` — `hf download` resumes where it left off |
| Node not in Nodes menu | Check `~/.nuke/GenerationFill-startup.log`; confirm `~/.nuke/GenerationFill.py` exists and its `REPO_DIR` points at your clone |
| `Invalid LUT selected : ...` / colour space abort | Launch Nuke with `OCIO` pointed at `configs/studio-config-...ocio` (step 4) |
| Out of disk | ~50 GB free recommended; free space and re-run |
| First Generate very slow | The model loads from disk on each Generate; later runs benefit from the OS file cache. ~1 min/frame at 2048×1080 is normal on a Mac Studio M4 Max |

## Uninstall

```bash
./uninstall.sh          # removes plugin hooks from ~/.nuke (keeps model + venv)
./uninstall.sh --purge  # also deletes .venv/, models/, outputs/, work/
```