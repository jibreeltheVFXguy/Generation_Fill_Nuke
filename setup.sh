#!/usr/bin/env bash
#
# Generation Fill - one-shot setup for Apple Silicon Macs.
#
#   ./setup.sh
#
# Does, in order:
#   1. checks the platform (macOS + Apple Silicon) and finds Python >= 3.10
#   2. creates .venv and installs the validated engine dependencies
#   3. downloads FLUX.2 [klein] 4B from Hugging Face into models/flux2-klein-4B
#      (public repo, no login needed; resumable - safe to re-run)
#   4. installs the Nuke plugin into ~/.nuke (backs up anything it touches)
#
# Re-running is safe: existing downloads are skipped, backups are timestamped.

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NUKE_DIR="$HOME/.nuke"
MODEL_REPO="black-forest-labs/FLUX.2-klein-4B"
MODEL_DIR="$REPO/models/flux2-klein-4B"
REQ="$REPO/engine/requirements.txt"
TEMPLATE="$REPO/nuke/GenerationFill.py.template"

say() { printf '\n==> %s\n' "$*"; }
die() { printf '\nERROR: %s\n\n' "$*" >&2; exit 1; }

# ------------------------------------------------------------- 1. platform --
say "Checking platform"
[ "$(uname -s)" = "Darwin" ] || die "macOS only - this node drives Apple's MLX engine."
[ "$(uname -m)" = "arm64" ]  || die "Apple Silicon required - MLX does not run on Intel Macs."

if ! ls -d /Applications/Nuke* >/dev/null 2>&1; then
    say "WARNING: no Nuke app found in /Applications - the plugin will still install,"
    say "         but you need Nuke installed before the node can run."
fi

say "Looking for Python 3.10 or newer"
PY=""
for cand in python3 python3.13 python3.12 python3.11 python3.10; do
    if command -v "$cand" >/dev/null 2>&1 \
       && "$cand" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
        PY="$(command -v "$cand")"
        break
    fi
done
[ -n "$PY" ] || die "No Python >= 3.10 found.
Install one and re-run, e.g.:
    brew install python@3.13
or download the universal installer from https://www.python.org/downloads/"
say "Using $PY ($("$PY" -V 2>&1))"

# --------------------------------------------------------------- 2. venv ----
say "Creating the engine virtualenv (.venv)"
if [ -x "$REPO/.venv/bin/python" ]; then
    say ".venv already exists - reusing it"
else
    "$PY" -m venv "$REPO/.venv"
fi

say "Installing engine dependencies (downloads a few GB: mlx-gen, torch, ...)"
if ! "$REPO/.venv/bin/pip" install -r "$REQ"; then
    say "Pinned install failed - retrying with latest compatible versions"
    "$REPO/.venv/bin/pip" install mlx-gen numpy pillow OpenImageIO opencolorio \
        || die "dependency install failed - see the pip output above"
fi

# ------------------------------------------------------------- 3. model -----
say "Downloading FLUX.2 [klein] 4B from Hugging Face (resumable)"
say "Repo: https://huggingface.co/$MODEL_REPO  (public - no login needed)"
mkdir -p "$MODEL_DIR"
if "$REPO/.venv/bin/hf" download "$MODEL_REPO" --local-dir "$MODEL_DIR"; then
    :
elif "$REPO/.venv/bin/huggingface-cli" download "$MODEL_REPO" --local-dir "$MODEL_DIR"; then
    :
else
    die "model download failed - check your network and re-run ./setup.sh (it resumes)"
fi

# ------------------------------------------------------------ 4. plugin -----
say "Installing the Nuke plugin into $NUKE_DIR"
mkdir -p "$NUKE_DIR"
TS="$(date +%Y%m%d_%H%M%S)"

if [ -f "$NUKE_DIR/GenerationFill.py" ]; then
    cp "$NUKE_DIR/GenerationFill.py" "$NUKE_DIR/GenerationFill.py.bak_$TS"
    say "backed up existing GenerationFill.py -> GenerationFill.py.bak_$TS"
fi
[ -f "$TEMPLATE" ] || die "template missing: $TEMPLATE"
sed "s|__REPO__|$REPO|" "$TEMPLATE" > "$NUKE_DIR/GenerationFill.py"

if [ ! -f "$NUKE_DIR/menu.py" ]; then
    : > "$NUKE_DIR/menu.py"
    say "created $NUKE_DIR/menu.py"
fi
if grep -q "BEGIN GENERATION FILL INSTALLER BLOCK" "$NUKE_DIR/menu.py"; then
    say "menu.py already has the Generation Fill block - leaving it alone"
else
    cp "$NUKE_DIR/menu.py" "$NUKE_DIR/menu.py.bak_$TS"
    say "backed up menu.py -> menu.py.bak_$TS"
    cat >> "$NUKE_DIR/menu.py" <<'MENUEOF'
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
MENUEOF
fi

say "Done."
cat <<DONEEOF

Generation Fill is installed.

  1. Restart Nuke.
  2. Nodes menu -> GenerationFill.
  3. Connect a plate to input 0 and a Roto/RotoPaint mask to input 1,
     type a prompt describing the target scene, press Generate.

Full guide:    docs/USAGE.md
Setup details: docs/INSTALL.md

Note: models/ and .venv/ live inside this repo and are excluded
from git by .gitignore - they are created here, never committed.
DONEEOF