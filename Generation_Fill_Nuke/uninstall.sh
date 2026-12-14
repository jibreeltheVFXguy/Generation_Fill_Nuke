#!/usr/bin/env bash
#
# Generation Fill - clean removal.
#
#   ./uninstall.sh           remove the plugin hooks from ~/.nuke
#                            (keeps .venv/ and models/ so a reinstall is fast)
#   ./uninstall.sh --purge   also delete .venv/, models/, outputs/, work/
#
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NUKE_DIR="$HOME/.nuke"
TS="$(date +%Y%m%d_%H%M%S)"

if [ -f "$NUKE_DIR/menu.py" ] && grep -q "BEGIN GENERATION FILL INSTALLER BLOCK" "$NUKE_DIR/menu.py"; then
    cp "$NUKE_DIR/menu.py" "$NUKE_DIR/menu.py.bak_$TS"
    sed '/# BEGIN GENERATION FILL INSTALLER BLOCK/,/# END GENERATION FILL INSTALLER BLOCK/d' \
        "$NUKE_DIR/menu.py.bak_$TS" > "$NUKE_DIR/menu.py"
    echo "Removed the Generation Fill block from menu.py (backup: menu.py.bak_$TS)"
else
    echo "menu.py has no Generation Fill block - nothing to remove there"
fi

if [ -f "$NUKE_DIR/GenerationFill.py" ]; then
    rm "$NUKE_DIR/GenerationFill.py"
    echo "Removed $NUKE_DIR/GenerationFill.py"
fi
rm -f "$NUKE_DIR/GenerationFill-startup.log"

if [ "${1:-}" = "--purge" ]; then
    for d in .venv models outputs work; do
        if [ -e "$REPO/$d" ]; then
            rm -rf "$REPO/$d"
            echo "Deleted $REPO/$d"
        fi
    done
fi

echo "Done. Restart Nuke to finish."