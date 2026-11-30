#!/usr/bin/env bash
# FunUI installer for Linux and macOS.
#
#   bundle   the app and the backend on this machine
#   ui       the app only; it reaches a backend on another machine over SSH or a link
#   backend  the backend only, for a rental or a remote machine, reached over SSH
#
#   curl -fsSL https://raw.githubusercontent.com/digital-garbage/FunUI/main/install.sh | bash -s -- bundle
#
# Settings, all optional: FUNUI_DIR (where FunUI goes, default ~/FunUI), FUNUI_DATA (models, results,
# default ~/FunUI-data), FUNUI_BRANCH (default main), FUNUI_REPO, FUNUI_TORCH_INDEX (a PyTorch wheel
# index, to pick the build by hand), FUNUI_NO_START=1 (backend: do not start it at the end).
# Running it again updates the same install. Nothing outside these folders is changed, apart from
# two small launchers in ~/.local/bin.
set -euo pipefail

ROLE="${1:-bundle}"
case "$ROLE" in bundle|ui|backend) ;; *) echo "Say which install: bundle, ui or backend." >&2; exit 2 ;; esac

DIR="${FUNUI_DIR:-$HOME/FunUI}"
DATA="${FUNUI_DATA:-$HOME/FunUI-data}"
BRANCH="${FUNUI_BRANCH:-main}"
REPO="${FUNUI_REPO:-https://github.com/digital-garbage/FunUI.git}"
BIN="$HOME/.local/bin"
STATE="$HOME/.funui"

say() { printf '\033[1m%s\033[0m\n' "$*"; }
fail() { printf 'FunUI install stopped: %s\n' "$*" >&2; exit 1; }

# --- what this machine has --------------------------------------------------------------------------
command -v git >/dev/null || fail "git is not installed. Install git, then run this again."
PY=""
for cand in python3.13 python3.12 python3.11 python3.10 python3; do
  if command -v "$cand" >/dev/null && "$cand" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then
    PY="$(command -v "$cand")"; break
  fi
done
[ -n "$PY" ] || fail "FunUI needs Python 3.10 or newer. Install it, then run this again."
"$PY" -c 'import venv, ensurepip' 2>/dev/null || fail "Python's venv module is missing (on Debian or Ubuntu: apt install python3-venv)."
command -v ffmpeg >/dev/null || say "Note: ffmpeg is not installed. Videos need it: install ffmpeg (apt install ffmpeg, or brew install ffmpeg)."
[ "$ROLE" = ui ] || command -v ssh >/dev/null || true
[ "$ROLE" = backend ] || command -v ssh >/dev/null || say "Note: ssh is not installed. Reaching a backend on another machine over SSH needs it."

# --- the code ------------------------------------------------------------------------------------------
if [ -d "$DIR/.git" ]; then
  say "Updating FunUI in $DIR"
  git -C "$DIR" fetch --quiet origin "$BRANCH"
  git -C "$DIR" checkout --quiet "$BRANCH"
  git -C "$DIR" merge --quiet --ff-only "origin/$BRANCH" || fail "$DIR has changes of its own; FunUI left it as it is."
else
  [ -e "$DIR" ] && fail "$DIR exists and is not a FunUI folder. Move it, or set FUNUI_DIR to another place."
  say "Downloading FunUI into $DIR"
  git clone --quiet --branch "$BRANCH" "$REPO" "$DIR"
fi

# --- its own Python environment --------------------------------------------------------------------------
VENV="$DIR/.venv"
[ -x "$VENV/bin/python" ] || "$PY" -m venv "$VENV"
VPY="$VENV/bin/python"
"$VPY" -m pip install --quiet --upgrade pip

if [ "$ROLE" != ui ] && ! "$VPY" -c 'import torch' 2>/dev/null; then
  INDEX="${FUNUI_TORCH_INDEX:-}"
  if [ -z "$INDEX" ]; then
    if [ "$(uname -s)" = Darwin ]; then INDEX="";                                   # macOS: the default build has Metal
    elif command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1; then INDEX="https://download.pytorch.org/whl/cu128"
    else INDEX="https://download.pytorch.org/whl/cpu"; say "No NVIDIA GPU found: installing the CPU build of torch (slow generation)."
    fi
  fi
  say "Installing torch (a large download)"
  if [ -n "$INDEX" ]; then "$VPY" -m pip install --quiet torch --index-url "$INDEX"; else "$VPY" -m pip install --quiet torch; fi
fi

say "Installing what FunUI needs"
"$VPY" -m pip install --quiet -r "$DIR/requirements/$ROLE.txt"

# --- remember what this install is, so the app finds its backend and updates keep the right list ----------
mkdir -p "$STATE" "$DATA" "$BIN"
if [ "$ROLE" = ui ]; then BACKEND_PY=""; else BACKEND_PY="$VPY"; fi
"$VPY" - "$STATE/install.json" "$ROLE" "$DIR" "$DATA" "$BACKEND_PY" <<'PYEOF'
import json, sys
path, role, folder, data, backend_py = sys.argv[1:6]
info = {"role": role, "dir": folder, "root": data, "requirements": f"requirements/{role}.txt"}
if backend_py:
    info["backend_python"] = backend_py
with open(path, "w") as f:
    json.dump(info, f, indent=1)
PYEOF

# --- launchers ---------------------------------------------------------------------------------------------
if [ "$ROLE" != backend ]; then
  cat > "$BIN/funui" <<EOF
#!/usr/bin/env bash
cd "$DIR" && exec "$VPY" -m client "\$@"
EOF
  chmod +x "$BIN/funui"
fi
if [ "$ROLE" != ui ]; then
  cat > "$BIN/funui-backend" <<EOF
#!/usr/bin/env bash
cd "$DIR" && exec "$VPY" -m backend --root "$DATA" "\$@"
EOF
  chmod +x "$BIN/funui-backend"
fi
# The same launchers inside the FunUI folder, for anyone who looks there first.
[ "$ROLE" = backend ] || ln -sf "$BIN/funui" "$DIR/funui.sh"
[ "$ROLE" = ui ] || ln -sf "$BIN/funui-backend" "$DIR/funui-backend.sh"
# So typing `funui` works in a new terminal: ~/.local/bin goes on PATH in the shell's startup file, once.
case ":$PATH:" in
  *":$BIN:"*) ;;
  *)
    for rc in "$HOME/.bashrc" "$HOME/.zshrc"; do
      if [ -f "$rc" ] || [ "$(basename "${SHELL:-}")" = "$(basename "$rc" | sed 's/^\.//; s/rc$//')" ]; then
        grep -qs 'FunUI: launchers' "$rc" || printf '\n# FunUI: launchers\nexport PATH="$HOME/.local/bin:$PATH"\n' >> "$rc"
      fi
    done
    NEWTERM=1 ;;
esac

# --- done ----------------------------------------------------------------------------------------------------
echo
[ -n "${NEWTERM:-}" ] && say "Open a new terminal first (or use the full path) so the funui command is found."
case "$ROLE" in
  bundle)
    say "FunUI is installed. To start it, type in a terminal: funui   (or run $BIN/funui)"
    echo "It opens in your browser and starts its backend on its own. Models go in $DATA/models (ComfyUI's model folders are found too)." ;;
  ui)
    say "FunUI is installed. To start it, type in a terminal: funui   (or run $BIN/funui)"
    echo "It opens in your browser and finds a backend on its own; for one on another machine, use Settings > Backend." ;;
  backend)
    say "The FunUI backend is installed. Models go in $DATA/models (ComfyUI's model folders are found too)."
    if [ -z "${FUNUI_NO_START:-}" ]; then
      if curl -fsS -o /dev/null "http://127.0.0.1:8190/api/health" 2>/dev/null; then
        echo "A backend is already running on port 8190; restart it from the app (Settings > Updates) to use this version."
      else
        nohup "$BIN/funui-backend" >> "$DATA/backend.log" 2>&1 &
        echo "Started it in the background (log: $DATA/backend.log). It listens on this machine only, port 8190."
        echo "After a reboot, start it again by typing: funui-backend"
      fi
    else
      echo "To start it, type in a terminal: funui-backend   (or run $BIN/funui-backend)"
    fi
    echo "From your computer, open FunUI and connect in Settings > Backend with this machine's ssh address." ;;
esac
