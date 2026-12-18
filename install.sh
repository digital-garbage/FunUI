#!/usr/bin/env bash
# FunUI installer for Linux and macOS.
#
#   bundle   the app and the backend on this machine
#   ui       the app only; it reaches a backend on another machine over SSH or a link
#   backend  the backend only, for a rental or a remote machine, reached over SSH
#
#   curl -fsSL https://raw.githubusercontent.com/digital-garbage/FunUI/stable/install.sh | bash -s -- bundle
#
# Settings, all optional: FUNUI_DIR (where FunUI goes, default ~/FunUI), FUNUI_DATA (models, results,
# default: the FunUI folder itself), FUNUI_BRANCH (default stable), FUNUI_REPO, FUNUI_TORCH_INDEX (a PyTorch wheel
# index, to pick the build by hand), --run-after-installation (start the backend in this terminal after setup),
# --direct and --xverbose (startup options, when the installed build supports them),
# FUNUI_YES=1 (install missing git, Python, ffmpeg or ssh without asking).
# Running it again updates the same install. Nothing outside these folders is changed, apart from
# two small launchers in ~/.local/bin.
set -euo pipefail

ROLE=bundle
if [ "$#" -gt 0 ] && [[ "$1" != --* ]]; then ROLE="$1"; shift; fi
case "$ROLE" in bundle|ui|backend) ;; *) echo "Say which install: bundle, ui or backend." >&2; exit 2 ;; esac
RUN_AFTER_INSTALL=0
START_ARGS=()
while [ "$#" -gt 0 ]; do
  case "$1" in
    --run-after-installation) RUN_AFTER_INSTALL=1 ;;
    --direct)
      [ "$ROLE" != ui ] || { echo "--direct needs a backend install." >&2; exit 2; }
      START_ARGS+=("$1") ;;
    --xverbose) START_ARGS+=("$1") ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done
[ "$ROLE" != ui ] || [ "$RUN_AFTER_INSTALL" -eq 0 ] || { echo "--run-after-installation needs a backend install." >&2; exit 2; }

DIR="${FUNUI_DIR:-$HOME/FunUI}"
DATA="${FUNUI_DATA:-$DIR}"
BRANCH="${FUNUI_BRANCH:-stable}"
REPO="${FUNUI_REPO:-https://github.com/digital-garbage/FunUI.git}"
BIN="$HOME/.local/bin"
STATE="$HOME/.funui"

say() { printf '\033[1m%s\033[0m\n' "$*"; }
fail() { printf 'FunUI install stopped: %s\n' "$*" >&2; exit 1; }

# --- what this machine has, and what is missing ------------------------------------------------------
py_ok() { command -v "$1" >/dev/null && "$1" -c 'import sys, venv, ensurepip; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; }
find_python() {
  PY=""
  for cand in python3.13 python3.12 python3.11 python3.10 python3; do
    if py_ok "$cand"; then PY="$(command -v "$cand")"; return 0; fi
  done
  return 1
}

# The system's own package manager, and the package names it uses.
SUDO=""; [ "$(id -u)" -eq 0 ] || SUDO="sudo"
PM=""
if [ "$(uname -s)" = Darwin ]; then command -v brew >/dev/null && PM=brew
elif command -v apt-get >/dev/null; then PM=apt
elif command -v dnf >/dev/null; then PM=dnf
elif command -v pacman >/dev/null; then PM=pacman
elif command -v zypper >/dev/null; then PM=zypper
fi
pkgs_for() {        # what to install for each missing thing, in this manager's names
  case "$PM:$1" in
    *:git) echo git ;;
    *:ffmpeg) echo ffmpeg ;;
    brew:python) echo python@3.12 ;;
    apt:python) echo python3 python3-venv ;;
    dnf:python) echo python3 ;;
    pacman:python) echo python ;;
    zypper:python) echo python3 ;;
    brew:ssh) echo "" ;;
    apt:ssh) echo openssh-client ;;
    pacman:ssh|dnf:ssh|zypper:ssh) echo openssh ;;
  esac
}

MISSING=()
command -v git >/dev/null || MISSING+=(git)
find_python || MISSING+=(python)
command -v ffmpeg >/dev/null || MISSING+=(ffmpeg)
[ "$ROLE" = backend ] || command -v ssh >/dev/null || MISSING+=(ssh)

if [ "${#MISSING[@]}" -gt 0 ]; then
  WANT=()
  for m in "${MISSING[@]}"; do for p in $(pkgs_for "$m"); do WANT+=("$p"); done; done
  if [ -z "$PM" ] || [ "${#WANT[@]}" -eq 0 ]; then
    if [ "$(uname -s)" = Darwin ] && [ -z "$PM" ]; then
      fail "missing: ${MISSING[*]}. Install Homebrew (https://brew.sh), then run this line again: FunUI installs the rest with it."
    fi
    fail "missing: ${MISSING[*]}, and this system's package manager is not one FunUI knows. Install them, then run this again."
  fi
  say "Missing: ${MISSING[*]}. FunUI can install them now with $PM: ${WANT[*]}"
  ANSWER=y
  if [ -z "${FUNUI_YES:-}" ] && [ -r /dev/tty ]; then
    printf 'Install them? [Y/n] ' > /dev/tty
    read -r ANSWER < /dev/tty || ANSWER=y
  fi
  case "${ANSWER:-y}" in [nN]*) fail "${MISSING[*]} not installed; FunUI needs them. Install them, then run this again." ;; esac
  case "$PM" in
    brew)   brew install "${WANT[@]}" ;;
    apt)    $SUDO apt-get update -qq && DEBIAN_FRONTEND=noninteractive $SUDO apt-get install -y -qq "${WANT[@]}" ;;
    dnf)    $SUDO dnf install -y -q "${WANT[@]}" ;;
    pacman) $SUDO pacman -S --needed --noconfirm "${WANT[@]}" ;;
    zypper) $SUDO zypper --non-interactive install "${WANT[@]}" ;;
  esac || fail "installing ${WANT[*]} with $PM did not work. Install them by hand, then run this again."
fi
command -v git >/dev/null || fail "git is still missing."
find_python || fail "FunUI needs Python 3.10 or newer with its venv module, and none was found."
command -v ffmpeg >/dev/null || say "Note: ffmpeg is still missing. Pictures work; videos need it."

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

[ -f "$DIR/requirements/$ROLE.txt" ] || fail "branch $BRANCH has no requirements/$ROLE.txt, so it is not a version with a $ROLE install. Set FUNUI_BRANCH to another branch (for the v6 test: FUNUI_BRANCH=milestone), or remove $DIR and run again."
say "Installing what FunUI needs"
"$VPY" -m pip install --quiet -r "$DIR/requirements/$ROLE.txt"

# --- remember what this install is, so the app finds its backend and updates keep the right list ----------
mkdir -p "$STATE" "$DATA" "$BIN"
[ "$ROLE" = ui ] || mkdir -p "$DIR/models/diffusion_models" "$DIR/models/text_encoders" "$DIR/models/vae" "$DIR/models/loras" "$DIR/models/upscale_models"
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

# Show the requested command only if this build accepts its startup flags.
START_FLAGS=""
if [ "${#START_ARGS[@]}" -gt 0 ]; then
  START_MODULE=backend
  if [ "$ROLE" = ui ]; then START_MODULE=client; fi
  if [ "$START_MODULE" = client ]; then
    START_HELP="$(cd "$DIR" && "$VPY" -m client ui --help)" || fail "could not check the UI's startup options."
  else
    START_HELP="$(cd "$DIR" && "$VPY" -m backend --help)" || fail "could not check the backend's startup options."
  fi
  for flag in "${START_ARGS[@]}"; do
    if ! grep -qF -- "$flag" <<< "$START_HELP"; then
      fail "$flag is unavailable on branch $BRANCH. Install a build that supports it with FUNUI_BRANCH, or run setup without this option."
    fi
    START_FLAGS="$START_FLAGS $flag"
  done
fi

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
    say "FunUI is installed. Start the backend in this terminal: $BIN/funui-backend$START_FLAGS"
    echo "Its logs stay visible here; press Ctrl+C to stop it. Then open another terminal and run: funui"
    echo "Models go in $DIR/models (ComfyUI's model folders are found too)."
    if [ "$RUN_AFTER_INSTALL" -eq 1 ]; then
      if curl -fsS -o /dev/null "http://127.0.0.1:8190/api/health" 2>/dev/null; then
        echo "A backend is already running on port 8190; no second backend was started."
      else
        say "Starting the backend in this terminal. Press Ctrl+C to stop it."
        exec "$BIN/funui-backend" ${START_ARGS[@]+"${START_ARGS[@]}"}
      fi
    fi ;;
  ui)
    say "FunUI is installed. To start it, type in a terminal: funui$START_FLAGS   (or run $BIN/funui$START_FLAGS)"
    echo "It opens in your browser and finds a backend on its own; for one on another machine, use Settings > Backend." ;;
  backend)
    say "The FunUI backend is installed. Models go in $DIR/models (ComfyUI's model folders are found too)."
    echo "Start it in this terminal with: $BIN/funui-backend$START_FLAGS"
    echo "Its logs stay visible here; press Ctrl+C to stop it."
    if [ "$RUN_AFTER_INSTALL" -eq 1 ]; then
      if curl -fsS -o /dev/null "http://127.0.0.1:8190/api/health" 2>/dev/null; then
        echo "A backend is already running on port 8190; no second backend was started. Restart it from the app (Settings > Updates) to use this version."
      else
        say "Starting the backend in this terminal. Press Ctrl+C to stop it."
        exec "$BIN/funui-backend" ${START_ARGS[@]+"${START_ARGS[@]}"}
      fi
    fi
    echo "From your computer, open FunUI and connect in Settings > Backend with this machine's ssh address." ;;
esac
