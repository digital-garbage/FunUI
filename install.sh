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
# default: the FunUI folder itself), FUNUI_BRANCH (default milestone in this copy), FUNUI_REPO, FUNUI_TORCH_INDEX (a PyTorch wheel
# index, to pick the build by hand), --run-after-installation (start the backend in this terminal after setup),
# --direct and --xverbose (startup options),
# FUNUI_YES=1 (install missing git, Python, ffmpeg or ssh without asking), FUNUI_UPGRADE=1 (on a re-run, also upgrade installed packages that are older than FunUI asks for).
# Running it again updates the same install. Outside these folders it only adds two small launchers in
# ~/.local/bin, a note of the install in ~/.funui/install.json, and a PATH line in the startup file of your shell.
set -euo pipefail

ROLE=bundle
if [ "$#" -gt 0 ] && [[ "$1" != --* ]]; then ROLE="$1"; shift; fi
case "$ROLE" in bundle|ui|backend) ;; *) echo "Say which install: bundle, ui or backend." >&2; exit 2 ;; esac
RUN_AFTER_INSTALL=0
START_ARGS=()
usage() { echo "Usage: install.sh [bundle|ui|backend] [--run-after-installation] [--direct] [--xverbose]" >&2; [ -z "${1:-}" ] || echo "$1" >&2; exit 2; }
while [ "$#" -gt 0 ]; do
  case "$1" in
    --run-after-installation) [ "$ROLE" != ui ] || usage "$1 needs a backend install."; RUN_AFTER_INSTALL=1 ;;
    --direct) [ "$ROLE" != ui ] || usage "$1 needs a backend install."; START_ARGS+=("$1") ;;
    --xverbose) START_ARGS+=("$1") ;;
    *) usage "Unknown option: $1" ;;
  esac
  shift
done
START_FLAGS="${START_ARGS[*]+ ${START_ARGS[*]}}"

DIR="${FUNUI_DIR:-$HOME/FunUI}"
while [ "$DIR" != / ] && [ "${DIR%/}" != "$DIR" ]; do DIR="${DIR%/}"; done
DATA="${FUNUI_DATA:-$DIR}"
case "$DIR" in /*) ;; *) DIR="$PWD/$DIR" ;; esac       # the launchers run from anywhere, so they need whole paths
case "$DATA" in /*) ;; *) DATA="$PWD/$DATA" ;; esac
BRANCH="${FUNUI_BRANCH:-milestone}"          # this copy of the script belongs to the milestone branch; stable has its own default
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

pm_install() {
  case "$PM" in
    brew)   brew install "$@" ;;
    apt)    $SUDO apt-get update -qq && DEBIAN_FRONTEND=noninteractive $SUDO apt-get install -y -qq "$@" ;;
    dnf)    $SUDO dnf install -y -q "$@" ;;
    pacman) $SUDO pacman -S --needed --noconfirm "$@" ;;
    zypper) $SUDO zypper --non-interactive install "$@" ;;
  esac
}

# ffmpeg alone never stops an install: pictures work without it, and not every system has a package for it.
if [ "${MISSING[*]:-}" = ffmpeg ] && [ -z "$PM" ]; then
  MISSING=()
fi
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
  if [ -z "${FUNUI_YES:-}" ] && ( : < /dev/tty ) 2>/dev/null; then
    printf 'Install them? [Y/n] ' > /dev/tty
    read -r ANSWER < /dev/tty || ANSWER=y
  fi
  case "${ANSWER:-y}" in [nN]*) [ "${MISSING[*]}" = ffmpeg ] || fail "${MISSING[*]} not installed; FunUI needs them. Install them, then run this again."; WANT=() ;; esac
  if [ "${#WANT[@]}" -gt 0 ] && ! pm_install "${WANT[@]}"; then
    REST=()
    for p in "${WANT[@]}"; do [ "$p" = ffmpeg ] || REST+=("$p"); done
    if [ "${#REST[@]}" -gt 0 ]; then
      { [ "${#REST[@]}" -lt "${#WANT[@]}" ] && pm_install "${REST[@]}"; } || fail "installing ${WANT[*]} with $PM did not work. Install them by hand, then run this again."
    fi
  fi
fi
command -v git >/dev/null || fail "git is still missing."
find_python || fail "FunUI needs Python 3.10 or newer with its venv module, and none was found."
command -v ffmpeg >/dev/null || say "Note: ffmpeg is missing. Pictures work; videos need it, so install it by hand when you can."

# An install that was put elsewhere stays there: only a folder named now moves it.
noted() { "$PY" -c 'import json, sys; print(json.load(open(sys.argv[1], encoding="utf-8")).get(sys.argv[2]) or "")' "$STATE/install.json" "$1" 2>/dev/null || true; }
if [ -z "${FUNUI_DIR:-}" ]; then
  WAS="$(noted dir)"
  if [ -n "$WAS" ] && [ "$WAS" != "$DIR" ] && [ ! -e "$DIR" ] && [ -d "$WAS/.git" ]; then
    [ -n "${FUNUI_DATA:-}" ] || DATA="$WAS"
    DIR="$WAS"
    say "Using the FunUI that is installed in $DIR. Set FUNUI_DIR to install another one."
  fi
fi
if [ -z "${FUNUI_DATA:-}" ] && [ "$(noted dir)" = "$DIR" ]; then
  WAS="$(noted root)"
  if [ -n "$WAS" ] && [ "$WAS" != "$DATA" ]; then
    [ -d "$WAS" ] || fail "Models and results of this install are in $WAS, and that folder is not there now. Connect its disk, or name a folder with FUNUI_DATA."
    DATA="$WAS"
    say "Models and results stay in $DATA. Set FUNUI_DATA to use another folder."
  fi
fi

# --- the code ------------------------------------------------------------------------------------------
others() { git -C "$DIR" ls-files --others | sort; }
# Brings the files of a branch. When that fails halfway (a full disk), what it wrote is taken back, so the code is never a mix of two versions.
move() {
  local target="$1" clean own; shift
  clean="$(git -C "$DIR" status --porcelain --untracked-files=no)"; own="$(others)"
  git -C "$DIR" "$@" && return 0
  if [ -z "$clean" ]; then
    comm -13 <(printf '%s\n' "$own") <(others) | comm -12 - <(git -C "$DIR" ls-tree -r --name-only "$target" | sort) | while IFS= read -r new; do rm -f "$DIR/$new"; done
    git -C "$DIR" checkout --quiet --force HEAD -- . || true
  fi
  return 1
}
PART="$DIR.download"               # the download is whole before it gets its real name
if [ -d "$DIR/.git" ] && [ ! -e "$DIR/.git/index" ] && [ ! -e "$DIR/.venv" ]; then
  OLD="$DIR.unfinished-$(date +%s)"               # a download that was cut off before any file was there
  mv "$DIR" "$OLD" && say "An unfinished download was moved to $OLD. It can be deleted."
fi
if [ -d "$DIR/.git" ]; then
  say "Updating FunUI in $DIR"
  git -C "$DIR" fetch --quiet origin "$BRANCH" || fail "The latest FunUI could not be fetched (no connection, or no branch $BRANCH). The installed copy is unchanged."
  CLASH="$(comm -12 <(git -C "$DIR" ls-files --others --ignored --exclude-standard | sort) <(git -C "$DIR" ls-tree -r --name-only "origin/$BRANCH" | sort))"
  [ -z "$CLASH" ] || fail "Files of your own in $DIR would be overwritten by the update: $(echo "$CLASH" | head -3 | tr '\n' ' '). Move them, then run this again."
  move "origin/$BRANCH" checkout --quiet "$BRANCH" || fail "$DIR could not be switched to branch $BRANCH (see above). The installed copy is unchanged."
  OWN="$(git -C "$DIR" status --porcelain --untracked-files=no)"
  git -C "$DIR" merge-base --is-ancestor HEAD "origin/$BRANCH" || OWN=commits
  move "origin/$BRANCH" merge --quiet --ff-only "origin/$BRANCH" || {
    [ -z "$OWN" ] || fail "$DIR is on branch $BRANCH but has changes of its own, so it was not updated to the latest version."
    fail "The update could not be written (see above; is the disk full?). The installed copy is unchanged."
  }
else
  [ -e "$DIR" ] && fail "$DIR exists and is not a FunUI folder. Move it, or set FUNUI_DIR to another place."
  say "Downloading FunUI into $DIR"
  rm -rf "$PART"
  git clone --quiet --branch "$BRANCH" "$REPO" "$PART" || fail "FunUI could not be downloaded (no connection, or no branch $BRANCH)."
  mv "$PART" "$DIR" || fail "The download could not be moved to $DIR. It is in $PART."
fi

# --- its own Python environment --------------------------------------------------------------------------
VENV="$DIR/.venv"
VPY="$VENV/bin/python"
has_pip() { [ -x "$VPY" ] && "$VPY" -m pip --version >/dev/null 2>&1; }
FIRST_RUN=1; has_pip && FIRST_RUN=""
has_pip || "$PY" -m venv "$VENV"             # also finishes one that an earlier run was cut off in; what is in it stays
has_pip || fail "The Python environment in $VENV has no working pip. Move that folder away, then run this again."
OLD_PIP="$("$VPY" -c 'import re, importlib.metadata as m; print("" if [int(x) for x in re.findall(r"\d+", m.version("pip"))[:2]] >= [24, 1] else "old")' 2>/dev/null || true)"
if [ -n "$FIRST_RUN" ] || [ -n "${FUNUI_UPGRADE:-}" ]; then "$VPY" -m pip install --quiet --upgrade pip
elif [ -n "$OLD_PIP" ]; then "$VPY" -m pip install --quiet --upgrade pip || say "Note: pip could not be brought up to date."; fi
# pip install with a line per package: "Package 3 of 41 (torch 2.9.0, 812 MB): 37% ready, 54.2 MB/s" (plain pip if the helper is missing)
pip_with_progress() {
  if [ -f "$DIR/tools/pip_progress.py" ]; then "$VPY" "$DIR/tools/pip_progress.py" "$@"; else "$VPY" -m pip install --quiet "$@"; fi
}

# The installed torch and what is built for it, as pip constraints: whatever comes later never replaces it.
installed_torch() { "$VPY" -m pip list --format=freeze --disable-pip-version-check 2>/dev/null | grep -E '^(torch|torchvision|torchaudio)==' || true; }

if [ "$ROLE" != ui ] && ! "$VPY" -c 'import torch' 2>/dev/null; then
  INDEX="${FUNUI_TORCH_INDEX:-}"
  if [ -z "$INDEX" ]; then
    if [ "$(uname -s)" = Darwin ]; then INDEX="";                                   # macOS: the default build has Metal
    elif command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1; then INDEX="https://download.pytorch.org/whl/cu128"
    else INDEX="https://download.pytorch.org/whl/cpu"; say "No NVIDIA GPU found: installing the CPU build of torch (slow generation)."
    fi
  fi
  say "Installing torch (a large download)"
  # torchvision comes along from the same place: one made for another torch does not load, or brings that other torch with it.
  if [ -n "$INDEX" ]; then pip_with_progress --index-url "$INDEX" torch torchvision; else pip_with_progress torch torchvision; fi
elif [ "$ROLE" != ui ] && ! "$VPY" -c 'import importlib.metadata as m; m.version("torchvision")' 2>/dev/null; then
  BUILD="$("$VPY" -c 'import importlib.metadata as m; print(m.version("torch").partition("+")[2])' 2>/dev/null || true)"
  if [ -n "$BUILD" ]; then
    HELD="$(mktemp)"; installed_torch > "$HELD"
    pip_with_progress --index-url "${FUNUI_TORCH_INDEX:-https://download.pytorch.org/whl/$BUILD}" -c "$HELD" torchvision || say "Note: no torchvision was found for the installed torch, so upscaling with a model may not work."
    rm -f "$HELD"
  fi
fi

[ -f "$DIR/requirements/$ROLE.txt" ] || fail "branch $BRANCH has no requirements/$ROLE.txt, so it is not a version with a $ROLE install. Set FUNUI_BRANCH to another branch and run this again."
say "Installing what FunUI needs"
if [ -n "$FIRST_RUN" ] || [ -n "${FUNUI_UPGRADE:-}" ]; then
  HELD="$(mktemp)"; installed_torch > "$HELD"
  pip_with_progress -c "$HELD" -r "$DIR/requirements/$ROLE.txt"
  rm -f "$HELD"
else
  # A re-run adds what is missing and leaves every installed package as it is. One that needs a newer version is named, not changed.
  KEEP="$(mktemp)"
  "$VPY" -m pip list --format=freeze --exclude-editable --disable-pip-version-check 2>/dev/null | grep -E '^[A-Za-z0-9_.-]+==' > "$KEEP" || true
  [ -s "$KEEP" ] || fail "The code is updated, but the installed packages could not be read, so none were added. Run this again."
  if ! pip_with_progress -c "$KEEP" -r "$DIR/requirements/$ROLE.txt"; then
    # One conflict stops the whole install: go line by line so the rest still arrives.
    req_lines() { local L; while IFS= read -r L; do case "$L" in ""|\#*) ;; "-r "*) req_lines "$DIR/requirements/${L#-r }" ;; -*) ;; *) echo "$L" ;; esac; done < "$1"; }
    NOT_DONE=""
    while IFS= read -r LINE; do
      pip_with_progress -c "$KEEP" "$LINE" >/dev/null 2>&1 || NOT_DONE="$NOT_DONE [$LINE]"
    done < <(req_lines "$DIR/requirements/$ROLE.txt")
    [ -z "$NOT_DONE" ] || say "Note: could not install, or older than FunUI now asks for and left as it is:$NOT_DONE. To upgrade installed packages, run the installer again with FUNUI_UPGRADE=1 set, for example: curl ... | FUNUI_UPGRADE=1 bash -s -- $ROLE"
  fi
  rm -f "$KEEP"
fi

# --- remember what this install is, so the app finds its backend and updates keep the right list ----------
mkdir -p "$STATE" "$DATA" "$BIN"
[ "$ROLE" = ui ] || mkdir -p "$DATA/models/checkpoints" "$DATA/models/diffusion_models" "$DATA/models/text_encoders" "$DATA/models/vae" "$DATA/models/loras" "$DATA/models/upscale_models"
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
    shell_name="$(basename "${SHELL:-}")"
    add_path() { grep -qs 'FunUI: launchers' "$1" || printf '\n# FunUI: launchers\nexport PATH="$HOME/.local/bin:$PATH"\n' >> "$1"; }
    for rc in "$HOME/.bashrc" "$HOME/.zshrc"; do
      if [ -f "$rc" ] || [ "$shell_name" = "$(basename "$rc" | sed 's/^\.//; s/rc$//')" ]; then add_path "$rc"; fi
    done
    if [ "$shell_name" = bash ]; then      # a login shell (every macOS terminal, an ssh session) reads only the first of these files
      login="$HOME/.bash_profile"
      for f in "$HOME/.bash_profile" "$HOME/.bash_login" "$HOME/.profile"; do if [ -f "$f" ]; then login="$f"; break; fi; done
      grep -qs 'bashrc' "$login" || add_path "$login"
    fi
    if [ "$shell_name" = fish ] || [ -d "$HOME/.config/fish" ]; then
      mkdir -p "$HOME/.config/fish/conf.d" && printf '# FunUI: launchers\ncontains $HOME/.local/bin $PATH; or set -gx PATH $HOME/.local/bin $PATH\n' > "$HOME/.config/fish/conf.d/funui.fish"
    fi
    NEWTERM=1 ;;
esac

# --- done ----------------------------------------------------------------------------------------------------
echo
[ -n "${NEWTERM:-}" ] && say "Open a new terminal first (or use the full path) so the funui command is found."
[ -z "${NOT_DONE:-}" ] || say "Not everything could be installed. See the note above for the packages that were left out."
case "$ROLE" in
  bundle)
    say "FunUI is installed. To start it, type in a terminal: funui   (or run $BIN/funui)"
    [ -z "$START_FLAGS" ] || echo "To start the backend by itself with your options: $BIN/funui-backend$START_FLAGS"
    echo "It opens in your browser and starts its backend on its own. Models go in $DATA/models."
    echo "To open it from another machine, start it with this instead, and open the link it prints:"
    printf '\n    %s --remote\n\n' "${NEWTERM:+$BIN/}funui" ;;
  ui)
    say "FunUI is installed. To start it, type in a terminal: funui$START_FLAGS   (or run $BIN/funui$START_FLAGS)"
    echo "It opens in your browser and finds a backend on its own; for one on another machine, use Settings > Backend." ;;
  backend)
    say "The FunUI backend is installed. Models go in $DATA/models."
    echo "To use it over ssh, start it with this, then connect in Settings > Backend of FunUI on your computer with this machine's ssh address:"
    printf '\n    %s\n\n' "${NEWTERM:+$BIN/}funui-backend$START_FLAGS"
    echo "To use it without ssh, start it with this and paste the link it prints there instead:"
    printf '\n    %s --remote\n\n' "${NEWTERM:+$BIN/}funui-backend" ;;
esac

if [ "$RUN_AFTER_INSTALL" = 1 ]; then
  if curl -fsS -o /dev/null "http://127.0.0.1:8190/api/health" 2>/dev/null; then
    echo "A backend is already running on port 8190; restart it from the app (Settings > Updates) to use this version."
  else
    say "Starting the backend in this terminal. Press Ctrl+C to stop it."
    exec "$BIN/funui-backend" ${START_ARGS[@]+"${START_ARGS[@]}"}
  fi
fi
