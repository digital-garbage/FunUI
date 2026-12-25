"""Starting FunUI's own process again in place, and nothing else.

Its own file because it is the one operation here that ends the process: every route that calls it has already finished answering,
and anything that imports it by accident should be obvious in the import list."""

from __future__ import annotations

import re
from pathlib import Path


def known_only(argv, package: str, root: Path | None = None) -> list:
    """`argv` for `python -m package` without the options the code on disk does not have. An update, a switch or a roll back can bring code
    from before an option existed: started with it, that code would only print its usage and end."""
    root = root or Path(__file__).resolve().parents[1]
    text = ""
    for name in (f"{package}/__main__.py", "core/log_policy.py"):
        try:
            text += (root / name).read_text(encoding="utf-8")
        except OSError:
            pass
    known = set(re.findall(r"""["'](--?[a-z][a-z-]*)["']""", text))
    if "--port" not in known:                    # not the shape this reads: change nothing
        return list(argv)
    out, dropped, skipping = [], [], False
    for arg in argv:
        if arg.startswith("-"):
            name = arg.split("=", 1)[0]
            skipping = not any(option.startswith(name) if name.startswith("--") else name.startswith(option) for option in known)      # argparse takes a shortened --name
            if skipping:
                dropped.append(name)
        if not skipping:
            out.append(arg)
    if dropped:
        print(f"[FunUI] This version does not know {', '.join(dropped)}: it starts without.", flush=True)
    return out


def restart() -> None:
    """Start this process again in place with the same command line (the open page reloads itself, so no second tab opens)."""
    import os
    import sys
    argv = sys.argv.copy()
    package = os.path.basename(os.path.dirname(argv[0])) if argv and argv[0].endswith("__main__.py") else ""
    if package:
        cmds = [sys.executable, "-m", package] + argv[1:]
    elif sys.platform.startswith("win32"):
        cmds = ['"' + sys.executable + '"', '"' + argv[0] + '"'] + argv[1:]
    else:
        cmds = [sys.executable] + argv
    print("\n[FunUI] Restarting...\n", flush=True)
    if "client" in " ".join(cmds[:3]) and "--no-browser" not in cmds:
        cmds.append("--no-browser")
    if package:
        cmds = cmds[:3] + known_only(cmds[3:], package)
    os.execv(sys.executable, cmds)
