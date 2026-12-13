"""Starting FunUI's own process again in place, and nothing else.

Its own file because it is the one operation here that ends the process: every route that calls it has already finished answering,
and anything that imports it by accident should be obvious in the import list."""

from __future__ import annotations

def restart() -> None:
    """Start this process again in place with the same command line (the open page reloads itself, so no second tab opens)."""
    import os
    import sys
    argv = sys.argv.copy()
    if argv and argv[0].endswith("__main__.py"):
        cmds = [sys.executable, "-m", os.path.basename(os.path.dirname(argv[0]))] + argv[1:]
    elif sys.platform.startswith("win32"):
        cmds = ['"' + sys.executable + '"', '"' + argv[0] + '"'] + argv[1:]
    else:
        cmds = [sys.executable] + argv
    print("\n[FunUI] Restarting...\n", flush=True)
    if "client" in " ".join(cmds[:3]) and "--no-browser" not in cmds:
        cmds.append("--no-browser")
    os.execv(sys.executable, cmds)
