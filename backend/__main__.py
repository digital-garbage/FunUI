"""Start the FunUI server.

    python -m backend --root ~/FunUI-data [--host 127.0.0.1] [--port 8190] [--comfy ~/ComfyUI] [--device auto]
"""

import argparse
import logging
import sys
from pathlib import Path

BACKEND_VERSION = "6.0.0-dev"


def build(root: Path, comfy=(), guess_comfy=True, device="auto", always_key=False):
    from .app import Server
    from .assets import Assets
    from .jobs import Queue
    from .model_files import Library
    from .runner import Runner
    root = Path(root).expanduser()
    state = root / "state"
    assets = Assets(root / "temp")
    library = Library(root / "models", state, comfy, guess_comfy)
    library.scan()
    runner = Runner(library, assets, device)
    queue = Queue(state, runner, BACKEND_VERSION, ready=lambda job: not runner.missing_assets(job.manifest))
    return Server(queue, runner, assets, library, state, BACKEND_VERSION, always_key=always_key)


def main(argv=None):
    p = argparse.ArgumentParser(prog="funui-server")
    p.add_argument("--root", default="~/FunUI-data")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8190)
    p.add_argument("--comfy", action="append", default=[], help="a ComfyUI folder whose models FunUI may use (read only)")
    p.add_argument("--no-comfy-search", action="store_true")
    p.add_argument("--device", default="auto")
    p.add_argument("--always-key", action="store_true", help="ask for the key even on this machine")
    p.add_argument("--address", default="", help="the public address to print in the link, for example a tunnel name")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    import threading
    from aiohttp import web
    server = build(Path(a.root), a.comfy, not a.no_comfy_search, a.device, a.always_key)
    stop = threading.Event()
    threading.Thread(target=server.library.hash_all, args=(stop,), daemon=True, name="funui-hash").start()
    server.queue.start()
    where = a.address or f"{a.host}:{a.port}"
    scheme = "https" if a.address else "http"
    print(f"FunUI server {BACKEND_VERSION} on {a.host}:{a.port}, device {server.runner.device}.", flush=True)
    for install in server.library.comfy:
        print(f"Using models from the ComfyUI folder {install} (read only).", flush=True)
    print(f"Open from another computer with: {scheme}://{where}/fun/?key={server.key}", flush=True)
    try:
        web.run_app(server.app(), host=a.host, port=a.port, print=None)
    finally:
        stop.set()
        server.queue.stop()


if __name__ == "__main__":
    sys.exit(main())
