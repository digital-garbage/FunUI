"""Start the FunUI server.

    python -m backend --root <FunUI folder> [--host 127.0.0.1] [--port 8190] [--comfy ~/ComfyUI] [--device auto]
"""

from core import log_policy
from core.restart import known_only

import argparse
import logging
import os
import signal
import sys
import time
from pathlib import Path

BACKEND_VERSION = "6.0.0-dev"

# Memory the allocator holds but cannot hand out (fragments) went missing for a 2 GB request on a full card: let its segments grow instead.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def stop_children(reap=False) -> None:
    """End the enhancer's llama-server processes before this one exits or is replaced: a restart skips atexit, and an orphan holds
    ~12 GB of the card. `reap` also ends ones an earlier backend left behind (killed outright, crashed)."""
    try:
        from engine.modules.prompt_enhancer import prism
        prism.stop_all()
        if reap:
            prism.reap(lambda text: logging.info(text))
    except Exception as exc:                  # noqa: BLE001 -- never stand in the way of an exit
        logging.warning("could not stop the enhancer server: %s", exc)


def build(root: Path, comfy=(), guess_comfy=True, device="auto", always_key=False):
    from .app import STARTED_COMMIT, Server
    from .assets import Assets
    from .jobs import Queue
    from .model_files import Library
    from .runner import Runner
    root = Path(root).expanduser()
    state = root / "state"
    assets = Assets(root)
    installed = Path(__file__).resolve().parent.parent / "models"      # the models folder inside the FunUI folder
    library = Library(root / "models", state, comfy, guess_comfy, also=[installed])
    library.scan()
    from . import datadir
    os.environ["FUNUI_DATA"] = str(root / "state")
    os.environ["FUNUI_MODELS"] = str(root / "models")
    datadir.set_finder(lambda name: next((str(f.path) for f in library.files.values() if f.path.name == name), None))
    datadir.set_encoder_lister(lambda: sorted(f.path.name for f in library.files.values() if f.kind in ("text_encoder", "clip")))
    runner = Runner(library, assets, device)
    try:
        from engine.modules.prompt_enhancer import gguf
        gguf.FREE_CARD = runner.memory.free_for_outside
        from engine.modules.prompt_enhancer import engine as _enh
        runner.memory.add_killer(_enh.ENGINE.kill)
        runner.memory.add_yielder(_enh.ENGINE.yield_card)       # the enhancer's model gives the card back when a model needs room
    except ImportError:
        pass
    queue = Queue(state, runner, BACKEND_VERSION, ready=lambda job: not runner.missing_assets(job.manifest), code=STARTED_COMMIT, holds=assets.has)
    assets.drop_unfinished({sha for job in queue.jobs.values() for shas in (job.results or {}).values() if isinstance(shas, list) for sha in shas})
    return Server(queue, runner, assets, library, state, BACKEND_VERSION, always_key=always_key)


RESTART_CODE = 75          # a server started by the client exits with this to ask the client for a fresh start


def parent_alive(pid: int) -> bool:
    """Whether the process `pid` still runs. Never sends it a signal (on Windows os.kill would end it)."""
    if os.name == "nt":
        import ctypes
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, pid)        # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return True                                         # cannot tell: assume alive, never kill on a guess
            return code.value == 259                                # STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    if os.getppid() != pid:
        return False                                                # re-parented: our client is gone
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _watch_parent(pid: int) -> None:
    """A child dies with its parent: when the client that started this server is gone, the server goes too."""
    while True:
        time.sleep(1.0)
        if not parent_alive(pid):
            logging.info("The FunUI client that started this server is gone; stopping.")
            stop_children()
            os._exit(0)


def _serve(make_app, host: str, port: int) -> None:
    """Run the app; if the port is still held by the process this one replaced, wait for it a little.
    Each try gets a fresh app: one that failed to bind is tied to a dead loop and cannot be run again."""
    from aiohttp import web
    for attempt in range(40):
        try:
            web.run_app(make_app(), host=host, port=port, print=None, access_log=None, shutdown_timeout=2)
            return
        except OSError as exc:
            if exc.errno not in (98, 48, 10048):                    # address in use (Linux, macOS, Windows)
                raise
            if attempt == 39:
                raise SystemExit(f"Port {port} is in use: a FunUI backend may already be running here "
                                 f"(the installer starts one). Stop it, or start this one with --port.")
            time.sleep(0.5)


def control(a, argv) -> int:
    """The front door: listens where the server is meant to be reached, and runs the server (the worker) behind it."""
    from .supervisor import Supervisor, free_port
    root = Path(a.root).expanduser()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    port = free_port()
    args = ["--root", str(root), "--host", "127.0.0.1", "--device", a.device, "--public-port", str(a.port), "--public-host", a.host]
    if a.xverbose:
        args.append("--xverbose")
    for comfy in a.comfy:
        args += ["--comfy", comfy]
    if a.no_comfy_search:
        args.append("--no-comfy-search")
    if a.always_key:
        args.append("--always-key")
    if a.remote is not None:
        args += ["--remote"]                       # the worker opens nothing: it only words its greeting by it
    if a.address:
        args += ["--address", a.address]
    if a.direct:
        os.environ["FUNUI_DIRECT"] = "1"
    sup = Supervisor(root, a.host, a.port, args, a.parent_pid, worker_port=port, always_key=a.always_key, remote=a.remote, address=a.address)
    sup.worker_args = args
    if a.parent_pid:
        import threading

        def watch():
            while parent_alive(a.parent_pid):
                time.sleep(1.0)
            logging.info("The FunUI client that started this server is gone; stopping.")
            sup.exiting = True
            sup.kill()
            os._exit(0)
        threading.Thread(target=watch, daemon=True, name="funui-parent").start()
    _hold_port(a.host, a.port)
    _hold_folder(root / "state", a.port)
    sup.run()
    sup.kill()
    if sup.renew:
        logging.info("Starting again on the new code.")
        again = known_only(sys.argv[1:] if argv is None else argv, "backend")
        if os.name == "nt":
            if a.parent_pid:
                os._exit(RESTART_CODE)             # the client that started us starts a fresh one
            import subprocess
            subprocess.Popen([sys.executable, "-m", "backend", *again], cwd=os.getcwd())
            os._exit(0)
        os.execv(sys.executable, [sys.executable, "-m", "backend", *again])
    return 0


def _old_control(public_port: int) -> bool:
    """Whether the control process in front of this worker is from before it learned to restart itself whole."""
    import urllib.error
    import urllib.request
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{public_port}/api/control", timeout=3) as r:
            return r.status != 200
    except urllib.error.HTTPError:
        return True                                # the worker answered for it: the control process has no such page
    except (TimeoutError, OSError) as exc:
        # An older control process passes the question on to this worker, which is busy restarting and never answers.
        reason = getattr(exc, "reason", exc)
        return isinstance(reason, TimeoutError) or "timed out" in str(reason)


def _replace_control(pid: int) -> None:
    """Restart an older control process with its own command line, folder and environment: a small helper waits until it has
    gone, then starts it again on the code as it is now. Linux only (it reads /proc); a control process a client started is left
    to that client."""
    import signal
    import subprocess
    try:
        cmd = [x.decode() for x in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0") if x]
        cwd = os.readlink(f"/proc/{pid}/cwd")
        env = dict(x.decode(errors="replace").split("=", 1) for x in Path(f"/proc/{pid}/environ").read_bytes().split(b"\0") if b"=" in x)
    except OSError:
        return
    if not cmd or "--worker" in cmd or "--parent-pid" in cmd:
        return
    waiter = ("import os,sys,time\n"
              "pid=int(sys.argv[1])\n"
              "for _ in range(600):\n"
              "    if not os.path.exists(f'/proc/{pid}'): break\n"
              "    time.sleep(0.2)\n"
              "os.execvpe(sys.argv[2], sys.argv[2:], os.environ)\n")
    try:
        subprocess.Popen([sys.executable, "-c", waiter, str(pid), *cmd], cwd=cwd, env=env, start_new_session=True,
                         stdin=subprocess.DEVNULL)
        logging.info("Restarting the control process too (process %s).", pid)
        os.kill(pid, signal.SIGTERM)
    except OSError as exc:
        logging.warning("Could not restart the control process: %s", exc)


def _hold_port(host: str, port: int) -> None:
    """Waits a little while the port is still held by the process this one replaced."""
    import socket
    for attempt in range(40):
        with socket.socket() as s:
            if os.name != "nt":
                # As the server's own socket does (aiohttp sets it): without it, the connections the replaced process left in TIME_WAIT keep
                # the port "in use" for a minute, longer than this waits, and a backend that updated itself ended with this message.
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((host, port))
                return
            except OSError:
                if attempt == 39:
                    raise SystemExit(f"Port {port} is in use: a FunUI backend may already be running here (the installer starts one). "
                                     f"Stop it, or start this one with --port.")
        time.sleep(0.5)


def _hold_folder(state: Path, port: int) -> None:
    """One backend for one FunUI folder: a second one would start the waiting jobs of the first again and write over its files."""
    from shared import alone
    for attempt in range(40):                               # the one this replaces may still be leaving
        if alone.take(state, "backend", str(port)):
            return
        time.sleep(0.25)
    where = alone.note(state, "backend")
    raise SystemExit(f"A FunUI backend already runs on this folder ({state.parent}){f', on port {where}' if where else ''}. "
                     "Use that one or stop it first. A second backend needs its own folder: --root FOLDER.")


def _launcher() -> str:
    """The command that starts this server, as this terminal finds it: a new install is not on PATH until the next terminal."""
    import shutil
    full = Path.home() / ".local" / "bin" / "funui-backend"
    return "funui-backend" if shutil.which("funui-backend") or not full.exists() else str(full)


def main(argv=None):
    from core.update import default_requirements
    default_requirements("backend")                  # Update installs this process's own list, never the other's
    p = argparse.ArgumentParser(prog="funui-backend", formatter_class=argparse.RawDescriptionHelpFormatter,
                                description="Start the FunUI backend: the part that holds the models and generates. FunUI connects to it.", epilog="""\
examples:
  funui-backend                          for FunUI on this machine, or on another one over SSH
  funui-backend --remote                 for FunUI on another machine without SSH, by the link it prints
  funui-backend --address my.name.com    a tunnel or gateway with its own https stands in front""")
    p.add_argument("--root", default=str(Path(__file__).resolve().parent.parent), metavar="FOLDER", help="folder with models, results and settings (default: the FunUI folder)")
    p.add_argument("--port", type=int, default=8190, help="port to listen on (default: 8190); use another one when it is taken")
    p.add_argument("--host", default="127.0.0.1", metavar="ADDRESS",
                   help="address to listen on (default: 127.0.0.1, this machine only). Another one is not encrypted: put a gateway with https in front, or use --remote")
    p.add_argument("--remote", nargs="?", type=int, const=0, default=None, metavar="PORT",
                   help="let other machines use this backend over https, and print the link for them. PORT is where it listens; without it, a port the rental forwards, or 8191")
    p.add_argument("--address", default="", metavar="NAME",
                   help="the public name to print in the link. Without --remote it means that a tunnel or gateway brings https itself and passes on to --port")
    p.add_argument("--direct", action="store_true",
                   help="for connections over SSH: move files past SSH, encrypted, through a port the rental forwards, which is faster. It listens on every network interface")
    p.add_argument("--always-key", action="store_true", help="ask for the key on this machine too, for a machine that other people use")
    p.add_argument("--device", default="auto", help="what to generate on: auto, cuda, cuda:1 for the second card, or cpu (default: auto, the graphics card when there is one)")
    p.add_argument("--comfy", action="append", default=[], metavar="FOLDER", help="also use the models of this ComfyUI folder, read only; can be given more than once")
    p.add_argument("--no-comfy-search", action="store_true", help="do not look for ComfyUI folders with models on this machine")
    # Set by FunUI itself when it starts its own parts, so not shown.
    p.add_argument("--parent-pid", type=int, default=0, help=argparse.SUPPRESS)          # stop when this process is gone
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)              # run the server itself: the control process starts it this way
    p.add_argument("--public-port", type=int, default=0, help=argparse.SUPPRESS)         # where the control process listens, for what is printed
    p.add_argument("--public-host", default="", help=argparse.SUPPRESS)
    log_policy.add_flag(p)
    a = p.parse_args(argv)
    log_policy.xverbose = a.xverbose
    if not a.worker:
        return control(a, argv)
    from . import logfile
    logfile.install(a.root and Path(a.root).expanduser())
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    import threading
    from aiohttp import web
    server = build(Path(a.root), a.comfy, not a.no_comfy_search, a.device, a.always_key)
    stop_children(reap=True)                         # servers an earlier run left behind would hold the card before anything loads
    original = list(sys.argv[1:] if argv is None else argv)

    def restart():
        logging.info("Restarting.")
        stop_children()
        if a.parent_pid:
            if a.public_port and _old_control(a.public_port):
                _replace_control(a.parent_pid)    # an older control process would start only this worker again, on its old self
            os._exit(RESTART_CODE)                 # the control process (or the client) that started us starts a fresh server
        if os.name == "nt":                        # Windows has no exec: start the new one, then leave
            import subprocess
            subprocess.Popen([sys.executable, "-m", "backend", *original], cwd=os.getcwd())
            os._exit(0)
        os.execv(sys.executable, [sys.executable, "-m", "backend", *original])

    server.restart_fn = restart
    server.queue.on_stuck = server._do_restart       # a run that ignores Stop is ended by restarting the process
    if a.parent_pid:
        threading.Thread(target=_watch_parent, args=(a.parent_pid,), daemon=True, name="funui-parent").start()
    stop = threading.Event()
    threading.Thread(target=server.library.hash_all, args=(stop,), daemon=True, name="funui-hash").start()
    server.queue.start()
    for aid in server.install_wanted_addons():
        print(f"Installing the add-on {aid} in the background; the server restarts once when it is in.", flush=True)
    from shared import door
    host, port = a.public_host or a.host, a.public_port or a.port
    print(f"FunUI server {BACKEND_VERSION} on {host}:{port}, device {server.runner.device}.", flush=True)
    for install in server.library.comfy:
        print(f"Using models from the ComfyUI folder {install} (read only).", flush=True)
    key = door.shown(server.key, Path(a.root).expanduser() / "state")
    if a.remote is not None:
        print("FunUI on this computer finds it by itself.", flush=True)               # the control process printed the link for other machines
    elif a.address:
        print(f"To use it from another computer, open FunUI there and connect in Settings > Backend with this link: https://{a.address}/fun/?key={key}", flush=True)
    elif a.always_key:
        print(f"It asks for its key on this machine too. Connect in Settings > Backend of FunUI with this link: http://127.0.0.1:{port}/fun/?key={key}", flush=True)
    else:
        print("FunUI on this computer finds it by itself.", flush=True)
        print("To use it from another computer, open FunUI there and connect in Settings > Backend with this machine's SSH address.", flush=True)
        print(f"\nFor a link that works without SSH, stop this server (Ctrl+C) and start it with:\n\n    {_launcher()} --remote\n", flush=True)
    from core.leaving import hang_up_is_stop
    hang_up_is_stop()
    try:
        _serve(server.app, a.host, a.port)
    finally:
        stop.set()
        if server.trainer.busy():
            signal.signal(signal.SIGTERM, signal.SIG_IGN)          # the control process asks once more; it waits while a training is written down
            logging.info("Leaving: the LoRA training is paused first, so it can be carried on later.")
            server.trainer.set_aside()
        server.queue.stop()


if __name__ == "__main__":
    sys.exit(main())
