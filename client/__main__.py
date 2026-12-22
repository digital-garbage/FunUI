"""FunUI client.

    python -m client [ui] [--port 8189]          the app; finds a backend on its own
    python -m client --remote [PORT]             the same, and other machines may open it with the link it prints
    python -m client local [--root <FunUI folder>]
    python -m client ssh root@box [-p 2222] [--server-port 8190]
    python -m client url "https://name.trycloudflare.com/fun/?key=..."
"""

from core import log_policy

import argparse
import sys
import time
from pathlib import Path

from . import launch
from .tunnel import Target


def main(argv=None):
    import os
    os.environ.setdefault("FUNUI_NO_V5_MODULES", "1")
    from core.update import default_requirements
    default_requirements("ui")                  # Update installs this process's own list, never the other's
    p = argparse.ArgumentParser(prog="funui")
    sub = p.add_subparsers(dest="mode")
    ui = sub.add_parser("ui")
    ui.add_argument("--port", type=int, default=8189)
    ui.add_argument("--state", default="~/.funui-client")
    ui.add_argument("--install-file", default="~/.funui/install.json")
    ui.add_argument("--no-browser", action="store_true")
    ui.add_argument("--remote", nargs="?", type=int, const=0, default=None, metavar="PORT",
                    help="let other machines open the app over https, and print the link for them (PORT: where to listen, else a port the rental forwards, or 8191)")
    ui.add_argument("--address", default="", help="the public address to print in that link, for example a tunnel name")
    lo = sub.add_parser("local")
    lo.add_argument("--root", default=str(Path(__file__).resolve().parent.parent))
    lo.add_argument("--port", type=int, default=0)
    sh = sub.add_parser("ssh")
    sh.add_argument("destination", help="user@host or a Host from ~/.ssh/config")
    sh.add_argument("-p", "--port", type=int, default=None)
    sh.add_argument("-i", "--identity", default="")
    sh.add_argument("--server-port", type=int, default=8190)
    sh.add_argument("--state", default="~/.funui-client", help="where the client keeps accepted host keys")
    ur = sub.add_parser("url")
    ur.add_argument("address")
    ur.add_argument("--key", default="", help="better: paste the printed link, so the key is not typed on its own")
    for parser in (ui, lo, sh, ur):
        log_policy.add_flag(parser)
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0].startswith("-") and argv[0] not in ("-h", "--help"):
        argv = ["ui", *argv]
    a = p.parse_args(argv)
    log_policy.xverbose = a.xverbose
    if a.mode == "ui":
        from . import web
        web.serve(a.port, Path(a.state).expanduser(), Path(a.install_file).expanduser(), not a.no_browser, a.remote, a.address)
        return 0
    if a.mode == "local":
        root = Path(a.root).expanduser()
        root.mkdir(parents=True, exist_ok=True)
        session = launch.local(root, a.port)
    elif a.mode == "ssh":
        user, _, host = a.destination.rpartition("@")

        def confirm(keys):
            print(f"FunUI has not connected to {host} before. Its host key fingerprints:")
            for k in keys:
                print(f"  {k.kind}  {k.fingerprint}")
            print("Compare them with what your provider shows for this machine.")
            return input("Trust this machine? Type yes to connect: ").strip().lower() == "yes"

        state = Path(a.state).expanduser()
        session = launch.ssh(Target(host, user, a.port, a.server_port, a.identity), state / "known_hosts", confirm)
    else:
        session = launch.url(a.address, a.key)
    health = session.conn.health() or {}
    print(f"Connected ({a.mode}) to FunUI server {health.get('backend_version', '?')} on {health.get('device', '?')}.",
          flush=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass
    finally:
        session.close()


if __name__ == "__main__":
    sys.exit(main())
