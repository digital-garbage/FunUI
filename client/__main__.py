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
    shape = argparse.RawDescriptionHelpFormatter
    p = argparse.ArgumentParser(prog="funui")
    sub = p.add_subparsers(dest="mode")
    # What `funui` does with no command, so `funui -h` shows this one.
    ui = sub.add_parser("ui", prog="funui", formatter_class=shape, description="Open FunUI in the browser. It finds a backend on its own: one running here, the one installed here, or the last remote one.", epilog="""\
examples:
  funui                          open FunUI on this computer
  funui --remote                 let other machines open it too, with the link it prints
  funui --remote 8443            the same, listening on port 8443
  funui --address my.name.com    a tunnel or gateway with its own https stands in front

to test a connection without the app (each has its own -h):
  funui local                    start the backend on this computer and hold it until Ctrl+C
  funui ssh root@host -p 22      connect to a backend over SSH and hold the connection
  funui url "https://..."        connect to a backend by the link it printed""")
    ui.add_argument("--port", type=int, default=8189, help="port of the app on this computer (default: 8189); use another one when it is taken")
    ui.add_argument("--no-browser", action="store_true", help="do not open a browser window at the start; open the printed address yourself")
    ui.add_argument("--remote", nargs="?", type=int, const=0, default=None, metavar="PORT",
                    help="let other machines open the app over https, and print the link for them. PORT is where it listens; without it, a port the rental forwards, or 8191")
    ui.add_argument("--address", default="", metavar="NAME",
                    help="the public name to print in the link. Without --remote it means that a tunnel or gateway brings https itself and passes on to --port")
    ui.add_argument("--state", default="~/.funui-client", metavar="FOLDER",
                    help="folder for what this app remembers: the last backend, accepted machines, the link's key, results (default: ~/.funui-client); a second FunUI needs its own")
    ui.add_argument("--install-file", default="~/.funui/install.json", metavar="FILE",
                    help="the note the installer left about the backend on this computer (default: ~/.funui/install.json)")
    lo = sub.add_parser("local", description="Start the backend on this computer without the app, say what it runs on, and hold it until Ctrl+C.")
    lo.add_argument("--root", default=str(Path(__file__).resolve().parent.parent), metavar="FOLDER", help="folder with the backend's models, results and settings (default: the FunUI folder)")
    lo.add_argument("--port", type=int, default=0, help="port for the backend (default: any free one)")
    sh = sub.add_parser("ssh", description="Connect to a backend on another machine over SSH without the app, say what it runs on, and hold the connection until Ctrl+C.")
    sh.add_argument("destination", help="user@host, or a Host from ~/.ssh/config")
    sh.add_argument("-p", "--port", type=int, default=None, help="the machine's SSH port (default: 22, or what ~/.ssh/config says)")
    sh.add_argument("-i", "--identity", default="", metavar="FILE", help="the SSH key file to use (default: your usual keys)")
    sh.add_argument("-J", "--jump", default="", metavar="HOST", help="a machine to go through first, as ssh -J takes it (default: none, or what ~/.ssh/config says)")
    sh.add_argument("--server-port", type=int, default=8190, metavar="PORT", help="port the backend listens on over there (default: 8190)")
    sh.add_argument("--state", default="~/.funui-client", metavar="FOLDER", help="folder that keeps the machines you accepted (default: ~/.funui-client)")
    ur = sub.add_parser("url", description="Connect to a backend by its link without the app, say what it runs on, and hold the connection until Ctrl+C.")
    ur.add_argument("address", help="the link the backend printed, in quotes")
    ur.add_argument("--key", default="", help="the key, when the link does not hold it; pasting the whole link is better, so the key is not typed on its own")
    for parser in (ui, lo, sh, ur):
        log_policy.add_flag(parser)
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0].startswith("-"):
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

        def confirm(keys, changed):
            print(f"{host} shows another key than last time. That is normal for a new rental at the same address; otherwise do not connect. Its fingerprints:"
                  if changed else f"FunUI has not connected to {host} before. Its host key fingerprints:")
            for k in keys:
                print(f"  {k.kind}  {k.fingerprint}")
            print("Compare them with what your provider shows for this machine.")
            return input("Trust this machine? Type yes to connect: ").strip().lower() == "yes"

        state = Path(a.state).expanduser()
        session = launch.ssh(Target(host, user, a.port, a.server_port, a.identity, a.jump), state / "known_hosts", confirm)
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
