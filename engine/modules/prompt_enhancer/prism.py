"""Ternary GGUF models (Ternary Bonsai and the like), run by PrismML's own llama.cpp.

Their weight formats (PQ2_0, PTQ1_0, Q2_0) need the ternary kernels and Hadamard activation transforms of PrismML's fork, which the
llama-cpp-python wheels do not carry. So for these files FunUI builds the fork's `llama-server` once (git, cmake, and the CUDA toolkit
for a graphics card), starts it itself on a free local port, and talks to it over HTTP. Any other GGUF keeps the in-process path.

The server is a child of the backend: it ends when the backend exits, restarts or is stopped (`stop_all`, called before every
restart), and when the model is unloaded. A backend that is killed outright (SIGKILL, a crash) cannot stop it, so every server
is written to a small list (`PIDFILE`) and the next start of the backend ends the ones whose owner is gone (`reap`).
"""

import atexit
import base64
import codecs
import http.client
import json
import os
import re
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request

from . import gguf
from .gguf import Backend

REPO = "https://github.com/PrismML-Eng/llama.cpp"
BRANCH = "prism"
#: File names of the formats the fork reads (and the family's own names): matched on the name, since the formats are not in the wheels to ask.
NAMES = re.compile(r"pq2_0|ptq1_0|tq1_0|tq2_0|(?<![a-z0-9])q2_0(?![a-z0-9])", re.IGNORECASE)
FAMILY = re.compile(r"ternary|bonsai", re.IGNORECASE)                  # a family name routes a file whose name gives no format, unless the name gives an ordinary one
ORDINARY = re.compile(r"(?<![a-z0-9])(i?q[1-8]_[a-z0-9_]+|f16|f32|bf16)(?![a-z0-9])", re.IGNORECASE)
def clean_text(text: str) -> str:
    """The prompt as the server can read it: no NUL, no half of a surrogate pair (a cut emoji), which the server fails to tokenize."""
    return str(text).replace("\x00", "").encode("utf-8", "replace").decode("utf-8", "replace")


def balance_markers(text: str, pictures: list, marker: str):
    """A multimodal prompt needs exactly as many markers as pictures. Extra markers (a marker left in an earlier turn) are taken out,
    oldest first; pictures with no marker to stand at are left out. -> (text, pictures)."""
    have = text.count(marker)
    if have > len(pictures):
        text = text.replace(marker, "", have - len(pictures))
    elif have < len(pictures):
        pictures = pictures[:have]
    return text, pictures


MARKER = "<__media__>"             # what llama-server's multimodal prompts mark a picture with

_RUNNING = []                      # the servers this process started
PIDFILE = os.path.join(tempfile.gettempdir(), "funui-llama-servers.json")   # [{"pid", "owner"}]: every server some backend started and has not ended
_LOCK = threading.RLock()          # the same thread may come back in: a server that is garbage collected while the list is written takes itself off it


def _owners():
    try:
        with open(PIDFILE, "r", encoding="utf-8") as f:
            rows = json.load(f)
        return [r for r in rows if isinstance(r, dict) and isinstance(r.get("pid"), int) and isinstance(r.get("owner"), int)]
    except (OSError, ValueError):
        return []


def _save(rows):
    try:
        part = f"{PIDFILE}.{os.getpid()}"
        with open(part, "w", encoding="utf-8") as f:      # beside it and renamed: whoever reads meanwhile gets a whole list
            f.write(json.dumps(rows))
        os.replace(part, PIDFILE)
    except OSError:
        pass                       # the list is a safety net: a server still runs without it


def _remember(pid):
    with _LOCK:
        _save([r for r in _owners() if r["pid"] != pid] + [{"pid": pid, "owner": os.getpid()}])


def _forget(pid):
    with _LOCK:
        _save([r for r in _owners() if r["pid"] != pid])


def _alive(pid) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _is_server(pid) -> bool:
    """The process under this pid is a llama-server (a recycled pid belongs to something else, and is left alone)."""
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return b"llama-server" in f.read()
    except OSError:
        pass
    try:
        import psutil
        return "llama-server" in " ".join(psutil.Process(pid).cmdline())
    except Exception:              # noqa: BLE001 -- no way to check: do not kill what cannot be named
        return False


def _end(pid, wait=5.0):
    try:
        os.kill(pid, 15)
    except OSError:
        return
    end = time.time() + wait
    while time.time() < end and _alive(pid):
        time.sleep(0.1)
    if _alive(pid):
        try:
            os.kill(pid, 9)
        except OSError:
            pass


def _strays():
    """Pids of llama-servers started the way FunUI starts them whose parent is gone (re-parented to init). Linux only."""
    found = []
    try:
        names = os.listdir("/proc")
    except OSError:
        return found
    for name in names:
        if not name.isdigit() or int(name) == os.getpid():
            continue
        try:
            with open(f"/proc/{name}/cmdline", "rb") as f:
                argv = f.read().split(b"\0")
            with open(f"/proc/{name}/stat", "r", encoding="utf-8", errors="replace") as f:
                ppid = int(f.read().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            continue
        if argv and b"llama-server" in argv[0] and b"--no-webui" in argv and b"--jinja" in argv and b"-np" in argv and ppid == 1:
            found.append(int(name))
    return found


def reap(say=lambda text: None) -> int:
    """End the servers an earlier backend left behind (killed, crashed, or replaced in place by a restart). -> how many.
    A backend that is replaced in place keeps its pid, so a listed server this process does not hold is a leftover too."""
    mine = {p.pid for p in _RUNNING}
    gone = 0
    for row in _owners():
        pid, owner = row["pid"], row["owner"]
        if pid in mine:
            continue
        if owner != os.getpid() and _alive(owner):
            continue                                       # another backend on this machine still owns it
        if _alive(pid) and _is_server(pid):
            _end(pid)
            gone += 1
        _forget(pid)
    for pid in _strays():                                  # ones that were never listed (started before the list existed)
        if pid not in mine:
            _end(pid)
            gone += 1
    if gone:
        say(f"ended {gone} enhancer server{'s' if gone != 1 else ''} left behind by an earlier backend")
    return gone


def wants_prism(path) -> bool:
    name = os.path.basename(str(path))
    return bool(NAMES.search(name)) or bool(FAMILY.search(name) and not ORDINARY.search(name))


def home() -> str:
    from . import engine
    return os.path.join(engine.models_dir(), "prism_llama")


def server_exe(root=None) -> str:
    root = root or home()
    for sub in ("build/bin/llama-server", "build/bin/Release/llama-server.exe", "build/bin/llama-server.exe"):
        if os.path.isfile(os.path.join(root, sub)):
            return os.path.join(root, sub)
    return ""


def _run(args, say, what, cwd=None, env=None):
    """A command with its lines going to `say`, so a long build does not look stuck. -> (success, last line)."""
    proc = subprocess.Popen(args, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env={**os.environ, **(env or {})})
    last = ""
    for line in proc.stdout:
        line = line.strip()
        if line:
            last = line
            say(f"{what}: {line[:110]}")
    return proc.wait() == 0, last


def ensure_server(say=lambda text: None, cuda=False) -> str:
    """-> the path of the fork's llama-server, built here once. Raises with the reason when it cannot be."""
    root = home()
    found = server_exe(root)
    if found:
        return found
    gguf.require("PrismML's llama.cpp, fetched from GitHub and built on the backend (it takes a while, and may first install the CUDA toolkit with apt, a few GB)")
    for tool in ("git", "cmake"):
        if shutil.which(tool) is None:
            raise RuntimeError(f"{tool} is needed to build PrismML's llama.cpp for this model and was not found (apt install {tool})")
    env = {}
    flags = ["-DCMAKE_BUILD_TYPE=Release", "-DLLAMA_CURL=OFF"]
    if cuda:
        exe, version = gguf.nvcc_version()
        if not exe:
            say("engine: no CUDA toolkit (nvcc) was found, so PrismML's llama.cpp is built for the processor only (much slower)")
        else:
            gaps = gguf.toolkit_gaps(exe)
            if gaps and not (gguf.install_toolkit(version, gaps, say) and not gguf.toolkit_gaps(exe)):
                say(f"engine: the CUDA toolkit lacks {', '.join(n for n, _ in gaps)}: building for the processor only (much slower)")
            else:
                flags += ["-DGGML_CUDA=ON", "-DCMAKE_CUDA_COMPILER=" + exe]
                env = {"CUDACXX": exe, "PATH": os.path.dirname(exe) + os.pathsep + os.environ.get("PATH", "")}
    os.makedirs(os.path.dirname(root), exist_ok=True)
    if not os.path.isdir(os.path.join(root, ".git")) or not os.path.exists(os.path.join(root, "CMakeLists.txt")):       # no checkout, or one cut off half way
        shutil.rmtree(root, ignore_errors=True)
        say("engine: this model needs PrismML's llama.cpp: fetching it (once)")
        done, last = _run(["git", "clone", "--depth", "1", "--branch", BRANCH, REPO, root], say, "fetching llama.cpp")
        if not done:
            raise RuntimeError(f"PrismML's llama.cpp could not be fetched ({last[:200]})")
    say("engine: building PrismML's llama.cpp (llama-server): this takes a while, once")
    done, last = _run(["cmake", "-B", "build", *flags], say, "configuring llama.cpp", cwd=root, env=env)
    if not done:
        raise RuntimeError(f"PrismML's llama.cpp could not be configured ({last[:200]})")
    jobs = str(max(1, (os.cpu_count() or 2) - 1))
    done, last = _run(["cmake", "--build", "build", "--target", "llama-server", "-j", jobs], say, "building llama.cpp", cwd=root, env=env)
    found = server_exe(root)
    if not done or not found:
        raise RuntimeError(f"PrismML's llama.cpp could not be built ({last[:200]})")
    return found


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _get(port, path, timeout=5):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=timeout) as answer:
        return json.loads(answer.read().decode("utf-8") or "{}")


_HELP = {}


def speculation_args(exe, lookup) -> list:
    """The server's own n-gram guessing (the model's text is guessed from what is already in the prompt and checked in one pass), as start flags:
    [] when it is off or this build does not offer it. The flag names are read from the build's own --help (the draft length is spelled two ways)."""
    lookup = int(lookup or 0)
    if lookup <= 0:
        return []
    if exe not in _HELP:
        try:
            _HELP[exe] = subprocess.run([exe, "--help"], capture_output=True, text=True, timeout=30).stdout or ""
        except (OSError, subprocess.TimeoutExpired):
            _HELP[exe] = ""
    text = _HELP[exe]
    if "--spec-type" not in text:
        return []
    draft = "--spec-draft-n-max" if "--spec-draft-n-max" in text else "--draft-max"
    return ["--spec-type", "ngram-simple", "--spec-ngram-size-n", "3", "--spec-ngram-size-m", str(lookup), draft, str(lookup)]


def start(exe, path, projector, cuda, context, say, lookup=0):
    """-> (process, port) once the server answers: the model is loaded then. `lookup`: words the server may guess ahead (0 = off)."""
    port = _free_port()
    args = [exe, "-m", str(path), "--host", "127.0.0.1", "--port", str(port), "-c", str(int(context) or gguf.WORKING_WINDOW + gguf.ANSWER_HEADROOM),
            "--jinja", "--no-webui", "-np", "1", "-ngl", "99" if cuda else "0"]
    if projector:
        args += ["--mmproj", projector]
    args += speculation_args(exe, lookup)
    reap(say)                                              # a server an earlier backend left behind holds the card: end it before this one loads
    say(f"loading {os.path.basename(str(path))} in PrismML's llama.cpp")
    proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    _remember(proc.pid)
    tail = []

    def drain():
        for line in proc.stdout:
            tail.append(line.rstrip())
            del tail[:-40]
    threading.Thread(target=drain, daemon=True).start()
    began = time.time()
    try:
        while time.time() - began < 1800:
            if proc.poll() is not None:
                raise RuntimeError(f"PrismML's llama-server stopped while loading {os.path.basename(str(path))}: {' | '.join(tail[-6:])[:600]}")
            try:
                if _get(port, "/health", 3).get("status") in ("ok", None):
                    _RUNNING.append(proc)
                    return proc, port
            except (urllib.error.URLError, OSError, ValueError, http.client.HTTPException):
                pass
            time.sleep(1.0)
        raise RuntimeError("PrismML's llama-server did not finish loading in 30 minutes")
    except BaseException:                                  # a start that fails leaves no server holding the port and the card
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(10)
            except subprocess.TimeoutExpired:
                proc.kill()
        _forget(proc.pid)
        raise


def stop_all():
    """End every server this process started and wait for the card's memory to come back. Called before a restart, which replaces the
    process without running atexit, and before any exit that skips it."""
    procs = list(_RUNNING)
    for proc in procs:
        if proc.poll() is None:
            proc.terminate()
    for proc in procs:
        try:
            proc.wait(8)
        except subprocess.TimeoutExpired:
            proc.kill()
        _forget(proc.pid)
        if proc in _RUNNING:
            _RUNNING.remove(proc)


atexit.register(stop_all)


class ServerBackend(Backend):
    """A model held by the fork's llama-server. The engine uses it like the in-process one: the same chat template, pictures and streaming."""

    funui_precision = "llama.cpp (Prism)"
    funui_lookup = True                    # text_stream takes `lookup`: the server is started with the guessing flags

    def __init__(self, proc, port, path, projector=""):
        self.proc, self.port, self.path = proc, port, str(path)
        self.spec, self.launch, self.spec_refused = 0, None, False
        props = _get(port, "/props", 30)
        self.chat_template = props.get("chat_template", "") or ""
        self.name = os.path.basename(self.path)
        self.device = "gguf"
        self.lock = threading.Lock()
        self.projector, self.handler, self.llm = projector, None, None
        self._bos, self._eos = props.get("bos_token", "") or "", props.get("eos_token", "") or ""
        self._marker = props.get("media_marker") or MARKER
        self.window = int(((props.get("default_generation_settings") or {}).get("n_ctx")) or 0)

    @property
    def bos(self) -> str:
        return self._bos

    @property
    def eos(self) -> str:
        return self._eos

    def marker(self) -> str:
        return self._marker

    def can_trim(self) -> bool:
        return True                    # the server keeps its own cache of the start of the prompt

    def set_lookup(self, lookup, say=None) -> None:
        """The server takes its guessing flags at start: another number than the one it runs with means a restart of the server (the file is in
        the page cache, so it is quick). A build that refuses the flags is started plain once, and Guess ahead is then said not to work."""
        lookup = max(0, int(lookup or 0))
        if self.launch is None or lookup == self.spec or (self.spec_refused and lookup):
            return
        exe, projector, cuda, context = self.launch
        say = say or (lambda _t: None)
        if lookup and not speculation_args(exe, lookup):
            self.spec_refused = True
            say("Guess ahead is not offered by this llama.cpp build: it runs without")
            return
        say(f"restarting the enhancer server for Guess ahead {lookup}" if lookup else "restarting the enhancer server without Guess ahead")
        old = self.proc
        if old.poll() is None:
            old.terminate()
            try:
                old.wait(10)
            except subprocess.TimeoutExpired:
                old.kill()
        if old in _RUNNING:
            _RUNNING.remove(old)
        _forget(old.pid)
        try:
            self.proc, self.port = start(exe, self.path, projector, cuda, context, say, lookup)
            self.spec = lookup
            self._reread()
        except RuntimeError as exc:
            say(f"the server did not start with Guess ahead ({str(exc)[:200]}): it runs without")
            self.spec_refused = True
            self.proc, self.port = start(exe, self.path, projector, cuda, context, say, 0)
            self.spec = 0
            self._reread()

    def _reread(self) -> None:
        """A new server answers for itself: its own special tokens and marker, and none of the old one's token ids."""
        self.__dict__.pop("_ids", None)
        try:
            props = _get(self.port, "/props", 30)
        except Exception:              # noqa: BLE001 -- the old values stay when it cannot be read
            return
        self._bos, self._eos = props.get("bos_token", "") or self._bos, props.get("eos_token", "") or self._eos
        self._marker = props.get("media_marker") or self._marker

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if self.proc in _RUNNING:
            _RUNNING.remove(self.proc)
        _forget(self.proc.pid)

    def __del__(self):
        try:
            self.close()
        except Exception:              # noqa: BLE001 -- at exit the pieces may be gone already
            pass

    def _gone(self, exc) -> str:
        """What to tell the person when the server cannot be reached: it is gone for good, so the model has to be loaded again."""
        code = self.proc.poll()
        state = f"stopped (exit code {code})" if code is not None else "does not answer"
        return f"PrismML's llama-server {state} ({exc}), so {self.name} cannot write. Load the model again (Enhance > Load)."

    can_forbid = True

    def token_ids(self, piece):
        """The token id of a special marker such as `<think>`, or None when it is not one single token (a banned fragment would ban ordinary text)."""
        cache = self.__dict__.setdefault("_ids", {})
        if piece not in cache:
            try:
                request = urllib.request.Request(f"http://127.0.0.1:{self.port}/tokenize", data=json.dumps({"content": piece, "parse_special": True}).encode("utf-8"),
                                                 headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(request, timeout=30) as answer:
                    ids = json.loads(answer.read().decode("utf-8") or "{}").get("tokens") or []
                cache[piece] = int(ids[0]) if len(ids) == 1 else None
            except (urllib.error.URLError, OSError, ValueError, TypeError, http.client.HTTPException):
                cache[piece] = None
        return cache[piece]

    def text_stream(self, text, *, max_new_tokens, temperature, top_p, top_k, min_p, repetition_penalty, presence_penalty, seed, greedy,
                    stops=(), cancel=None, stats=None, picture=None, forbid=(), lookup=0):
        """Yield the model's text as it forms. `forbid`: markers (a thought's opening) this answer must not start. `lookup`: words to guess ahead."""
        self.set_lookup(lookup, getattr(self, "say", None))
        text = clean_text(text)
        pictures = ([picture] if isinstance(picture, (bytes, bytearray)) else list(picture)) if picture else []
        text, pictures = balance_markers(text, pictures, self._marker)       # the server refuses a prompt whose markers and pictures differ in number
        prompt = {"prompt_string": text, "multimodal_data": [base64.b64encode(p).decode("ascii") for p in pictures]} if pictures else text
        body = {"prompt": prompt, "stream": True, "cache_prompt": True, "n_predict": int(max_new_tokens) if int(max_new_tokens) > 0 else -1,
                "temperature": 0.0 if greedy or float(temperature) <= 0 else float(temperature), "top_p": float(top_p), "top_k": int(top_k),
                "min_p": float(min_p), "repeat_penalty": float(repetition_penalty), "presence_penalty": float(presence_penalty),
                "stop": list(stops), "seed": int(seed) if seed else -1, "special": True}
        banned = [i for i in (self.token_ids(m) for m in forbid) if i is not None]
        if banned:
            body["logit_bias"] = [[i, False] for i in banned]            # false: never chosen
        request = urllib.request.Request(f"http://127.0.0.1:{self.port}/completion", data=json.dumps(body).encode("utf-8"),
                                         headers={"Content-Type": "application/json"})
        count = 0
        written = ""
        decoder = codecs.getincrementaldecoder("utf-8")("ignore")
        try:
            try:
                answer = urllib.request.urlopen(request, timeout=3600)
            except urllib.error.HTTPError as first:
                if not self.spec or self.launch is None:
                    raise
                # A build can refuse a prompt (often one with a picture) while it guesses ahead: once, the server restarts plain and the same request goes again.
                say = getattr(self, "say", None) or (lambda _t: None)
                say(f"the server refused the prompt with Guess ahead on ({first.read().decode('utf-8', 'ignore')[:120]}): trying again without it")
                self.spec_refused = True
                self.set_lookup(0, say)
                request = urllib.request.Request(f"http://127.0.0.1:{self.port}/completion", data=request.data, headers=request.headers)
                answer = urllib.request.urlopen(request, timeout=3600)
        except urllib.error.HTTPError as exc:
            raise ValueError(f"PrismML's llama-server refused the request: {exc.read().decode('utf-8', 'ignore')[:300]} "
                             f"(the prompt was {len(text)} characters with {len(pictures)} picture(s) and {text.count(self._marker)} marker(s))") from exc
        except (urllib.error.URLError, ConnectionError, OSError) as exc:
            raise RuntimeError(self._gone(exc)) from exc
        try:
            for raw in answer:
                if cancel is not None and cancel.is_set():
                    if stats is not None:
                        stats["why"] = "cancelled (stopped, or the page that asked went away)"
                    break
                line = raw.decode("utf-8", "ignore").strip()
                if not line.startswith("data:"):
                    continue
                chunk = json.loads(line[5:].strip() or "{}")
                if isinstance(chunk.get("error"), (dict, str)) and not chunk.get("content"):          # the server failed in the middle of the answer
                    err = chunk["error"].get("message", chunk["error"]) if isinstance(chunk["error"], dict) else chunk["error"]
                    raise RuntimeError(f"PrismML's llama-server stopped the answer: {str(err)[:300]}")
                piece = chunk.get("content", "")
                if piece:
                    count += 1
                    if stats is not None:
                        stats["steps"] = count
                        stats["last"] = time.time()
                        if count == 1:
                            stats["first"] = stats["last"]
                    written = (written + piece)[-5000:]
                    yield piece
                    if count % 24 == 0 and count >= 96 and gguf.looping(written):         # it only repeats itself now: end it instead of filling the window
                        if stats is not None:
                            stats["why"] = "it repeated the same text again and again, so it was stopped"
                        break
                if chunk.get("stop"):
                    if stats is not None:
                        stats["prompt"] = int(chunk.get("tokens_evaluated") or 0)
                        stats["cached"] = int(chunk.get("tokens_cached") or 0)
                        timings = chunk.get("timings") or {}
                        if timings.get("draft_n"):
                            stats["drafted"], stats["accepted"] = int(timings["draft_n"]), int(timings.get("draft_n_accepted") or 0)
                        if not count:
                            stats["why"] = "the model ended its turn at once"
                        elif chunk.get("truncated"):
                            stats["why"] = "the context window was full"
                        elif chunk.get("stop_type") == "limit":
                            stats["why"] = "the answer reached its length limit"
                    break
        except (ConnectionError, OSError, http.client.HTTPException) as exc:     # the server went away in the middle of the answer
            raise RuntimeError(self._gone(exc)) from exc
        finally:
            answer.close()                  # closing the connection also stops the server's work on it
        if stats is not None:
            stats["tokens"] = count


def load(path, *, cuda, context=0, say=lambda text: None):
    """-> a ServerBackend for a ternary .gguf file (a projector file beside it is given to the server too, so it can see pictures)."""
    exe = ensure_server(say, cuda)
    projector = gguf.find_projector(path)
    if cuda:
        gguf.make_room(path, projector, say)                        # as for any GGUF file: the backend's models make room, and a file that cannot fit is refused with the numbers
    proc, port = start(exe, path, projector, cuda, context, say)
    try:
        backend = ServerBackend(proc, port, path, projector)
        backend.launch, backend.say = (exe, projector, cuda, context), say
    except Exception:
        proc.terminate()
        _forget(proc.pid)
        raise
    say(f"engine: PrismML's llama.cpp loaded {os.path.basename(str(path))}" + (f" with {os.path.basename(projector)}" if projector else ""))
    return backend
