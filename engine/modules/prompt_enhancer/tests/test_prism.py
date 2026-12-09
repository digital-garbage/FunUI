"""Ternary GGUF files go to PrismML's llama-server. The server here is a small stand-in speaking the same HTTP, so the plumbing
(start, wait for it, the template, streaming, stopping, closing) is what is tested, not the model."""

import json
import os
import stat
import sys
import textwrap

import pytest

from engine.modules.prompt_enhancer import prism  # noqa: F401 -- imported before any test patches gguf, which prism binds names from

FAKE = textwrap.dedent('''\
    #!{python}
    import json, sys
    from http.server import BaseHTTPRequestHandler, HTTPServer
    args = sys.argv[1:]
    port = int(args[args.index("--port") + 1])

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_GET(self):
            body = json.dumps({{"status": "ok"}} if self.path == "/health" else
                              {{"chat_template": "{{{{ messages[-1].content }}}}", "bos_token": "<s>", "eos_token": "</s>",
                               "default_generation_settings": {{"n_ctx": 4096}}}}).encode()
            self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        def do_POST(self):
            n = int(self.headers["Content-Length"]); req = json.loads(self.rfile.read(n))
            if self.path == "/completion" and "--spec-type" in args and isinstance(req["prompt"], dict):
                body = json.dumps({{"error": {{"code": 400, "message": "Failed to tokenize prompt"}}}}).encode()
                self.send_response(400); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body); return
            if self.path == "/tokenize":
                body = json.dumps({{"tokens": [7] if req.get("parse_special") else [1, 2, 3]}}).encode()
                self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body); return
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
            text = req["prompt"] if isinstance(req["prompt"], str) else req["prompt"]["prompt_string"]
            for word in (("bias" + json.dumps(req["logit_bias"]),) if "logit_bias" in req else ("one ", "two ", "three")):
                self.wfile.write(("data: " + json.dumps({{"content": word, "stop": False}}) + "\\n\\n").encode()); self.wfile.flush()
            self.wfile.write(("data: " + json.dumps({{"content": "", "stop": True, "tokens_evaluated": len(text), "stop_type": "eos"}}) + "\\n\\n").encode())

    HTTPServer(("127.0.0.1", port), H).serve_forever()
''')


@pytest.fixture
def fake_server(tmp_path, monkeypatch):
    from engine.modules.prompt_enhancer import prism
    exe = tmp_path / "llama-server"
    exe.write_text(FAKE.format(python=sys.executable))
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setattr(prism, "ensure_server", lambda say=None, cuda=False: str(exe))
    return prism


def test_only_the_ternary_formats_go_to_prism():
    from engine.modules.prompt_enhancer import prism
    assert prism.wants_prism("/m/Ternary-Bonsai-2-27B-Uncensored-Heretic-PTQ1_0.gguf") and prism.wants_prism("x-PQ2_0.gguf")
    assert not prism.wants_prism("/m/Qwen3-8B-Q4_K_M.gguf")


def test_a_ternary_file_is_loaded_through_the_server_and_streams(fake_server, tmp_path):
    from engine.modules.prompt_enhancer import gguf
    path = tmp_path / "Bonsai-PTQ1_0.gguf"
    path.write_bytes(b"GGUF")
    (tmp_path / "mmproj-Q8_0.gguf").write_bytes(b"GGUF")
    model = gguf.load(str(path), cuda=False, say=lambda t: None)
    try:
        assert model.gguf and model.bos == "<s>" and model.eos == "</s>" and model.projector.endswith("mmproj-Q8_0.gguf")
        assert model.render([{"role": "user", "content": "hello"}]).endswith("hello")
        stats = {}
        out = "".join(model.text_stream("write", max_new_tokens=10, temperature=0.7, top_p=0.9, top_k=20, min_p=0.0, repetition_penalty=1.0,
                                        presence_penalty=0.0, seed=1, greedy=False, stops=["<|im_end|>"], stats=stats))
        assert out == "one two three" and stats["steps"] == 3 and stats["prompt"] == len("write") and stats["tokens"] == 3
        out = "".join(model.text_stream("write", max_new_tokens=10, temperature=0, top_p=1, top_k=0, min_p=0, repetition_penalty=1,
                                        presence_penalty=0, seed=0, greedy=True, picture=b"png"))
        assert out == "one two three"
    finally:
        model.close()
    assert model.proc.poll() is not None


def test_a_cancelled_request_stops_reading(fake_server, tmp_path):
    import threading
    from engine.modules.prompt_enhancer import gguf
    path = tmp_path / "Bonsai-PQ2_0.gguf"
    path.write_bytes(b"GGUF")
    model = gguf.load(str(path), cuda=False, say=lambda t: None)
    try:
        cancel = threading.Event()
        cancel.set()
        stats = {}
        assert "".join(model.text_stream("x", max_new_tokens=5, temperature=1, top_p=1, top_k=0, min_p=0, repetition_penalty=1,
                                         presence_penalty=0, seed=0, greedy=False, cancel=cancel, stats=stats)) == ""
        assert "cancelled" in stats["why"]
    finally:
        model.close()


def test_a_server_that_dies_while_loading_says_why(tmp_path, monkeypatch):
    from engine.modules.prompt_enhancer import gguf, prism
    exe = tmp_path / "llama-server"
    exe.write_text(f"#!{sys.executable}\nprint('unknown tensor type 40')\nraise SystemExit(1)\n")
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setattr(prism, "ensure_server", lambda say=None, cuda=False: str(exe))
    path = tmp_path / "Bonsai-PTQ1_0.gguf"
    path.write_bytes(b"GGUF")
    with pytest.raises(RuntimeError, match="unknown tensor type 40"):
        gguf.load(str(path), cuda=False, say=lambda t: None)


def test_a_server_that_dies_while_serving_says_to_load_the_model_again(fake_server, tmp_path):
    from engine.modules.prompt_enhancer import gguf
    path = tmp_path / "Bonsai-PTQ1_0.gguf"
    path.write_bytes(b"GGUF")
    model = gguf.load(str(path), cuda=False, say=lambda t: None)
    kwargs = dict(max_new_tokens=10, temperature=0.7, top_p=0.9, top_k=20, min_p=0.0, repetition_penalty=1.0, presence_penalty=0.0, seed=1, greedy=False)
    try:
        assert "".join(model.text_stream("write", **kwargs)) == "one two three"
        model.proc.kill()
        model.proc.wait(10)
        with pytest.raises(RuntimeError, match="Load the model again"):
            "".join(model.text_stream("write", **kwargs))
    finally:
        model.close()


def test_a_ternary_file_gets_the_same_room_check_as_any_gguf_file_before_the_server_starts(fake_server, tmp_path, monkeypatch):
    from engine.modules.prompt_enhancer import gguf
    path = tmp_path / "Bonsai-PTQ1_0.gguf"
    path.write_bytes(b"GGUF")
    asked = []
    monkeypatch.setattr(gguf, "make_room", lambda p, projector, say: asked.append(str(p)))
    gguf.load(str(path), cuda=True, say=lambda t: None).close()
    assert asked == [str(path)]
    gguf.load(str(path), cuda=False, say=lambda t: None).close()
    assert asked == [str(path)]                                             # no card, nothing to make room on


def test_an_error_the_server_sends_in_the_middle_of_an_answer_is_raised_not_swallowed(fake_server, tmp_path):
    from engine.modules.prompt_enhancer import gguf
    path = tmp_path / "Bonsai-PTQ1_0.gguf"
    path.write_bytes(b"GGUF")
    model = gguf.load(str(path), cuda=False, say=lambda t: None)
    try:
        import io
        import urllib.request
        lines = [b'data: {"content": "The rain", "stop": false}\n', b'data: {"error": {"message": "out of memory"}}\n']
        real = urllib.request.urlopen
        urllib.request.urlopen = lambda *a, **k: io.BytesIO(b"".join(lines))
        try:
            with pytest.raises(RuntimeError, match="stopped the answer: out of memory"):
                "".join(model.text_stream("write", max_new_tokens=10, temperature=0.7, top_p=0.9, top_k=20, min_p=0.0, repetition_penalty=1.0, presence_penalty=0.0, seed=1, greedy=False))
        finally:
            urllib.request.urlopen = real
    finally:
        model.close()


def test_a_checkout_cut_off_half_way_is_fetched_again(tmp_path, monkeypatch):
    root = tmp_path / "llama"
    (root / ".git").mkdir(parents=True)
    monkeypatch.setattr(prism, "home", lambda: str(root))
    monkeypatch.setattr(prism.shutil, "which", lambda tool: "/usr/bin/" + tool)
    calls = []

    def run(args, say, what, cwd=None, env=None):
        calls.append(args[:2])
        return args[0] != "cmake", "stop"
    monkeypatch.setattr(prism, "_run", run)
    with pytest.raises(RuntimeError):
        prism.ensure_server()
    assert calls[0] == ["git", "clone"]



def test_a_stream_that_only_repeats_itself_is_stopped_and_said(tmp_path, monkeypatch):
    from engine.modules.prompt_enhancer import gguf, prism
    exe = tmp_path / "llama-server"
    exe.write_text(FAKE.format(python=sys.executable).replace('("one ", "two ", "three")', '("go the camera pans slowly. ",) * 400'))
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setattr(prism, "ensure_server", lambda say=None, cuda=False: str(exe))
    path = tmp_path / "Bonsai-PTQ1_0.gguf"
    path.write_bytes(b"GGUF")
    model = gguf.load(str(path), cuda=False, say=lambda t: None)
    try:
        stats = {}
        out = "".join(model.text_stream("write", max_new_tokens=0, temperature=0.7, top_p=0.9, top_k=20, min_p=0.0, repetition_penalty=1.0,
                                        presence_penalty=0.0, seed=1, greedy=False, stats=stats))
        assert len(out) < 400 * 28 and "repeated the same text" in stats["why"]
    finally:
        model.close()


def test_a_start_that_fails_leaves_no_server_running(tmp_path, monkeypatch):
    import http.client
    import sys
    from engine.modules.prompt_enhancer import prism
    script = tmp_path / "srv.py"
    script.write_text("import time\ntime.sleep(60)\n")
    started = []
    real = prism.subprocess.Popen

    def spy(args, **kw):
        p = real([sys.executable, str(script)], **kw)
        started.append(p)
        return p
    monkeypatch.setattr(prism.subprocess, "Popen", spy)

    def broken(port, path, timeout=3):
        raise RuntimeError("broken answer")
    monkeypatch.setattr(prism, "_get", broken)
    with pytest.raises(RuntimeError, match="broken answer"):
        prism.start("llama-server", tmp_path / "m.gguf", None, False, 0, lambda _m: None)
    assert started and started[0].poll() is not None, "the server that was started is gone"
    assert started[0] not in prism._RUNNING
    monkeypatch.setattr(prism, "_get", lambda *a, **k: (_ for _ in ()).throw(http.client.BadStatusLine("x")))
    real_sleep, calls = prism.time.sleep, []

    def sleep_once(seconds):
        if not calls:
            calls.append(1)
            raise RuntimeError("stop waiting")
        real_sleep(seconds)
    monkeypatch.setattr(prism.time, "sleep", sleep_once)
    with pytest.raises(RuntimeError, match="stop waiting"):
        prism.start("llama-server", tmp_path / "m.gguf", None, False, 0, lambda _m: None)
    assert started[1].poll() is not None


def test_a_forbidden_thought_opening_is_banned_by_its_token_id(fake_server, tmp_path):
    model = tmp_path / "Ternary-Bonsai-8B-Q2_0.gguf"
    model.write_bytes(b"GGUF")
    backend = fake_server.load(str(model), cuda=False)
    try:
        said = "".join(backend.text_stream("hi", max_new_tokens=8, temperature=0.7, top_p=1, top_k=0, min_p=0, repetition_penalty=1, presence_penalty=0,
                                           seed=1, greedy=False, forbid=["<think>"]))
        assert said == "bias[[7, false]]"                                  # the one token of the marker, never a fragment of it
        plain = "".join(backend.text_stream("hi", max_new_tokens=8, temperature=0.7, top_p=1, top_k=0, min_p=0, repetition_penalty=1, presence_penalty=0, seed=1, greedy=False))
        assert plain == "one two three"
    finally:
        backend.close()


REASONER = FAKE.replace(
    '        for word in (("bias" + json.dumps(req["logit_bias"]),) if "logit_bias" in req else ("one ", "two ", "three")):',
    '        reasoned = "Let me deconstruct the request. " in text\n'
    '        words = ("A fox runs.",) if reasoned else tuple(["Let me deconstruct the request. "] + ["Subject one, detail. "] * 1500)\n'
    '        for word in words:')


def test_a_model_that_reasons_in_its_answer_with_thinking_off_is_cut_off_and_answers(tmp_path, monkeypatch):
    """A closed empty thought in the prompt, and a model that ignores it: its text is treated as thinking, the thought is closed at the cap, the answer follows."""
    import stat
    from engine.modules.prompt_enhancer import engine as eng, prism as pm
    exe = tmp_path / "llama-server"
    exe.write_text(REASONER.format(python=sys.executable))
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setattr(pm, "ensure_server", lambda say=None, cuda=False: str(exe))
    model = tmp_path / "Ternary-Bonsai-8B-Q2_0.gguf"
    model.write_bytes(b"GGUF")
    backend = pm.load(str(model), cuda=False)
    backend.chat_template = ("{% for m in messages %}{{ m.content }}{% endfor %}"
                             "{% if add_generation_prompt %}<|im_start|>assistant\n{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{% else %}<think>\n{% endif %}{% endif %}")
    old = eng.ENGINE.model, eng.ENGINE.tok
    eng.ENGINE.model = eng.ENGINE.tok = backend
    try:
        events = list(eng.ENGINE._stream_gguf([{"role": "user", "content": "a fox"}], thinking=False, tools=None, max_new_tokens=0, temperature=0.7, top_p=1,
                                              top_k=0, min_p=0, repetition_penalty=1, presence_penalty=0, seed=1, greedy=False))
    finally:
        eng.ENGINE.model, eng.ENGINE.tok = old
        backend.close()
    thought = "".join(e["text"] for e in events if e["kind"] == "thinking")
    answer = "".join(e["text"] for e in events if e["kind"] == "answer")
    assert thought.startswith("Let me deconstruct") and answer.strip() == "A fox runs."
    assert len(thought) < 40000                               # cut at the cap, not after the 1500 lines it would have written


def test_guess_ahead_becomes_the_servers_own_flags_spelled_as_the_build_spells_them(monkeypatch):
    import subprocess
    from engine.modules.prompt_enhancer import prism
    prism._HELP.clear()
    helps = {"/old": "--draft-max N\n--spec-type TYPE", "/new": "--spec-draft-n-max N\n--spec-type TYPE", "/none": "--draft-max N"}
    monkeypatch.setattr(subprocess, "run", lambda cmd, **k: type("R", (), {"stdout": helps[cmd[0]]})())
    assert prism.speculation_args("/old", 0) == []
    old = prism.speculation_args("/old", 24)
    assert old[:2] == ["--spec-type", "ngram-simple"] and old[-2:] == ["--draft-max", "24"] and "--spec-ngram-size-m" in old
    assert prism.speculation_args("/new", 24)[-2:] == ["--spec-draft-n-max", "24"]
    assert prism.speculation_args("/none", 24) == []                        # a build with no n-gram guessing: nothing is passed


def test_a_server_gets_restarted_for_another_guess_ahead_number_and_a_refusing_build_runs_plain(fake_server, tmp_path, monkeypatch):
    from engine.modules.prompt_enhancer import prism
    started, said = [], []
    real = prism.start

    def spy(exe, path, projector, cuda, context, say, lookup=0):
        started.append(lookup)
        return real(exe, path, projector, cuda, context, say, 0)
    monkeypatch.setattr(prism, "start", spy)
    monkeypatch.setattr(prism, "speculation_args", lambda exe, lookup: ["--spec-type", "ngram-simple"] if lookup else [])
    model = tmp_path / "m.gguf"
    model.write_bytes(b"x")
    backend = prism.load(model, cuda=False, context=0, say=said.append)
    started.clear()                                                           # the first start is the load itself
    try:
        backend.set_lookup(0, said.append)
        assert started == []                                                  # same as now: no restart
        backend.set_lookup(24, said.append)
        assert started == [24] and backend.spec == 24 and any("Guess ahead 24" in s for s in said)
        backend.set_lookup(24, said.append)
        assert started == [24]
    finally:
        backend.close()


def test_the_in_process_model_gets_prompt_lookup_set_per_request_and_removed_at_zero(monkeypatch):
    import sys
    import types
    from engine.modules.prompt_enhancer import gguf
    made = []

    class Lookup:
        def __init__(self, max_ngram_size, num_pred_tokens):
            made.append(num_pred_tokens)
    fake = types.ModuleType("llama_cpp.llama_speculative")
    fake.LlamaPromptLookupDecoding = Lookup
    monkeypatch.setitem(sys.modules, "llama_cpp", types.ModuleType("llama_cpp"))
    monkeypatch.setitem(sys.modules, "llama_cpp.llama_speculative", fake)
    llm = types.SimpleNamespace(draft_model=None)
    gguf.Backend._guess(llm, 12)
    assert made == [12] and llm.draft_model.funui_lookup == 12
    gguf.Backend._guess(llm, 12)
    assert made == [12]                                                       # the same number: kept
    gguf.Backend._guess(llm, 0)
    assert llm.draft_model is None


def test_a_prompt_is_made_readable_for_the_server():
    from engine.modules.prompt_enhancer import prism
    assert prism.clean_text("a\x00b\ud83dc") == "ab?c"
    m = prism.MARKER
    assert prism.balance_markers(f"{m}\nold {m}\nnew", [b"1"], m) == (f"\nold {m}\nnew", [b"1"])        # the older turn's leftover marker goes
    assert prism.balance_markers(f"{m}\nask", [b"1", b"2"], m) == (f"{m}\nask", [b"1"])                    # a picture with no place in the text is left out
    assert prism.balance_markers("text", [b"1"], m) == ("text", [])
    assert prism.balance_markers(f"{m} x", [b"1"], m) == (f"{m} x", [b"1"])


def test_a_prompt_the_server_refuses_with_guess_ahead_on_goes_again_without_it(fake_server, tmp_path, monkeypatch):
    from engine.modules.prompt_enhancer import prism
    real, said = prism.start, []

    monkeypatch.setattr(prism, "speculation_args", lambda exe, lookup: ["--spec-type", "ngram-simple"] if lookup else [])
    model = tmp_path / "m.gguf"
    model.write_bytes(b"x")
    backend = prism.load(model, cuda=False, context=0, say=said.append)
    backend.say = said.append
    try:
        backend.set_lookup(24, said.append)
        assert backend.spec == 24
        calls = []
        orig = backend.set_lookup
        backend.set_lookup = lambda n, say=None: (calls.append(n), orig(n, say))[1]
        args = dict(max_new_tokens=8, temperature=0.5, top_p=1, top_k=40, min_p=0, repetition_penalty=1, presence_penalty=0, seed=1, greedy=False)
        out = "".join(backend.text_stream("hi <__media__>", picture=b"png", lookup=24, **args))
        assert out and backend.spec == 0 and backend.spec_refused and 0 in calls
        assert any("trying again without it" in t for t in said)
    finally:
        backend.close()
