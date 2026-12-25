"""Upscale and Interpolate on a clip: options are refused by name, the work runs as a job, the result is an asset."""
import shutil
import subprocess
import sys
import time
import types

import pytest
import torch

from backend import clip_tools
from backend.assets import Assets

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


class Lib:
    listing = named = staticmethod(lambda: [])


def clip(path, size="48x32"):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", f"testsrc=size={size}:rate=10:duration=1",
                    "-f", "lavfi", "-i", "sine=duration=1", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path)], check=True)
    return path.read_bytes()


def fake_nvvfx(monkeypatch):
    """A stand-in for NVIDIA's effect: the in-between frame is a blend, so the job's whole path can run without a card."""
    mode = types.SimpleNamespace(LOW=0, MEDIUM=1, HIGH=2)
    encoding = types.SimpleNamespace(RGB10A2=1)

    class Effect:
        Mode, ImageEncoding = mode, encoding

        def __init__(self, mode, **kw):
            self.frame_multiplier = 2

        def load(self):
            pass

        def run(self, last, cur, frame_index=1):
            a = frame_index / self.frame_multiplier
            return types.SimpleNamespace(image=last * (1 - a) + cur * a)
    mod = types.ModuleType("nvvfx")
    mod.VideoFrameGeneration = Effect
    monkeypatch.setitem(sys.modules, "nvvfx", mod)
    monkeypatch.setattr(clip_tools, "rtx_gap", lambda what: "")
    monkeypatch.setattr(clip_tools, "CARD", "cpu")


def tools(tmp_path):
    assets = Assets(tmp_path / "root")
    return Tools(assets), assets


def Tools(assets):
    return clip_tools.Tools(assets, Lib(), assets.temp / "tools", torch.device("cpu"))


def wait(t, job, limit=60):
    end = time.time() + limit
    while time.time() < end:
        got = t.get(job)
        if got["state"] not in ("queued", "running"):
            return got
        time.sleep(0.1)
    raise AssertionError("the job did not end")


def frames_of(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries", "stream=nb_read_frames,r_frame_rate,width,height",
                          "-of", "csv=p=0", str(path)], capture_output=True, text=True).stdout.strip().split(",")
    return out


def test_options_are_refused_by_name():
    for bad, why in (({"mode": "FAST"}, "mode"), ({"multiplier": 9}, "multiplier"), ({"multiplier": True}, "multiplier"), ({"tenbit": 1}, "tenbit")):
        with pytest.raises(ValueError, match=why):
            clip_tools.frame_options(bad)
    assert clip_tools.frame_options('{"multiplier": 3}')["multiplier"] == 3
    with pytest.raises(ValueError, match="quality"):
        clip_tools.rtx_options({"quality": "BEST"})
    with pytest.raises(ValueError, match="scale"):
        clip_tools.rtx_options({"scale": 9})
    assert clip_tools.rtx_size(100, 50, clip_tools.rtx_options({"scale": 2})) == (200, 96)
    assert clip_tools.rtx_size(100, 50, clip_tools.rtx_options({"quality": "DENOISE_HIGH"})) == (100, 50)


def test_a_clip_the_server_does_not_hold_is_refused(tmp_path):
    t, _ = tools(tmp_path)
    with pytest.raises(ValueError, match="upload"):
        t.start("interpolate", "a" * 64, "x.mp4", {})
    with pytest.raises(ValueError, match="no clip tool"):
        t.start("sharpen", "a" * 64, "x.mp4", {})


@needs_ffmpeg
def test_interpolation_adds_frames_keeps_sound_and_is_stoppable(tmp_path, monkeypatch):
    fake_nvvfx(monkeypatch)
    t, assets = tools(tmp_path)
    sha = assets.put(clip(tmp_path / "in.mp4"), "video")
    job = t.start("interpolate", sha, "in.mp4", {"multiplier": 3})
    got = wait(t, job)
    assert got["state"] == "done", got
    out = assets.path(got["result"]["sha"])
    w, h, rate, count = frames_of(out)
    assert int(count) == 30 and rate == "30/1" and (w, h) == ("48", "32")          # 10 frames x3, 3x the rate: the length stays
    assert "audio" in subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(out)], capture_output=True, text=True).stdout
    assert not list((assets.temp / "tools").glob("*.mp4"))                        # the in-between file is gone


@needs_ffmpeg
def test_a_stopped_job_ends_stopped_and_leaves_nothing(tmp_path, monkeypatch):
    fake_nvvfx(monkeypatch)
    t, assets = tools(tmp_path)
    sha = assets.put(clip(tmp_path / "in.mp4"), "video")
    t.turn.acquire()                                                              # another tool is busy: this one waits queued
    job = t.start("interpolate", sha, "in.mp4", {})
    assert t.get(job)["state"] == "queued" and t.stop(job) is True
    t.turn.release()
    assert wait(t, job)["state"] == "stopped"
    assert t.stop(job) is False and t.get("nope") is None


@needs_ffmpeg
def test_without_a_card_the_job_says_so(tmp_path, monkeypatch):
    monkeypatch.setattr(clip_tools, "rtx_gap", lambda what: "This server has no NVIDIA card.")
    t, assets = tools(tmp_path)
    sha = assets.put(clip(tmp_path / "in.mp4"), "video")
    got = wait(t, t.start("interpolate", sha, "in.mp4", {}))
    assert got == {"state": "error", "error": "This server has no NVIDIA card."}
    got = wait(t, t.start("upscale", sha, "in.mp4", {}, model="nope.safetensors"))
    assert got["state"] == "error" and "nope.safetensors" in got["error"]


@needs_ffmpeg
def test_a_damaged_clip_is_said_plainly(tmp_path, monkeypatch):
    fake_nvvfx(monkeypatch)
    t, assets = tools(tmp_path)
    sha = assets.put(b"this is not a video", "video")
    got = wait(t, t.start("interpolate", sha, "bad.mp4", {}))
    assert got["state"] == "error" and got["error"]


@needs_ffmpeg
def test_a_tool_waits_for_the_card_while_a_generation_holds_it_then_runs_and_can_be_stopped(tmp_path, monkeypatch):
    import threading
    import types
    fake_nvvfx(monkeypatch)
    t, assets = tools(tmp_path)
    freed = []
    t.runner = types.SimpleNamespace(exclusive=threading.RLock(), memory=types.SimpleNamespace(release_all=lambda: freed.append(1)))
    sha = assets.put(clip(tmp_path / "in.mp4"), "video")
    held = threading.Event()

    def generation():
        with t.runner.exclusive:
            held.set()
            time.sleep(1.0)
    threading.Thread(target=generation).start()
    held.wait(2)
    job = t.start("interpolate", sha, "in.mp4", {"multiplier": 2})
    time.sleep(0.4)
    got = t.get(job)
    assert got["state"] == "queued" and "starts after it" in got["waiting"] and not freed      # waiting: nothing touched yet
    assert wait(t, job)["state"] == "done" and freed == [1]                                      # then the card was freed and the tool ran
    other = t.start("interpolate", sha, "in.mp4", {"multiplier": 2})
    t.stop(other)
    assert wait(t, other)["state"] in ("stopped", "done")


def test_a_tool_that_runs_out_of_memory_ends_its_own_job_only(tmp_path, monkeypatch):
    monkeypatch.setattr(clip_tools, "rtx_gap", lambda what: "")
    t, assets = tools(tmp_path)
    sha = assets.put(clip(tmp_path / "in.mp4"), "video") if shutil.which("ffmpeg") else None
    if sha is None:
        return
    monkeypatch.setattr(clip_tools, "make_frames", lambda o: (_ for _ in ()).throw(torch.OutOfMemoryError("CUDA out of memory")))
    job = t.start("interpolate", sha, "in.mp4", {"multiplier": 2})
    got = wait(t, job)
    assert got["state"] == "error" and "memory" in got["error"].lower()


def test_a_generation_says_it_waited_for_a_clip_tool_that_held_the_card():
    import threading
    import time
    import types
    from backend.runner import Runner
    from backend.jobs import Cancelled
    lock = threading.RLock()
    me = types.SimpleNamespace(exclusive=lock)
    notes = []
    job = types.SimpleNamespace(id="abcdef123456")
    stages = []
    control = types.SimpleNamespace(check_cancel=lambda: None, progress=lambda done, total, stage: stages.append(stage))
    stations = types.SimpleNamespace(notes=notes)
    free = threading.Thread(target=lambda: (lock.acquire(), time.sleep(0.8), lock.release()))
    free.start()
    time.sleep(0.2)
    Runner._take_the_card(me, job, control, stations)
    lock.release()
    free.join()
    assert notes and "Waited" in notes[0]
    assert stages == ["card"]                                               # the page says it while it lasts
    notes.clear()
    Runner._take_the_card(me, job, control, stations)                      # nothing holds it: nothing to say
    lock.release()
    assert notes == [] and stages == ["card"]
    stopped = types.SimpleNamespace(progress=control.progress, check_cancel=lambda: (_ for _ in ()).throw(Cancelled()))
    holder = threading.Thread(target=lambda: (lock.acquire(), time.sleep(1.2), lock.release()))
    holder.start()
    time.sleep(0.2)
    import pytest
    with pytest.raises(Cancelled):
        Runner._take_the_card(me, job, stopped, stations)
    holder.join()


def test_a_tool_that_waits_for_another_hears_stop(tmp_path, monkeypatch):
    fake_nvvfx(monkeypatch)
    t, assets = tools(tmp_path)
    with t.turn:                                   # another tool is at work
        job = t.start("interpolate", assets.put(b"x", "video"), "a.mp4", {}, "")
        assert t.get(job)["state"] == "queued" and t.stop(job)
        assert wait(t, job, 5)["state"] == "stopped"


def test_a_tool_that_cannot_run_says_so_without_taking_the_card(tmp_path, monkeypatch):
    import threading
    t, assets = tools(tmp_path)
    freed = []
    t.runner = types.SimpleNamespace(exclusive=threading.Lock(), memory=types.SimpleNamespace(release_all=lambda: freed.append(1)))
    sha = assets.put(b"a clip", "video")
    monkeypatch.setattr(clip_tools, "rtx_gap", lambda what: f"{what} is not here.")
    with t.runner.exclusive:                                     # a generation holds the card all along
        for tool, model in (("interpolate", ""), ("upscale", clip_tools.VSR_NAME), ("upscale", "gone.pth")):
            assert wait(t, t.start(tool, sha, "in.mp4", {}, model=model), 5)["state"] == "error"
    assert not freed


def test_libraries_that_fail_to_load_are_said_and_the_model_list_stays(tmp_path, monkeypatch):
    class Broken:
        def find_spec(self, name, path=None, target=None):
            if name in ("nvvfx", "spandrel"):
                raise OSError("libnvngx.so: cannot open shared object file")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    for name in ("nvvfx", "spandrel"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr(sys, "meta_path", [Broken(), *sys.meta_path])
    t, _ = tools(tmp_path)
    t.library = types.SimpleNamespace(listing=lambda: [{"name": "a.pth", "kind": "upscaler"}])
    got = t.info()
    assert got["upscale"]["models"] == ["a.pth"] and "does not load here" in got["interpolate"]["rtx_why"]
    with pytest.raises(clip_tools.ToolError, match="does not load"):
        clip_tools.reader()


def test_the_pieces_of_a_clip_that_was_not_finished_do_not_stay(tmp_path, monkeypatch):
    """The second piece fails, so the first one, already stored, is of no use."""
    t, assets = tools(tmp_path)
    sent = [assets.put(x, "video") for x in (b"piece one", b"piece two")]
    done = []

    def stream_file(src, dst, fn, interrupted, factor, part=False):
        if done:
            raise clip_tools.video_pipe.ClipError("the second piece is damaged")
        done.append(1)
        open(dst, "wb").write(b"made of piece one")
        return 1
    monkeypatch.setattr(clip_tools.video_pipe, "stream_file", stream_file)
    monkeypatch.setattr(clip_tools, "make_frames", lambda options: None)
    monkeypatch.setattr(t, "_possible", lambda tool, model: None)
    got = wait(t, t.start("interpolate", sent[0], "in.mp4", {"multiplier": 2}, shas=sent))
    assert got["state"] == "error" and done
    time.sleep(0.2)
    assert assets.usage()["files"] == 2 and all(assets.has(s) for s in sent)
