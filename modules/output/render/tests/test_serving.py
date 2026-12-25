"""Serving a render and its preview segments over real HTTP, against real ffmpeg files."""
import re

import http.client
import subprocess

import pytest

pytest.importorskip("aiohttp")

from core.tests.test_routes_shortcuts import server  # noqa: E402,F401
from core import projects  # noqa: E402
from modules.output.render import files, serving  # noqa: E402
from modules.output.render.tests.clips import comfy, make_clip, needs_ffmpeg, probe  # noqa: E402,F401

BASE = "/fun/api/m/render"


def get(port, path, method="GET", headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    conn.request(method, path, headers=headers or {})
    resp = conn.getresponse()
    body = resp.read()
    out = (resp.status, dict(resp.getheaders()), body)
    conn.close()
    return out


@pytest.fixture(autouse=True)
def _fresh_caches():
    serving._remuxed.clear(), serving._remux_failed.clear(), serving._segments.clear()


def moov_at_end(path, seconds=2.0):
    """What ComfyUI's own video saver writes: a complete mp4 whose index is AFTER the picture data."""
    make_clip(path, seconds, faststart=False)
    assert files.moov_position(str(path)) == "end"
    return path


@needs_ffmpeg
def test_a_seekable_file_is_served_with_range_support(comfy, server):
    make_clip(comfy.output / "a.mp4")
    status, headers, body = get(server, f"{BASE}/result?filename=a.mp4&type=output")
    assert status == 200 and headers["Content-Type"] == "video/mp4" and re.search(r'filename="[0-9a-f]{12}\.mp4"', headers["Content-Disposition"])
    assert body == (comfy.output / "a.mp4").read_bytes()
    assert get(server, f"{BASE}/result?filename=a.mp4&type=output")[1]["Content-Disposition"] == headers["Content-Disposition"], "saving twice gives the same name"
    make_clip(comfy.output / "b.mp4")
    assert get(server, f"{BASE}/result?filename=b.mp4&type=output")[1]["Content-Disposition"] != headers["Content-Disposition"]
    status, headers, part = get(server, f"{BASE}/result?filename=a.mp4", headers={"Range": "bytes=0-99"})
    assert status == 206 and len(part) == 100


@needs_ffmpeg
def test_a_moov_at_end_render_is_served_remuxed_and_never_raw(comfy, server):
    moov_at_end(comfy.output / "vhs.mp4")
    status, _h, body = get(server, f"{BASE}/result?filename=vhs.mp4")
    assert status == 200 and body != (comfy.output / "vhs.mp4").read_bytes()
    served = comfy.root / "served.mp4"
    served.write_bytes(body)
    assert files.moov_position(str(served)) == "front"
    # the same URL keeps serving the same bytes
    assert get(server, f"{BASE}/result?filename=vhs.mp4")[2] == body


@needs_ffmpeg
def test_a_file_still_being_written_is_503_for_get_and_head_and_never_served(comfy, server):
    full = moov_at_end(comfy.output / "full.mp4").read_bytes()
    (comfy.output / "partial.mp4").write_bytes(full[:len(full) // 3])        # no moov yet
    assert files.moov_position(str(comfy.output / "partial.mp4")) == "none"
    for method in ("GET", "HEAD"):
        status, headers, _b = get(server, f"{BASE}/result?filename=partial.mp4", method=method)
        assert status == 503 and headers.get("Retry-After") == "2", method
    # ... and when the write finishes the SAME url becomes playable
    (comfy.output / "partial.mp4").write_bytes(full)
    assert get(server, f"{BASE}/result?filename=partial.mp4")[0] == 200


@needs_ffmpeg
def test_a_file_that_cannot_be_remuxed_is_502_and_not_retried_every_request(comfy, server, monkeypatch):
    def box(kind, payload):
        return (len(payload) + 8).to_bytes(4, "big") + kind + payload
    (comfy.output / "bad.mp4").write_bytes(box(b"ftyp", b"isom0000") + box(b"mdat", b"x" * 64) + box(b"moov", b"junk" * 8))
    assert files.moov_position(str(comfy.output / "bad.mp4")) == "end"
    calls = []
    real = files.remux_faststart
    monkeypatch.setattr(files, "remux_faststart", lambda *a: (calls.append(1), real(*a))[1])
    assert get(server, f"{BASE}/result?filename=bad.mp4")[0] == 502
    assert get(server, f"{BASE}/result?filename=bad.mp4")[0] == 502
    assert len(calls) == 1                                                      # rate-limited


def test_a_missing_file_and_a_path_out_of_the_folder_are_404(comfy, server):
    (comfy.root / "secret.mp4").write_bytes(b"x")
    assert get(server, f"{BASE}/result?filename=nope.mp4")[0] == 404
    assert get(server, f"{BASE}/result?filename=secret.mp4&subfolder=..")[0] == 404
    assert get(server, f"{BASE}/result?filename=../secret.mp4")[0] == 404       # the basename is what is read
    assert get(server, f"{BASE}/result")[0] == 404


def test_a_non_video_file_is_served_as_it_is(comfy, server):
    (comfy.output / "p.png").write_bytes(b"\x89PNG")
    status, headers, body = get(server, f"{BASE}/result?filename=p.png")
    assert (status, headers["Content-Type"], body) == (200, "image/png", b"\x89PNG")


# --- what the monitor plays -----------------------------------------------------------


@needs_ffmpeg
def test_the_monitor_plays_a_render_as_it_is_and_encodes_only_what_browsers_cannot_play(comfy, server, monkeypatch):
    calls, real = [], files.trim
    monkeypatch.setattr(files, "trim", lambda *a, **k: (calls.append(a), real(*a, **k))[1])
    make_clip(comfy.output / "a.mp4", 2.0)
    files.remux_faststart(str(comfy.output / "a.mp4"), str(comfy.output / "front.mp4"))
    assert get(server, f"{BASE}/result?filename=front.mp4&play=1")[2] == (comfy.output / "front.mp4").read_bytes(), "the file itself"
    moov_at_end(comfy.output / "end.mp4", 2.0)
    status, headers, body = get(server, f"{BASE}/result?filename=end.mp4&play=1&v=r1")
    assert status == 200 and headers["Cache-Control"] == "private, max-age=3600" and not calls, "its index is moved, nothing is encoded"
    for name, args in (("mpeg4.mp4", ["-c:v", "mpeg4"]), ("deep.mp4", ["-c:v", "libx264", "-pix_fmt", "yuv444p"])):
        files.run([files.ffmpeg(), "-y", "-i", str(comfy.output / "a.mp4"), *args, str(comfy.output / name)])
        calls.clear()
        status, _h, body = get(server, f"{BASE}/result?filename={name}&play=1")
        assert status == 200 and get(server, f"{BASE}/result?filename={name}&play=1")[2] == body and len(calls) == 1, "made once"
        (comfy.root / name).write_bytes(body)
        assert files.plays_in_browsers(str(comfy.root / name), files.signature(str(comfy.root / name)))
        assert probe(comfy.root / name)[0] == pytest.approx(2.0, abs=0.1), "the whole of it, whatever part a clip shows"
        assert get(server, f"{BASE}/result?filename={name}")[2] != body, "a download is the render as it was saved"


@needs_ffmpeg
def test_the_monitor_waits_for_a_file_still_being_written(comfy, server):
    full = moov_at_end(comfy.output / "full.mp4").read_bytes()
    (comfy.output / "partial.mp4").write_bytes(full[:len(full) // 3])
    assert get(server, f"{BASE}/result?filename=partial.mp4&play=1")[0] == 503


# --- clips that play backwards --------------------------------------------------------


def _project(comfy, **scene):
    proj = projects.Project(frame_rate=25, num_frames_per_scene=25, scenes=[projects.Scene(id="s1", **scene)],
                            scene_renders={"s1": {"media": {"filename": "a.mp4", "subfolder": "", "type": "output"},
                                                  "inSec": 0.5, "promptId": "p"}})
    projects.save(proj)
    return proj


@needs_ffmpeg
def test_a_scene_segment_is_exactly_the_window_the_export_would_use(comfy, server):
    moov_at_end(comfy.output / "a.mp4", 4.0)
    proj = _project(comfy, source_in=0.5, frames=50, frames_mode="timeline")     # 2 s at 25 fps, from 0.5 + 0.5
    status, headers, body = get(server, f"{BASE}/projects/{proj.id}/preview-segment/s1")
    assert status == 200 and headers["Cache-Control"] == "private, no-cache", "known by file name alone: the browser asks again each time"
    assert re.fullmatch(r'inline; filename="[0-9a-f]{12}\.mp4"', headers["Content-Disposition"]), "Save video as: a hash, not ComfyUI's name"
    assert get(server, f"{BASE}/projects/{proj.id}/preview-segment/s1")[1]["Content-Disposition"] == headers["Content-Disposition"], "the same video keeps its name"
    (comfy.root / "seg.mp4").write_bytes(body)
    assert files.moov_position(str(comfy.root / "seg.mp4")) == "front"
    assert probe(comfy.root / "seg.mp4")[0] == pytest.approx(2.0, abs=0.2)
    assert get(server, f"{BASE}/projects/{proj.id}/preview-segment/s1")[2] == body        # cached: same bytes


@needs_ffmpeg
def test_a_ghost_has_no_scene_so_the_window_comes_from_the_query(comfy, server):
    make_clip(comfy.output / "a.mp4", 4.0)
    proj = _project(comfy)
    url = (f"{BASE}/projects/{proj.id}/preview-segment/gone?filename=a.mp4&subfolder=&type=output"
           "&render_in=1&dur=1.5")
    status, _h, body = get(server, url)
    assert status == 200
    (comfy.root / "g.mp4").write_bytes(body)
    assert probe(comfy.root / "g.mp4")[0] == pytest.approx(1.5, abs=0.2)
    assert get(server, f"{BASE}/projects/{proj.id}/preview-segment/gone")[0] == 404


@needs_ffmpeg
def test_a_long_reversed_clip_is_refused(comfy, server):
    make_clip(comfy.output / "a.mp4", 2.0)
    long = _project(comfy, source_dur=90.0)
    status, _h, body = get(server, f"{BASE}/projects/{long.id}/preview-segment/s1")
    assert status == 400 and b"every frame in memory" in body


def test_segment_edge_cases_are_answered_not_crashed(comfy, server):
    proj = _project(comfy)
    assert get(server, f"{BASE}/projects/{proj.id}/preview-segment/s1")[0] == 400          # source not on disk
    assert get(server, f"{BASE}/projects/aaaaaaaaaaaa/preview-segment/s1")[0] == 404       # no such project
    excluded = projects.Project(scenes=[projects.Scene(id="s1", excluded=True)],
                                scene_renders={"s1": {"media": {"filename": "a.mp4"}}})
    projects.save(excluded)
    assert get(server, f"{BASE}/projects/{excluded.id}/preview-segment/s1")[0] == 404


@needs_ffmpeg
def test_the_cache_deletes_the_oldest_files_past_its_cap(comfy, monkeypatch):
    monkeypatch.setattr(serving, "CACHE_MAX", 2)
    cache = serving._Cache()
    paths = []
    for i in range(3):
        p = comfy.temp / f"s{i}.mp4"
        p.write_bytes(b"x")
        paths.append(p)
        cache.put(i, (None, str(p)))
    assert not paths[0].exists() and paths[1].exists() and paths[2].exists() and len(cache) == 2


@needs_ffmpeg
def test_the_url_window_wins_over_a_project_that_has_not_been_saved_yet(comfy, server):
    moov_at_end(comfy.output / "a.mp4", 4.0)
    proj = _project(comfy, source_in=0.0, frames=25, frames_mode="timeline")      # saved: 1 s
    status, _h, body = get(server, f"{BASE}/projects/{proj.id}/preview-segment/s1?dur=2.5&src_in=1")
    assert status == 200
    (comfy.root / "seg.mp4").write_bytes(body)
    assert probe(comfy.root / "seg.mp4")[0] == pytest.approx(2.5, abs=0.2)
    # a different head trim is a different segment, not the cached one
    other = get(server, f"{BASE}/projects/{proj.id}/preview-segment/s1?dur=2.5&src_in=0")[2]
    assert other != body


@needs_ffmpeg
def test_a_ghost_whose_scene_is_not_saved_yet_still_gets_its_in_point(comfy, server):
    make_clip(comfy.output / "a.mp4", 4.0)
    proj = _project(comfy)
    url = (f"{BASE}/projects/{proj.id}/preview-segment/new?filename=a.mp4&subfolder=&type=output"
           "&render_in=0&src_in=2&dur=1.5")
    status, _h, a = get(server, url)
    status2, _h, b = get(server, url.replace("src_in=2", "src_in=0"))
    assert status == status2 == 200 and a != b


@needs_ffmpeg
def test_a_window_past_the_end_of_the_render_is_refused_not_served_empty(comfy, server):
    make_clip(comfy.output / "a.mp4", 1.0)
    proj = _project(comfy)
    url = (f"{BASE}/projects/{proj.id}/preview-segment/gone?filename=a.mp4&subfolder=&type=output"
           "&render_in=5&dur=1")
    status, _h, body = get(server, url)
    assert status == 400 and b"past the end" in body


@needs_ffmpeg
def test_last_frame_is_a_picture_with_its_brightness(comfy):
    src = make_clip(comfy.output / "lf.mp4", 2.0, audio=False)
    out = str(comfy.temp / "lf.png")
    mean, peak = files.last_frame(str(src), out, 0.0, 2.0, 25.0)
    assert (comfy.temp / "lf.png").stat().st_size > 0 and mean > 20 and peak > 70
    files.last_frame(str(src), out, 0.0, 9.0, 25.0)          # a window longer than the file: clamped to the file's own end, not an error
    files.last_frame(str(src), out, 0.0, 2.0, 25.0, first=True)


def _post(port, path, body):
    import json
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    conn.request("POST", path, body=json.dumps(body), headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    out = (resp.status, json.loads(resp.read() or b"{}"))
    conn.close()
    return out


@needs_ffmpeg
def test_last_frame_route_saves_a_picture_to_the_temp_folder_once_and_flags_a_fade_to_black(comfy, server):
    from core import media
    moov_at_end(comfy.output / "a.mp4", 4.0)
    proj = _project(comfy, frames=50, frames_mode="timeline")
    serving._frames.clear()
    status, a = _post(server, f"{BASE}/projects/{proj.id}/last-frame", {"scene_id": "s1"})
    assert status == 200 and a["dark"] is False and media.path_for(a["media_id"])
    assert media.path_for(a["media_id"]).parent == comfy.temp and a["media_id"] not in [m["id"] for m in media.listing()]      # a working file in temp, never in the user's bin
    assert _post(server, f"{BASE}/projects/{proj.id}/last-frame", {"scene_id": "s1"})[1]["media_id"] == a["media_id"]     # same window: same file
    subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=black:s=160x120:d=2:r=25", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(comfy.output / "black.mp4")], check=True, capture_output=True)
    dark = _project(comfy, frames=50, frames_mode="timeline")
    dark.scene_renders["s1"] = {"media": {"filename": "black.mp4", "subfolder": "", "type": "output"}, "inSec": 0}
    projects.save(dark)
    assert _post(server, f"{BASE}/projects/{dark.id}/last-frame", {"scene_id": "s1"})[1]["dark"] is True
    assert _post(server, f"{BASE}/projects/{dark.id}/last-frame", {"scene_id": "nope"})[0] == 404
    fresh = {"scene_id": "not_saved_yet", "render": {"media": {"filename": "a.mp4", "subfolder": "", "type": "output"}, "inSec": 0}}
    assert _post(server, f"{BASE}/projects/{proj.id}/last-frame", {**fresh, "dur": 2.0})[0] == 200          # the page is ahead of the saved project
    assert _post(server, f"{BASE}/projects/{proj.id}/last-frame", fresh)[0] == 404                          # without its length there is nothing to go by
    assert _post(server, f"{BASE}/projects/{dark.id}/last-frame", {})[0] == 400
    middle = _post(server, f"{BASE}/projects/{proj.id}/last-frame", {"scene_id": "s1", "at": 0.5})
    assert middle[0] == 200 and media.path_for(middle[1]["media_id"]) and middle[1]["media_id"] != a["media_id"]      # its own picture, not the last one
    assert _post(server, f"{BASE}/projects/{proj.id}/last-frame", {"scene_id": "s1", "at": 2})[0] == 400


@needs_ffmpeg
def test_a_poster_is_a_small_still_made_once_and_a_missing_file_is_a_404(comfy, server):
    make_clip(comfy.output / "p.mp4")
    status, headers, body = get(server, f"{BASE}/poster?filename=p.mp4&type=output")
    assert status == 200 and headers["Content-Type"] == "image/jpeg" and body[:2] == b"\xff\xd8"
    assert get(server, f"{BASE}/poster?filename=p.mp4&type=output")[2] == body
    assert get(server, f"{BASE}/poster?filename=nope.mp4")[0] == 404
    assert get(server, f"{BASE}/poster?filename=../secret.mp4")[0] == 404


def test_carry_log_route_records_the_slot_in_the_log_and_refuses_junk(comfy, server, monkeypatch):
    from core import log, log_policy, media
    monkeypatch.setattr(log_policy, "xverbose", True)
    proj = _project(comfy, frames=50, frames_mode="timeline")
    entry = media.save_scratch("last_frame_s1.png", b"\x89PNG\r\n\x1a\n", comfy.temp)
    log._reset()
    status, out = _post(server, f"{BASE}/projects/{proj.id}/carry-log", {"scene_id": "s2", "media_id": entry["id"], "reference": 3})
    assert status == 200 and out["ok"] is True
    assert any("reference 3" in r["message"] and entry["id"] in r["message"] for r in log.history())
    for bad in ({"scene_id": "s2", "media_id": "nope", "reference": 3}, {"scene_id": "s2", "media_id": entry["id"], "reference": 0}, {"media_id": entry["id"], "reference": 1}):
        assert _post(server, f"{BASE}/projects/{proj.id}/carry-log", bad)[0] == 400


@needs_ffmpeg
def test_a_new_video_under_a_deleted_videos_name_is_what_plays_and_the_browser_is_told_to_ask(comfy, server):
    """The output folder was emptied and ComfyUI numbered from 00001 again: the name the project holds now means another video."""
    make_clip(comfy.output / "a.mp4", 4.0, size="160x120")
    proj = _project(comfy, source_in=0.5, frames=50, frames_mode="timeline")
    url = f"{BASE}/projects/{proj.id}/preview-segment/s1"
    status, headers, old = get(server, url)
    assert status == 200 and headers["Cache-Control"] == "private, no-cache"
    assert get(server, url, headers={"If-None-Match": headers["Etag"]})[0] == 304, "an unchanged video costs one short answer"
    old_poster = get(server, f"{BASE}/poster?filename=a.mp4&type=output")
    assert old_poster[1]["Cache-Control"] == "private, no-cache"
    (comfy.output / "a.mp4").unlink()
    make_clip(comfy.output / "a.mp4", 4.0, size="320x240")              # another video, same name
    status, _h, new = get(server, url, headers={"If-None-Match": headers["Etag"]})
    assert status == 200 and new != old, "the browser's copy of the deleted video is not confirmed"
    (comfy.root / "seg.mp4").write_bytes(new)
    assert probe(comfy.root / "seg.mp4")[1:3] == (320, 240)
    status, _h, poster = get(server, f"{BASE}/poster?filename=a.mp4&type=output", headers={"If-None-Match": old_poster[1]["Etag"]})
    assert status == 200 and poster != old_poster[2]
    assert get(server, f"{BASE}/result?filename=a.mp4&type=output")[1]["Cache-Control"] == "private, no-cache"


@needs_ffmpeg
def test_an_address_that_names_the_run_may_be_kept_by_the_browser(comfy, server):
    make_clip(comfy.output / "a.mp4", 4.0)
    proj = _project(comfy, source_in=0.5, frames=50, frames_mode="timeline")
    assert get(server, f"{BASE}/projects/{proj.id}/preview-segment/s1?v=run1")[1]["Cache-Control"] == "private, max-age=3600"
    assert get(server, f"{BASE}/poster?filename=a.mp4&type=output&v=run1")[1]["Cache-Control"] == "private, max-age=86400"


def test_renders_whose_files_are_gone_are_named_and_nothing_is_concluded_without_comfyui(comfy, server, monkeypatch):
    """The temp folder was emptied (ComfyUI restarted): the app asks which of a project's renders are still there."""
    (comfy.temp / "kept.mp4").write_bytes(b"x")
    (comfy.output / "old.mp4").write_bytes(b"x")
    asked = [{"filename": "kept.mp4", "subfolder": "", "type": "temp"}, {"filename": "wiped.mp4", "subfolder": "", "type": "temp"},
             {"filename": "old.mp4", "subfolder": "", "type": "output"}, {"filename": "kept.mp4", "subfolder": "", "type": "output"},
             {"filename": "../../etc/passwd", "type": "temp"}, "junk"]
    status, got = _post(server, f"{BASE}/gone", {"media": asked})
    assert status == 200 and got == {"known": True, "gone": [1, 3, 4]}
    assert _post(server, f"{BASE}/gone", {"media": "junk"})[1] == {"known": True, "gone": []}
    monkeypatch.setattr(files, "comfy_dir", lambda kind: None)
    assert _post(server, f"{BASE}/gone", {"media": asked})[1] == {"known": False, "gone": []}, "no ComfyUI to ask: nothing is called gone"


def test_a_picture_that_cannot_be_turned_into_a_clip_leaves_nothing_behind_and_never_hangs(tmp_path, monkeypatch):
    from .. import files
    pic = tmp_path / "bad.png"
    pic.write_bytes(b"not a picture")
    calls = []

    def fake_run(cmd, timeout=600):
        calls.append(timeout)
        open(cmd[-1], "wb").write(b"half")
        raise files.ClipError("ffmpeg failed")
    monkeypatch.setattr(files, "run", fake_run)
    monkeypatch.setattr(files, "temp_file", lambda name: str(tmp_path / name))
    for _ in range(2):
        with pytest.raises(files.ClipError):
            files.still_clip(str(pic), 1.0)
    assert len(calls) == 2 and max(calls) <= 130, "each try runs again, with a time limit"
    assert not [f for f in tmp_path.iterdir() if f.name.startswith("funui_still_")]


def test_a_bin_video_is_named_by_its_id_and_window():
    from modules.output.render import serving
    assert serving.bin_clip({"bin": "abc", "dur": "2", "src_in": "1.5"}) == {"bin_media_ref": "abc", "filename": "abc", "subfolder": "", "type": "bin", "in": 1.5, "dur": 2.0}
    assert serving.bin_clip({"bin": "abc"}) is None and serving.bin_clip({"dur": "2"}) is None


@needs_ffmpeg
def test_a_bin_video_no_browser_plays_is_served_as_a_copy_that_does(comfy, server, tmp_path, monkeypatch):
    from core import config, media
    monkeypatch.setattr(config, "MEDIA_DIR", tmp_path / "media")
    out = tmp_path / "cam.avi"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=duration=1:size=64x48:rate=25", "-c:v", "mpeg4", str(out)], check=True)
    mid = media.save_upload("cam.avi", out.read_bytes())["id"]
    status, headers, body = get(server, f"{BASE}/result?bin={mid}&play=1")
    assert status == 200 and headers["Content-Type"] == "video/mp4" and body[4:8] == b"ftyp"
    copy = tmp_path / "copy.mp4"
    copy.write_bytes(body)
    assert files.plays_in_browsers(str(copy), files.signature(str(copy))) and abs(files.duration(str(copy)) - 1) < 0.1
    for gone in ("0123456789ab", "../../x"):
        assert get(server, f"{BASE}/result?bin={gone}&play=1")[0] == 404


def test_a_failed_ffmpeg_leaves_no_half_made_file_and_never_takes_the_source(tmp_path, monkeypatch):
    src, out = tmp_path / "in.mp4", tmp_path / "out.jpg"
    src.write_bytes(b"film")

    def broken(cmd, **kw):
        out.write_bytes(b"")
        return subprocess.CompletedProcess(cmd, 1, "", "No space left on device")
    monkeypatch.setattr(files.subprocess, "run", broken)
    monkeypatch.setattr(files, "_damaged", lambda cmd: "")
    with pytest.raises(files.ClipError, match=f"disk that holds {tmp_path} is full .No space left"):
        files.run(["ffmpeg", "-y", "-i", str(src), str(out)])
    assert not out.exists()
    with pytest.raises(files.ClipError):
        files.run(["ffmpeg", "-y", "-i", str(src)])
    assert src.exists()
    monkeypatch.setattr(files, "duration", lambda p: 1.0)
    monkeypatch.setattr(files, "ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(files.subprocess, "run", lambda cmd, **kw: (out.write_bytes(b""), subprocess.CompletedProcess(cmd, 0, "", ""))[1])
    with pytest.raises(files.ClipError, match="no picture"):
        files.poster(str(src), str(out))
    assert not out.exists(), "an empty still is never served as the finished one"
