"""Media: files the user brought in, not something a run produced.

Mirrors test_projects.py's shape (store-level, then over HTTP) because the
store itself mirrors projects.py's -- same atomic-index-write, same
id-is-the-only-safe-filename rule, same "a request is not the thing it
claims to be" refusals.
"""

import json
import socket
import threading

import pytest

from core import config, media


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MEDIA_DIR", tmp_path / "media")
    return tmp_path / "media"


# ── the model ────────────────────────────────────────────────────────────


def test_an_upload_round_trips(store):
    entry = media.save_upload("ref.png", b"\x89PNG fake bytes")
    assert entry["kind"] == "image"
    assert entry["name"] == "ref.png"

    back = media.get(entry["id"])
    assert back == entry
    assert media.path_for(entry["id"]).read_bytes() == b"\x89PNG fake bytes"


def test_kind_is_read_from_the_extension(store):
    assert media.save_upload("a.png", b"x")["kind"] == "image"
    assert media.save_upload("a.mp4", b"x")["kind"] == "video"
    assert media.save_upload("a.wav", b"x")["kind"] == "audio"


def test_an_extension_not_on_the_allowlist_is_refused(store):
    with pytest.raises(ValueError):
        media.save_upload("payload.exe", b"MZ")
    with pytest.raises(ValueError):
        media.save_upload("script.js", b"alert(1)")
    assert media.listing() == []


def test_an_empty_upload_is_refused(store):
    with pytest.raises(ValueError):
        media.save_upload("empty.png", b"")


def test_an_oversized_upload_is_refused(store, monkeypatch):
    monkeypatch.setattr(media, "MAX_BYTES", 4)
    with pytest.raises(ValueError):
        media.save_upload("big.png", b"way too much data")


def test_concurrent_uploads_all_survive_in_the_index(store):
    """The index is one shared index.json, read-modified-and-written by every
    upload. Without a lock around that, two threads racing it lose entries or
    crash on the shared tmp file -- which
    reproduced both with real threads against the bare store."""
    errors = []

    def go(i):
        try:
            media.save_upload(f"f{i}.png", f"data{i}".encode())
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=go, args=(i,)) for i in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    assert errors == []
    assert len(media.listing()) == 20
    assert len({it["id"] for it in media.listing()}) == 20


def test_concurrent_upload_and_delete_do_not_corrupt_the_index(store):
    entries = [media.save_upload(f"f{i}.png", f"d{i}".encode()) for i in range(5)]

    def upload(i):
        media.save_upload(f"new{i}.png", f"n{i}".encode())

    def remove(mid):
        media.delete(mid)

    threads = ([threading.Thread(target=upload, args=(i,)) for i in range(10)]
               + [threading.Thread(target=remove, args=(e["id"],)) for e in entries])
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    listed = media.listing()
    assert len(listed) == 10, "an upload or a delete was lost to the race"
    assert len({it["id"] for it in listed}) == 10


def test_the_listing_is_newest_first(store):
    a = media.save_upload("a.png", b"1")
    b = media.save_upload("b.png", b"2")
    assert [it["id"] for it in media.listing()] == [b["id"], a["id"]]


def test_a_missing_file_drops_out_of_the_listing(store):
    entry = media.save_upload("gone.png", b"1")
    (store / entry["filename"]).unlink()
    assert media.listing() == []
    assert media.path_for(entry["id"]) is None


def test_delete_removes_the_file_and_the_entry(store):
    entry = media.save_upload("x.png", b"1")
    assert media.delete(entry["id"]) is True
    assert media.get(entry["id"]) is None
    assert not (store / entry["filename"]).exists()
    assert media.delete(entry["id"]) is False


def test_an_id_from_a_request_cannot_be_a_path(store):
    for bad in ("../escape", "a/b", "", "..", "x" * 64, None, 5):
        assert media.is_id(bad) is False
        assert media.get(bad) is None
        assert media.path_for(bad) is None


def test_a_long_name_is_cut_not_refused(store):
    entry = media.save_upload("x" * 500 + ".png", b"1")
    assert len(entry["name"]) == media.MAX_NAME


# ── over HTTP ────────────────────────────────────────────────────────────

pytest.importorskip("aiohttp")


@pytest.fixture
def server(store):
    from aiohttp import web as aioweb
    from core import routes

    app = aioweb.Application()
    table = aioweb.RouteTableDef()
    routes.register(table, prefix="/fun")
    app.add_routes(table)

    holder = {"ready": threading.Event()}

    def run():
        import asyncio
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        runner = aioweb.AppRunner(app)
        loop.run_until_complete(runner.setup())
        site = aioweb.TCPSite(runner, "127.0.0.1", 0)
        loop.run_until_complete(site.start())
        holder["port"] = site._server.sockets[0].getsockname()[1]
        holder["loop"] = loop
        holder["ready"].set()
        loop.run_forever()

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    assert holder["ready"].wait(20), "the test server did not start"
    yield holder["port"]
    holder["loop"].call_soon_threadsafe(holder["loop"].stop)


def _request(port, method, path, body=None, raw=None, content_type="application/json"):
    if raw is not None:
        payload = raw
    else:
        payload = b"" if body is None else json.dumps(body).encode()
    head = (f"{method} {path} HTTP/1.1\r\nHost: localhost\r\n"
            f"Content-Type: {content_type}\r\n"
            f"Content-Length: {len(payload)}\r\nConnection: close\r\n\r\n").encode()
    with socket.create_connection(("127.0.0.1", port), timeout=30) as sock:
        sock.sendall(head + payload)
        chunks = []
        while True:
            got = sock.recv(65536)
            if not got:
                break
            chunks.append(got)
    header, _, rest = b"".join(chunks).partition(b"\r\n\r\n")
    status = int(header.split()[1])
    try:
        return status, json.loads(rest.decode() or "{}")
    except ValueError:
        return status, {"raw": rest, "head": header.decode("latin-1")}


def _upload(port, filename, data, field="file"):
    boundary = "----funuitestboundary"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{field}"; filename="{filename}"\r\n'
        f"Content-Type: application/octet-stream\r\n\r\n"
    ).encode() + data + f"\r\n--{boundary}--\r\n".encode()
    return _request(port, "POST", "/fun/api/media", raw=body,
                     content_type=f"multipart/form-data; boundary={boundary}")


def test_upload_list_file_delete(server):
    status, resp = _upload(server, "ref.png", b"fake png bytes")
    assert status == 200, resp
    assert len(resp["media"]) == 1
    mid = resp["media"][0]["id"]

    status, listed = _request(server, "GET", "/fun/api/media")
    assert status == 200 and [it["id"] for it in listed["media"]] == [mid]

    status, body = _request(server, "GET", f"/fun/api/media/{mid}/file")
    assert status == 200 and body["raw"] == b"fake png bytes"
    assert "filename*=UTF-8''ref.png" in body["head"], "Save as names it after the upload, not 'file'"

    assert _request(server, "DELETE", f"/fun/api/media/{mid}")[0] == 200
    assert _request(server, "GET", f"/fun/api/media/{mid}/file")[0] == 404


def test_a_disallowed_extension_is_refused_over_http(server):
    status, resp = _upload(server, "payload.exe", b"MZ")
    assert status == 400
    assert "problems" in resp
    assert _request(server, "GET", "/fun/api/media")[1]["media"] == []


def test_a_non_multipart_body_is_refused(server):
    status, resp = _request(server, "POST", "/fun/api/media", {"not": "multipart"})
    assert status == 400


def test_media_for_a_bad_id_is_a_404(server):
    assert _request(server, "GET", "/fun/api/media/../../etc/passwd/file")[0] in (400, 404)
    assert _request(server, "DELETE", "/fun/api/media/0123456789ab")[0] == 404


# ── names and thumbnails ──────────────────────────────────────────────────


def test_a_rename_changes_the_name_not_the_file(store):
    entry = media.save_upload("ref.png", b"\x89PNG")
    renamed = media.rename(entry["id"], "  my   reference  ")
    assert renamed["name"] == "my reference" and renamed["filename"] == entry["filename"]
    assert media.get(entry["id"])["name"] == "my reference"
    assert media.rename("aaaaaaaaaaaa", "x") is None
    with pytest.raises(ValueError):
        media.rename(entry["id"], "   ")


def test_a_subject_text_is_kept_trimmed_and_cleared_by_an_empty_one(store):
    entry = media.save_upload("ref.png", b"\x89PNG")
    assert media.set_subject(entry["id"], "  <Subject 1>  is the woman  ")["subject"] == "<Subject 1> is the woman"
    assert media.get(entry["id"])["subject"] == "<Subject 1> is the woman"
    assert "subject" in [it for it in media.listing() if it["id"] == entry["id"]][0]
    assert "subject" not in media.set_subject(entry["id"], "   ")
    assert media.set_subject("aaaaaaaaaaaa", "x") is None


def test_an_image_gets_a_small_cached_jpeg_and_delete_removes_it(store):
    from PIL import Image
    import io
    buf = io.BytesIO()
    Image.new("RGB", (1000, 500), (200, 30, 30)).save(buf, "PNG")
    entry = media.save_upload("big.png", buf.getvalue())
    thumb = media.thumb_path_for(entry["id"])
    assert thumb is not None and thumb.suffix == ".jpg"
    assert max(Image.open(thumb).size) == media.THUMB_MAX_DIM and thumb.stat().st_size < len(buf.getvalue())
    assert media.thumb_path_for(entry["id"]) == thumb                  # cached
    assert media.delete(entry["id"]) and not thumb.exists()


def test_audio_and_unreadable_files_have_no_thumbnail(store):
    assert media.thumb_path_for(media.save_upload("a.wav", b"RIFF....")["id"]) is None
    assert media.thumb_path_for(media.save_upload("broken.png", b"not a png")["id"]) is None
    assert media.thumb_path_for("not-an-id") is None


def test_a_video_thumbnail_comes_from_a_frame(store, tmp_path):
    import shutil
    import subprocess
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is not installed")
    clip = tmp_path / "c.mp4"
    subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc=duration=1:size=640x360:rate=10",
                    "-pix_fmt", "yuv420p", str(clip)], check=True, capture_output=True)
    thumb = media.thumb_path_for(media.save_upload("c.mp4", clip.read_bytes())["id"])
    assert thumb is not None and thumb.stat().st_size > 0


def test_rename_and_thumb_over_http(server):
    from PIL import Image
    import io
    buf = io.BytesIO()
    Image.new("RGB", (64, 64)).save(buf, "PNG")
    mid = _upload(server, "p.png", buf.getvalue())[1]["media"][0]["id"]
    status, body = _request(server, "PATCH", f"/fun/api/media/{mid}", {"name": "renamed"})
    assert status == 200 and body["media"]["name"] == "renamed"
    assert _request(server, "PATCH", f"/fun/api/media/{mid}", {"name": ""})[0] == 400
    assert _request(server, "PATCH", "/fun/api/media/aaaaaaaaaaaa", {"name": "x"})[0] == 404
    status, body = _request(server, "PATCH", f"/fun/api/media/{mid}", {"subject": "the woman"})
    assert status == 200 and body["media"]["subject"] == "the woman" and body["media"]["name"] == "renamed"
    status, jpg = _request(server, "GET", f"/fun/api/media/{mid}/thumb")
    assert status == 200 and jpg["raw"][:2] == b"\xff\xd8"
    assert _request(server, "GET", "/fun/api/media/aaaaaaaaaaaa/thumb")[0] == 404


def test_a_photo_thumbnail_is_turned_upright_like_the_browser_shows_it(store):
    from PIL import Image
    import io
    buf = io.BytesIO()
    img = Image.new("RGB", (400, 200), (10, 200, 10))
    exif = img.getexif()
    exif[274] = 6                                       # rotate 90 on display
    img.save(buf, "JPEG", exif=exif)
    entry = media.save_upload("p.jpg", buf.getvalue())
    assert Image.open(media.thumb_path_for(entry["id"])).size == (160, 320)


def test_a_file_the_server_made_itself_is_not_held_to_the_upload_limit(store, monkeypatch):
    from core import media
    monkeypatch.setattr(media, "MAX_BYTES", 10)
    import pytest
    with pytest.raises(ValueError, match="limit"):
        media.save_upload("a.mp4", b"x" * 11)
    try:
        media.save_upload("a.mp4", b"x" * 11, limit=None)
    except ValueError as exc:
        assert "limit" not in str(exc)


def test_the_files_tab_lists_and_deletes_library_files_and_nothing_else(server, monkeypatch, tmp_path):
    from core import config
    for attr, name in (("SHORTCUTS_FILE", "shortcuts.json"), ("SHORTCUT_CATEGORIES_FILE", "shortcut_categories.json"),
                       ("REVOLVER_FILE", "shortcut_revolver.json"), ("MARKERS_FILE", "markers.json")):
        monkeypatch.setattr(config, attr, tmp_path / name)          # never the real library
    config.MARKERS_FILE.write_text('{"words": []}')
    status, body = _request(server, "GET", "/fun/api/files")
    assert status == 200 and {"name": "markers.json", "size": 13} in body["files"]
    assert _request(server, "DELETE", "/fun/api/files/index.json")[0] == 404          # the media index is not one of them
    assert _request(server, "DELETE", "/fun/api/files/..%2Fshortcuts.json")[0] == 404
    status, body = _request(server, "DELETE", "/fun/api/files/markers.json")
    assert status == 200 and not config.MARKERS_FILE.exists()
    assert all(f["name"] != "markers.json" for f in body["files"])


def test_a_video_says_whether_it_has_sound(tmp_path, monkeypatch):
    import shutil, subprocess
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg needed to make clips")
    pytest.importorskip("av")
    monkeypatch.setattr(config, "MEDIA_DIR", tmp_path / "media")
    silent, loud = tmp_path / "s.mp4", tmp_path / "l.mp4"
    base = ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=8:duration=1"]
    subprocess.run(base + ["-pix_fmt", "yuv420p", str(silent)], check=True)
    subprocess.run(base + ["-f", "lavfi", "-i", "sine=duration=1", "-shortest", "-pix_fmt", "yuv420p", str(loud)], check=True)
    a = media.save_upload("s.mp4", silent.read_bytes())
    b = media.save_upload("l.mp4", loud.read_bytes())
    assert (a["sound"], b["sound"]) == (False, True)


def test_a_working_picture_whose_file_was_cleared_is_forgotten_with_its_thumbnail(store, tmp_path):
    temp = tmp_path / "temp"
    kept = media.save_upload("ref.png", b"\x89PNG fake bytes")
    gone = media.save_scratch("last_frame_s1.png", b"\x89PNG\r\n\x1a\n", temp)
    thumb = store / "thumbnails" / f"{gone['id']}.jpg"
    thumb.parent.mkdir(parents=True, exist_ok=True)
    thumb.write_bytes(b"jpg")
    assert media.get(gone["id"]) and media.path_for(gone["id"])
    for f in temp.iterdir():
        f.unlink()                                  # ComfyUI's temp folder is emptied (by hand, or by a restart)
    assert [m["id"] for m in media.listing()] == [kept["id"]]
    assert media.get(gone["id"]) is None and not thumb.exists(), "nothing is left that could be answered later"
    assert media.forget_cleared_scratch() == 0


def test_a_working_video_and_sound_are_kept_like_a_working_picture(store, tmp_path):
    temp = tmp_path / "temp"
    tone = tmp_path / "t.wav"
    tone.write_bytes(b"RIFF")
    sound = media.save_scratch("tail.wav", b"RIFF....", temp)
    clip = media.save_scratch("tail.mp4", b"not a video", temp)
    assert (sound["kind"], clip["kind"], clip["sound"]) == ("audio", "video", False)
    assert media.path_for(sound["id"]) and media.listing() == []
    from core import temp_files
    assert all(p.name.startswith(temp_files.WORKING) for p in temp.iterdir()), "not among the results"
    with pytest.raises(ValueError):
        media.save_scratch("x.exe", b"MZ", temp)


def test_a_picture_keeps_its_size_for_the_aspect_ratio_macro(store):
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (48, 32), "red").save(buf, "PNG")
    entry = media.save_upload("a.png", buf.getvalue())
    assert (entry["width"], entry["height"]) == (48, 32)
    index = media._index_path()
    items = json.loads(index.read_text())
    for it in items:
        it.pop("width"), it.pop("height")                      # an upload from before sizes were kept
    index.write_text(json.dumps(items))
    listed = media.listing()
    assert (listed[0]["width"], listed[0]["height"]) == (48, 32)      # found once and kept
    entry = media.save_upload("b.txt.png", b"not a picture")
    assert (entry["width"], entry["height"]) == (0, 0)             # unreadable: no size, never an error


def _aged(store, name, seconds=60):
    import os
    import time
    t = time.time() - seconds
    os.utime(store / name, (t, t))


def test_an_unreadable_index_is_kept_and_the_list_is_made_again_from_the_files(store):
    first = media.save_upload("a.png", b"\x89PNG one")
    _aged(store, first["filename"])
    (store / "index.json").write_text('[{"id": "cut off')
    media.save_upload("b.png", b"\x89PNG two")
    assert (store / "index.json.broken").read_text().startswith('[{"id": "cut off')
    names = sorted(m["name"] for m in media.listing())
    assert names == sorted([first["filename"], "b.png"]) and media.path_for(first["id"]) is not None
    for m in media.listing():
        _aged(store, m["filename"])
    (store / "index.json").write_text('{"items": []}')                  # valid JSON of the wrong shape is the same
    assert len(media.listing()) == 2 and (store / "index.json.broken1").exists()


def test_a_missing_index_is_made_again_and_empty_or_new_files_are_not_taken(store):
    keep = media.save_upload("a.png", b"\x89PNG one")
    empty = store / "aaaaaaaaaaaa.png"
    empty.write_bytes(b"")
    fresh = store / "bbbbbbbbbbbb.png"
    fresh.write_bytes(b"\x89PNG on its way")                             # an upload being written
    for f in (keep["filename"], "aaaaaaaaaaaa.png"):
        _aged(store, f)
    (store / "index.json").unlink()
    assert [m["id"] for m in media.listing()] == [keep["id"]]


def test_a_read_that_fails_for_a_moment_does_not_rewrite_the_list(store, monkeypatch):
    media.save_upload("a.png", b"\x89PNG one")
    before = (store / "index.json").read_text()
    real = type(store / "x").read_text

    def locked(self, *a, **k):
        if self.name == "index.json":
            raise PermissionError("locked")
        return real(self, *a, **k)
    monkeypatch.setattr(type(store / "x"), "read_text", locked)
    with pytest.raises(OSError):
        media.listing()
    monkeypatch.undo()
    assert (store / "index.json").read_text() == before and not (store / "index.json.broken").exists()


def test_a_listing_that_fills_in_sizes_keeps_an_upload_that_landed_meanwhile(store, monkeypatch):
    first = media.save_upload("a.png", b"\x89PNG fake")
    idx = json.loads((store / "index.json").read_text())
    for row in idx:
        row.pop("width", None)
        row.pop("height", None)
    (store / "index.json").write_text(json.dumps(idx))
    late = {}
    real = media._dims

    def dims_then_upload(path, kind):
        if "e" not in late:
            late["e"] = {"id": "pending"}
            late["e"] = media.save_upload("b.png", b"\x89PNG other")            # lands while the listing works outside the lock
        return real(path, kind)

    monkeypatch.setattr(media, "_dims", dims_then_upload)
    media.listing()
    ids = {i["id"] for i in media.listing()}
    assert ids == {first["id"], late["e"]["id"]}


def test_separated_sound_survives_deleting_the_generated_source(tmp_path, monkeypatch):
    import shutil
    import subprocess
    from core import config

    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg and ffprobe needed")
    generated = tmp_path / "generated"
    generated.mkdir()
    source = generated / "clip.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=size=64x64:duration=1",
                    "-f", "lavfi", "-i", "sine=duration=1", "-shortest", "-c:v", "libx264", "-c:a", "aac", str(source)],
                   capture_output=True, check=True)
    monkeypatch.setattr(config, "LOCAL_DIRS", {"temp": generated})
    monkeypatch.setattr(config, "MEDIA_DIR", tmp_path / "bin")
    spec = {"type": "temp", "filename": source.name}
    item = media.extract_audio(spec)
    assert item["kind"] == "audio"
    assert media.extract_audio(spec)["id"] == item["id"]
    source.unlink()
    assert media.path_for(item["id"]).is_file()
    assert media.listing() == [], "it belongs to the timeline, not to the media bin"
    media.to_bin(item["id"], "Trip S1 audio.m4a")
    assert [(m["id"], m["name"]) for m in media.listing()] == [(item["id"], "Trip S1 audio.m4a")]
    assert media.to_bin(item["id"], "again")["name"] == "Trip S1 audio.m4a", "a file already in the bin keeps its name"


def test_a_separated_sound_goes_once_no_project_names_it(store, tmp_path, monkeypatch):
    import os
    from core import config

    folder = tmp_path / "saved"
    folder.mkdir()
    monkeypatch.setattr(config, "PROJECTS_DIR", folder)
    ids = {name: media.save_upload(f"{name}.m4a", b"sound", apart=name != "mine")["id"] for name in ("used", "damaged", "unused", "fresh", "mine")}
    for name, mid in ids.items():
        if name != "fresh":
            os.utime(media.path_for(mid), (1, 1))
    (folder / "a.json").write_text(f'{{"audio_tracks": [{{"pinned_bin_ref": "{ids["used"]}"}}]}}')
    (folder / "b.json.bad").write_text(f'{{"audio_tracks": [{{"pinned_bin_ref": "{ids["damaged"]}"')
    left = lambda: [name for name, mid in ids.items() if media.path_for(mid)]          # noqa: E731
    now = media.time.time()
    assert media.forget_unused_sounds() == 0 and "unused" in left(), "its day starts when no project names it, however old the file is"
    monkeypatch.setattr(media.time, "time", lambda: now + media.SOUND_REST / 2)
    assert media.forget_unused_sounds() == 0
    (folder / "c.json").write_text(f'{{"audio_tracks": [{{"pinned_bin_ref": "{ids["unused"]}"}}]}}')          # Undo
    assert media.forget_unused_sounds() == 0
    (folder / "c.json").unlink()
    os.utime(media.path_for(ids["fresh"]), (now + media.SOUND_REST, now + media.SOUND_REST))
    monkeypatch.setattr(media.time, "time", lambda: now + media.SOUND_REST * 1.4)
    assert media.forget_unused_sounds() == 0 and "unused" in left(), "named again meanwhile: another day"
    monkeypatch.setattr(media.time, "time", lambda: now + media.SOUND_REST * 2.5)
    assert media.forget_unused_sounds() == 1 and left() == ["used", "damaged", "fresh", "mine"]


def test_a_turned_photo_is_listed_with_the_size_it_is_shown_with(store):
    """Also one whose size was kept before its orientation was read."""
    import io
    from PIL import Image
    im = Image.new("RGB", (40, 30))
    exif = im.getexif()
    exif[0x0112] = 6
    out = io.BytesIO()
    im.save(out, "JPEG", exif=exif)
    entry = media.save_upload("photo.jpg", out.getvalue())
    items = media._load_index()
    items[0].pop("upright", None)
    items[0].update(width=40, height=30)
    media._save_index(items)
    assert [(m["width"], m["height"]) for m in media.listing() if m["id"] == entry["id"]] == [(30, 40)]
    assert not list(config.MEDIA_DIR.rglob("*.tmp"))


def test_a_turned_phone_clip_is_listed_standing(store, monkeypatch):
    """The picture is stored lying down; the note to turn it counts."""
    import sys
    import types
    frame = types.SimpleNamespace(rotation=-90)
    stream = types.SimpleNamespace(codec_context=types.SimpleNamespace(width=320, height=180))

    class Box:
        streams = types.SimpleNamespace(video=[stream])
        __enter__ = lambda self: self
        __exit__ = lambda self, *a: None
        decode = lambda self, s: iter([frame])
    monkeypatch.setitem(sys.modules, "av", types.SimpleNamespace(open=lambda p: Box()))
    assert media._dims(store / "x.mp4", "video") == (180, 320)
    frame.rotation = 0
    assert media._dims(store / "x.mp4", "video") == (320, 180)


def test_two_programs_on_one_media_folder_lose_no_entry(store):
    import subprocess
    import sys
    code = ("import sys, pathlib; from core import config, media; config.MEDIA_DIR = pathlib.Path(sys.argv[1]); "
            "[media.save_upload(f'{sys.argv[2]}{n}.wav', b'x') for n in range(40)]")
    runs = [subprocess.Popen([sys.executable, "-c", code, str(config.MEDIA_DIR), who]) for who in "ab"]
    assert [r.wait(60) for r in runs] == [0, 0]
    assert len(media.listing()) == 80


def test_an_upload_the_list_could_not_take_leaves_no_file(store, monkeypatch):
    media.save_upload("first.wav", b"x")

    def full(_items):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(media, "_save_index", full)
    with pytest.raises(OSError):
        media.save_upload("second.wav", b"y")
    assert len(list(config.MEDIA_DIR.glob("*.wav"))) == 1


def test_finished_work_is_listed_apart_and_earlier_exports_are_known_by_their_code(store):
    mine = media.save_upload("holiday.mp4", b"x")["id"]
    media.save_upload("render.mp4", b"x", export=True)
    old = {name: media.save_upload(name, b"x")["id"] for name in ("0123456789ab.mp4", "ba9876543210.m4a", "0123456789ab.png", "0123456789.mp4")}
    lost = media.save_upload("lost.mp4", b"x")["id"]
    index = store / "index.json"
    rows = json.loads(index.read_text())
    for row in rows:
        if row["name"] != "render.mp4":
            row.pop("export")                           # as an earlier version kept them
        if row["id"] == lost:
            row["name"] = f"{lost}.mp4"                 # a list made again from the files: the name is the file's own
    index.write_text(json.dumps(rows))
    known = {m["name"]: m["export"] for m in media.listing()}
    assert known == {"holiday.mp4": False, "render.mp4": True, "0123456789ab.mp4": True, "ba9876543210.m4a": True, "0123456789ab.png": False,
                     "0123456789.mp4": False, f"{lost}.mp4": False}
    assert media.get(mine)["export"] is False and media.get(old["0123456789ab.mp4"])["export"] is True, "decided once and kept"
    assert media.exports() == {media.get(m["id"])["filename"] for m in media.listing() if m["export"]}
    media.rename(old["0123456789ab.mp4"], "best one")
    assert media.get(old["0123456789ab.mp4"])["export"] is True, "a new name does not move it"


def test_a_separated_sound_put_in_the_bin_is_finished_work(store):
    mid = media.save_upload("a.m4a", b"x", apart=True)["id"]
    assert media.to_bin(mid, "Trip")["export"] is True


def test_tags_are_kept_clean_and_over_http(server):
    mid = _upload(server, "p.png", b"x")[1]["media"][0]["id"]
    status, body = _request(server, "PATCH", f"/fun/api/media/{mid}", {"tags": ["  city   night ", "City Night", "", 5, "dusk", "x" * 90]})
    assert status == 200 and body["media"]["tags"] == ["city night", "dusk", "x" * media.MAX_TAG]
    assert body["media"]["name"] == "p.png"
    assert len(media.set_tags(mid, [str(n) for n in range(99)])["tags"]) == media.MAX_TAGS
    assert media.set_tags(mid, "no list")["tags"] == [] and media.set_tags("aaaaaaaaaaaa", ["a"]) is None


def test_the_length_of_a_file_is_known_where_the_browser_cannot_read_it(store):
    import shutil
    import subprocess
    if not shutil.which("ffmpeg"):
        pytest.skip("no ffmpeg")
    store.mkdir(parents=True, exist_ok=True)
    out = store.parent / "cam.avi"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=duration=2:size=64x48:rate=25", "-c:v", "mpeg4", str(out)], check=True)
    assert abs(media.seconds(media.save_upload("cam.avi", out.read_bytes())["id"]) - 2) < 0.1
    assert media.seconds(media.save_upload("broken.avi", b"nothing")["id"]) is None and media.seconds("0123456789ab") is None
