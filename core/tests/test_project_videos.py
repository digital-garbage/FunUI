"""A project and its videos go to another computer in one zip, and the file beside the project follows the timeline."""

import asyncio
import io
import json
import zipfile

import pytest

from core import config, media, project_videos as pv, projects, video_pipe


def place(tmp_path, monkeypatch, name):
    root = tmp_path / name
    for key, folder in (("MEDIA_DIR", "media"), ("PROJECTS_DIR", "projects")):
        monkeypatch.setattr(config, key, root / folder)
    monkeypatch.setattr(config, "LOCAL_DIRS", {"temp": root / "temp"})
    (root / "temp" / "funui_upscaled").mkdir(parents=True)
    return root


def clip(name, sub="", **more):
    return {"id": name[:4], "media": {"filename": name, "subfolder": sub, "type": "temp"}, "start_sec": 0, "dur_sec": 2, "in_sec": 0, **more}


@pytest.fixture
def here(tmp_path, monkeypatch):
    root = place(tmp_path, monkeypatch, "here")
    (root / "temp" / "raw.mp4").write_bytes(b"raw" * 99)
    (root / "temp" / "funui_upscaled" / "up.mp4").write_bytes(b"up" * 99)
    video_pipe.inherit_raw({"filename": "raw.mp4", "type": "temp"}, "up.mp4")
    (root / "temp" / "unused.mp4").write_bytes(b"no")
    pic = media.save_upload("Ann.png", b"picture")
    media.set_subject(pic["id"], "<Subject 1> is Ann.")
    media.set_tags(pic["id"], ["cast"])
    other = media.save_upload("other.png", b"not of this project")
    p = projects.Project.from_dict({"name": "Film", "scenes": [{"id": "a" * 12, "text": "x", "references": [pic["id"]]}], "video_clips": [clip("up.mp4", "funui_upscaled")]})
    return root, projects.save(p), pic, other


def test_all_of_it_goes_to_another_computer(here, tmp_path, monkeypatch):
    _root, p, pic, other = here
    out = io.BytesIO()
    pv.write(p.to_dict(), out)
    names = set(zipfile.ZipFile(out).namelist())
    assert names == {"project.json", "files.json", "generated/funui_upscaled/up.mp4", "generated/raw.mp4", "generated/funui_raw_up.json", f"media/{pic['id']}.png"}
    there = place(tmp_path, monkeypatch, "there")
    path = tmp_path / "x.zip"
    path.write_bytes(out.getvalue())
    got = pv.take_in(path)
    assert got["files"] == 3 and got["project"]["name"] == "Film"
    assert (there / "temp" / "funui_upscaled" / "up.mp4").read_bytes() == b"up" * 99
    assert video_pipe.raw_of({"filename": "up.mp4", "subfolder": "funui_upscaled", "type": "temp"})["filename"] == "raw.mp4"
    mine = media.get(pic["id"])
    assert (mine["name"], mine["subject"], mine["tags"]) == ("Ann.png", "<Subject 1> is Ann.", ["cast"]) and media.get(other["id"]) is None
    assert pv.take_in(path)["files"] == 0                         # once more: everything is here already


def test_a_hostile_or_broken_zip_writes_nothing_outside(tmp_path, monkeypatch):
    root = place(tmp_path, monkeypatch, "there")
    path = tmp_path / "x.zip"
    with zipfile.ZipFile(path, "w") as z:
        for name in ("files.json", "project.json", "generated/../../evil.mp4", "generated/../evil.mp4", "generated/a/b/evil.mp4", "generated/evil.py", "generated/.evil.mp4", "media/evil.mp4", "media/../evil.mp4", "/evil.mp4", "evil.mp4",
                     "generated/x/funui_raw_a.json", "media/aaaaaaaaaaaa.html"):
            z.writestr(name, '{"scenes": []}' if name == "project.json" else "[1]")
    assert pv.take_in(path)["files"] == 0
    assert [f for f in tmp_path.rglob("*") if f.is_file()] == [path] and root.is_dir()
    for bad, said in ((b"no zip", "damaged"), (path.read_bytes()[:-30], "damaged")):
        broken = tmp_path / "b.zip"
        broken.write_bytes(bad)
        with pytest.raises(ValueError, match=said):
            pv.take_in(broken)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("files.json", "{}")
    with pytest.raises(ValueError, match="holds no project"):
        pv.take_in(path)
    assert pv.take_in(path, alone=False) == {"files": 0, "project": None}


def test_the_file_beside_the_project_follows_the_timeline_and_gives_back(here):
    root, p, pic, _other = here
    path = pv.beside(p.id)
    assert not pv.update(p.id) and not path.exists()              # off by default
    p.editor_settings["autosave_videos"] = True
    projects.save(p)
    assert pv.update(p.id) and not pv.update(p.id)                # nothing new: not written again
    first = path.read_bytes()
    (root / "temp" / "two.mp4").write_bytes(b"two" * 50)
    p.video_clips.append(clip("two.mp4"))
    projects.save(p)
    assert pv.update(p.id)
    assert path.read_bytes().startswith(first)                    # added at the end, what was there is not written again
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None and "generated/two.mp4" in z.namelist() and "project.json" not in z.namelist()
    for name in ("two.mp4", "raw.mp4", "funui_upscaled/up.mp4", "funui_raw_up.json"):
        (root / "temp" / name).unlink()
    media.delete(pic["id"])
    assert not pv.update(p.id)                                    # files that are gone here stay in it
    assert pv.restore(projects.get(p.id)) == 4
    assert (root / "temp" / "two.mp4").read_bytes() == b"two" * 50 and media.get(pic["id"])["name"] == "Ann.png"


def test_a_write_that_fails_leaves_the_old_file_good(here, monkeypatch):
    root, p, _pic, _other = here
    p.editor_settings["autosave_videos"] = True
    projects.save(p)
    pv.update(p.id)
    before = pv.beside(p.id).read_bytes()
    (root / "temp" / "two.mp4").write_bytes(b"two")
    p.video_clips.append(clip("two.mp4"))
    projects.save(p)

    def full(src, dst, *_a):
        dst.write(b"half")
        raise OSError(28, "No space left on device")
    with monkeypatch.context() as m:
        m.setattr(pv.shutil, "copyfileobj", full)
        with pytest.raises(OSError):
            pv.update(p.id)
    assert pv.beside(p.id).read_bytes() == before
    pv.beside(p.id).write_bytes(before[:100])                     # cut short by a crash: made anew
    assert pv.update(p.id) and zipfile.ZipFile(pv.beside(p.id)).testzip() is None


def test_what_is_no_longer_used_leaves_when_it_is_most_of_the_file(here):
    root, p, _pic, _other = here
    p.editor_settings["autosave_videos"] = True
    (root / "temp" / "big.mp4").write_bytes(b"b" * (3 << 20))
    p.video_clips.append(clip("big.mp4"))
    projects.save(p)
    pv.update(p.id)
    p.video_clips.pop()
    (root / "temp" / "raw.mp4").unlink()                          # only the old file still has this one, and it is needed
    projects.save(p)
    assert pv.update(p.id)
    names = zipfile.ZipFile(pv.beside(p.id)).namelist()
    assert pv.beside(p.id).stat().st_size < 1 << 20 and "generated/big.mp4" not in names and "generated/funui_upscaled/up.mp4" in names and "generated/raw.mp4" in names


def test_the_routes(here, tmp_path, monkeypatch):
    pytest.importorskip("aiohttp")
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
    from core import routes
    root, p, _pic, _other = here

    async def go():
        table = web.RouteTableDef()
        routes.register(table)
        app = web.Application()
        app.add_routes(table)
        async with TestClient(TestServer(app)) as tc:
            url = f"/fun/api/projects/{p.id}"
            told = await (await tc.get(url + "/videos-file")).json()
            zipped = await (await tc.get(url + "/videos-file?download=1")).read()
            assert (told["files"], told["missing"]) == (4, 0) and told["size"] > 0
            assert zipfile.ZipFile(io.BytesIO(zipped)).testzip() is None
            assert (await tc.post("/fun/api/projects/import-videos", data=b"nothing")).status == 400
            doc = await (await tc.get(url)).json()
            doc["editor_settings"]["autosave_videos"] = True
            assert (await tc.put(url, json=doc)).status == 200
            for _ in range(200):
                if pv.beside(p.id).is_file():
                    break
                await asyncio.sleep(0.01)
            (root / "temp" / "raw.mp4").unlink()
            await tc.get(url)
            assert (root / "temp" / "raw.mp4").is_file()          # opening the project brought it back
            place(tmp_path, monkeypatch, "there")
            back = await (await tc.post("/fun/api/projects/import-videos", data=zipped)).json()
            assert back["files"] == 3 and back["project"]["name"] == "Film"
            config.PROJECTS_DIR = root / "projects"
            assert (await tc.delete(url)).status == 200 and not pv.beside(p.id).exists()
    asyncio.run(go())
