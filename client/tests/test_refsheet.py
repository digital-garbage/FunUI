import asyncio
import io

import pytest
from PIL import Image

from core import config, media
from client import refsheet
from client.refsheet import sheet


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MEDIA_DIR", tmp_path / "media")


def _png(size, color):
    out = io.BytesIO()
    Image.new("RGB", size, color).save(out, "PNG")
    return out.getvalue()


def _add(size, color, name="p.png"):
    return media.save_upload(name, _png(size, color))["id"]


def _decode(png):
    return Image.open(io.BytesIO(png)).convert("RGB")


def test_every_picture_is_cut_to_the_slot_and_the_rest_is_white(store):
    wide, tall = _add((400, 100), (255, 0, 0)), _add((100, 400), (0, 0, 255))
    png = sheet.make(1, 2, "1:1", 256, "", [{"picture": wide}, {"picture": tall}], refsheet._open)
    im = _decode(png)
    w = 256
    gap, margin = round(w * 0.06), round(w * 0.08)
    assert im.size == (margin * 2 + 2 * w + gap, margin * 2 + w + round(max(12, round(w * 0.055)) * 1.9))
    assert im.getpixel((0, 0)) == (255, 255, 255)
    assert im.getpixel((margin + w // 2, margin + w // 2)) == (255, 0, 0)         # the middle of a wide picture fills the whole square
    assert im.getpixel((margin + 2, margin + 2)) == (255, 0, 0) and im.getpixel((margin + w - 3, margin + w - 3)) == (255, 0, 0)
    assert im.getpixel((margin + w + gap + w // 2, margin + w // 2)) == (0, 0, 255)


def _ink(im, box):
    return any(sum(im.getpixel((x, y))) < 200 for x in range(box[0], box[2]) for y in range(box[1], box[3]))


def test_a_label_sits_below_its_slot_even_when_the_slot_is_empty(store):
    pic = _add((64, 64), (0, 200, 0))
    plain = _decode(sheet.make(1, 2, "1:1", 256, "", [{"picture": pic}, {}], refsheet._open))
    drawn = _decode(sheet.make(1, 2, "1:1", 256, "", [{"picture": pic, "label": "front"}, {"label": "back"}], refsheet._open))
    margin, w, gap = 20, 256, 15
    for x in (margin, margin + w + gap):                                    # both slots' label strips
        strip = (x, margin + w + 2, x + w, drawn.size[1])
        assert not _ink(plain, strip) and _ink(drawn, strip)


def test_the_title_is_in_the_top_left_corner(store):
    im = _decode(sheet.make(1, 1, "1:1", 256, "Hero", [], refsheet._open))
    assert _ink(im, (20, 20, 200, 60)) and not _ink(im, (im.size[0] // 2, 0, im.size[0], 60))


def test_a_long_label_is_cut_to_the_slot_width(store):
    from PIL import ImageDraw
    d = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    text, font = sheet._fit(d, "word " * 60, 28, 200, set())
    assert text.endswith("…") and d.textlength(text, font=font) <= 200


@pytest.mark.parametrize("bad", [
    dict(rows=0), dict(cols=13), dict(rows=True), dict(width=64), dict(width=2000), dict(shape="5:4"), dict(rows=12, cols=12),
])
def test_a_bad_request_is_refused_by_name(bad):
    args = dict(rows=2, cols=2, shape="1:1", width=512, slots=[]) | bad
    with pytest.raises(ValueError):
        sheet.check(args["rows"], args["cols"], args["shape"], args["width"], args["slots"])


def test_too_many_slots_and_a_huge_sheet_are_refused():
    with pytest.raises(ValueError, match="at most 4"):
        sheet.check(2, 2, "1:1", 512, [{}] * 5)
    with pytest.raises(ValueError, match="pixels"):
        sheet.make(6, 6, "9:16", 1024, "", [], lambda m: None)


def test_the_route_saves_the_sheet_to_the_bin_and_names_pictures_it_could_not_read(store):
    ok = _add((50, 50), (9, 9, 9))
    table = {}

    class T:
        def post(self, path): return lambda fn: table.setdefault(path, fn)
        def get(self, path): return lambda fn: table.setdefault(path, fn)
    refsheet.register(T(), "")

    def ask(body):
        class R:
            async def json(self): return body
        import json
        resp = asyncio.run(table["/api/m/refsheet/make"](R()))
        return {"status": resp.status, **json.loads(resp.text)}

    got = ask({"rows": 1, "cols": 2, "format": "4:3", "width": 256, "title": "Mara", "slots": [{"picture": ok, "label": "front"}, {"picture": "ffffffffffff", "label": "gone"}]})
    assert got["status"] == 200 and got["missing"] == ["gone"]
    item = media.get(got["media"]["id"])
    assert item["kind"] == "image" and item["name"] == "Mara.png" and _decode(media.path_for(item["id"]).read_bytes()).size[0] > 512
    assert ask({"rows": 99})["status"] == 400 and ask("nope")["status"] == 400
    assert [m["id"] for m in media.listing()].count(item["id"]) == 1


def test_a_video_or_sound_in_a_slot_is_an_empty_slot(store):
    vid = media.save_upload("clip.mp4", b"not really a video")["id"]
    assert refsheet._open(vid) is None


def test_a_see_through_picture_shows_white_where_it_is_see_through():
    img = Image.new("RGBA", (40, 40), (255, 0, 0, 0))
    img.paste((0, 0, 255, 255), (0, 0, 20, 40))
    got = sheet.cover(img, (40, 40))
    assert got.getpixel((30, 20)) == (255, 255, 255) and got.getpixel((5, 20)) == (0, 0, 255)


def test_a_16_bit_grey_picture_keeps_its_tones():
    import numpy as np
    arr = np.array([[0, 32768], [65535, 16384]], dtype=np.uint16)
    got = sheet.cover(Image.fromarray(arr), (2, 2))
    px = [got.getpixel((x, y))[0] for y in (0, 1) for x in (0, 1)]
    assert px[0] == 0 and 120 <= px[1] <= 135 and px[2] == 255 and 60 <= px[3] <= 68


def test_a_dark_16_bit_picture_stays_dark():
    import numpy as np
    arr = np.array([[0, 100], [200, 256]], dtype=np.uint16)
    got = sheet.cover(Image.fromarray(arr), (2, 2))
    assert max(got.getpixel((x, y))[0] for y in (0, 1) for x in (0, 1)) <= 2


def test_float_grey_with_a_missing_value_and_16_bit_grey_keep_their_tones():
    import numpy as np
    nan = sheet.cover(Image.fromarray(np.array([[np.nan, 0.5], [1.0, 0.25]], dtype=np.float32)), (2, 2))
    assert nan.getpixel((0, 1))[0] == 255 and nan.getpixel((0, 0))[0] == 0
    big = sheet.cover(Image.fromarray(np.array([[0.0, 500.0], [1000.0, 250.0]], dtype=np.float32)), (2, 2))
    assert big.getpixel((0, 1))[0] == 255 and 120 <= big.getpixel((1, 0))[0] <= 135
    dim = sheet.cover(Image.fromarray(np.array([[0, 100], [200, 255]], dtype=np.uint16)), (2, 2))
    assert max(dim.getpixel((x, y))[0] for y in (0, 1) for x in (0, 1)) <= 2, "a 16-bit picture is read as 16 bits, whatever its brightest value"


def test_large_pictures_are_kept_at_slot_size_and_a_slash_in_the_title_stays_in_the_name(store, monkeypatch):
    big = [_add((1200, 900), (10 * i, 0, 0)) for i in range(3)]
    held, real = [], refsheet._open
    monkeypatch.setattr(refsheet, "_open", lambda *a: held.append(real(*a)) or held[-1])
    entry, missing, unread = refsheet.build({"rows": 1, "cols": 3, "width": 128, "title": "Front / side", "slots": [{"picture": p} for p in big]})
    assert [im.size for im in held] == [(128, 128)] * 3 and missing == [] and unread == []
    assert entry["name"] == "Front - side.png"


def test_labels_in_any_script_are_drawn_and_what_no_font_has_is_named(monkeypatch):
    import pytest
    from shared import fonts
    word = "Привет \u2013 é"
    font, missing = fonts.plain(word, 24)
    if missing:
        pytest.skip("no font with these letters on this computer")
    unread = set()
    page = sheet.make(1, 1, "1:1", 256, word, [{"label": word}], lambda _p: None, unread)
    assert unread == set() and not fonts.lacks(font, word)
    monkeypatch.setattr(fonts, "WIDE", [])
    boxes = sheet.make(1, 1, "1:1", 256, word, [{"label": word}], lambda _p: None, unread)
    assert "П" in unread and page != boxes
