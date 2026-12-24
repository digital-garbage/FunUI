import numpy as np
import pytest
import torch

from backend.hooks import RunHooks
from backend.modules import ModuleRun
from client import learning
from engine.modules.output_save import client as part, server


def clip():
    g = torch.Generator().manual_seed(0)
    return torch.rand(6, 32, 48, 3, generator=g) * 0.5 + 0.2


def test_neutral_settings_leave_the_clip_alone():
    v = {"pictures": clip()}
    before = v["pictures"]
    server.post(ModuleRun("output_save", {}, RunHooks(), None, values=v))
    assert v["pictures"] is before


def test_contrast_brightness_saturation_and_smoothing_change_the_picture_in_range():
    images = clip()
    out = server.apply(images, {"auto_contrast": True, "auto_brightness": True, "saturation": 0.5, "smoothing": "strong"})
    assert out.shape == images.shape and float(out.min()) >= 0.0 and float(out.max()) <= 1.0 and not torch.allclose(out, images)
    grey = server.apply(images, {"saturation": 0.0})
    assert torch.allclose(grey[..., 0], grey[..., 1], atol=1e-5)


def test_a_text_watermark_marks_only_its_corner_and_an_empty_one_is_refused():
    images = clip()
    out = server.apply(images, {"watermark": "text", "watermark_text": "FunUI", "watermark_size": 30.0, "watermark_opacity": 1.0,
                                "watermark_corner": "bottom-right", "watermark_margin": 5.0, "watermark_colour": "#ffffff"})
    diff = (out != images).any(dim=-1).any(dim=0)
    ys, xs = diff.nonzero(as_tuple=True)
    assert len(ys) > 0 and int(ys.min()) > images.shape[1] // 2 and int(xs.min()) > images.shape[2] // 2
    with pytest.raises(ValueError):
        server.apply(images, {"watermark": "text", "watermark_text": " "})


def test_a_picture_watermark_travels_from_the_client(tmp_path):
    from PIL import Image
    path = tmp_path / "mark.png"
    arr = np.zeros((10, 20, 4), np.uint8)
    arr[..., 0], arr[..., 3] = 255, 255
    Image.fromarray(arr, "RGBA").save(path)
    settings = {"watermark": "picture", "watermark_picture": str(path), "watermark_opacity": 1.0, "watermark_size": 25.0}
    got, _ = part.prepare(learning.PrepareRun("output_save", settings, None))
    assert "picture" in got
    v = {"pictures": clip()}
    server.post(ModuleRun("output_save", settings, RunHooks(), None, values=v, learned=got))
    assert not torch.allclose(v["pictures"], clip())
    run = learning.PrepareRun("output_save", {"watermark": "picture", "watermark_picture": ""}, None)
    assert part.prepare(run) == ({}, {}) and "no watermark" in run.notes[0]


@pytest.mark.parametrize("settings", [{"watermark": "picture"}, {"watermark": "text", "watermark_text": " "}])
def test_a_mark_with_nothing_to_draw_costs_neither_the_video_nor_the_other_settings(settings):
    v = {"pictures": clip()}
    run = ModuleRun("output_save", {**settings, "saturation": 0.0, "codec": "h265"}, RunHooks(), None, values=v)
    server.post(run)
    assert v["encode"]["codec"] == "h265" and torch.allclose(v["pictures"], server.apply(clip(), {"saturation": 0.0}))
    assert any("no watermark" in n for n in run.notes)


def test_the_frames_are_handed_over_before_they_are_changed_and_only_then():
    kept = []
    v = {"pictures": clip(), "keep_clean": kept.append}
    server.post(ModuleRun("output_save", {"saturation": 0.0}, RunHooks(), None, values=v))
    assert len(kept) == 1 and torch.equal(kept[0], clip()) and "keep_clean" not in v
    v = {"pictures": clip(), "keep_clean": kept.append}
    server.post(ModuleRun("output_save", {}, RunHooks(), None, values=v))
    assert len(kept) == 1, "an untouched video needs no second file"


def test_a_picture_chosen_in_settings_is_read_from_the_kept_media(tmp_path, monkeypatch):
    from PIL import Image
    from core import config, media
    monkeypatch.setattr(config, "MEDIA_DIR", tmp_path)
    shot = tmp_path / "src.png"
    Image.fromarray(np.full((8, 8, 4), 255, np.uint8), "RGBA").save(shot)
    kept = media.save_upload("mark.png", shot.read_bytes())
    got, _ = part.prepare(learning.PrepareRun("output_save", {"watermark": "picture", "watermark_picture": f"media:{kept['id']}"}, None))
    assert "picture" in got
    run = learning.PrepareRun("output_save", {"watermark": "picture", "watermark_picture": "media:" + "0" * 12}, None)
    assert part.prepare(run) == ({}, {}) and "choose it again" in run.notes[0]


def test_a_streamed_look_is_measured_on_the_first_chunk_that_has_frames():
    import types
    from engine.modules.output_save import server as save
    values = {"auto_contrast": True, "auto_brightness": False}
    state, dull = {}, torch.linspace(0.4, 0.6, 4 * 16 * 16 * 3).reshape(4, 16, 16, 3)
    run = lambda pictures, chunk: types.SimpleNamespace(settings=values, note=lambda text: None, ctx=None, learned=None,      # noqa: E731
                                                        values={"pictures": pictures, "chunk": chunk, "stream": state, "fps": 24})
    save.post(run(dull[:0], 0))                                 # Cut opening took all of it
    assert not state.get("look")
    second = run(dull, 1)
    save.post(second)
    assert state["look"]["lo"] > 0.1 and float(second.values["pictures"].max()) > float(dull.max()) + 0.02
    kept = state["look"]
    save.post(run(torch.rand(4, 16, 16, 3), 2))
    assert state["look"] is kept


def test_a_watermark_with_characters_no_font_has_says_so(monkeypatch):
    from shared import fonts
    settings = {"watermark": "text", "watermark_text": "Fox \U0001f98a"}
    monkeypatch.setattr(fonts, "WIDE", [])
    run = ModuleRun("output_save", settings, RunHooks(), None, values={"pictures": clip()})
    server.post(run)
    assert any("\U0001f98a" in n and "empty boxes" in n for n in run.notes)
    plain = ModuleRun("output_save", {**settings, "watermark_text": "Fox"}, RunHooks(), None, values={"pictures": clip()})
    server.post(plain)
    assert not any("empty boxes" in n for n in plain.notes)
