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
    with pytest.raises(LookupError):
        part.prepare(learning.PrepareRun("output_save", {"watermark": "picture", "watermark_picture": ""}, None))


def test_a_picture_chosen_in_settings_is_read_from_the_kept_media(tmp_path, monkeypatch):
    from PIL import Image
    from core import config, media
    monkeypatch.setattr(config, "MEDIA_DIR", tmp_path)
    shot = tmp_path / "src.png"
    Image.fromarray(np.full((8, 8, 4), 255, np.uint8), "RGBA").save(shot)
    kept = media.save_upload("mark.png", shot.read_bytes())
    got, _ = part.prepare(learning.PrepareRun("output_save", {"watermark": "picture", "watermark_picture": f"media:{kept['id']}"}, None))
    assert "picture" in got
    with pytest.raises(LookupError, match="choose it again"):
        part.prepare(learning.PrepareRun("output_save", {"watermark": "picture", "watermark_picture": "media:" + "0" * 12}, None))
