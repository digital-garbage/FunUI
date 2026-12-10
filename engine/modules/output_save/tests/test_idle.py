from engine.modules.output_save import server


def test_default_settings_are_idle_and_any_change_is_not():
    assert server.idle({})
    assert server.idle({"encoder": "auto", "codec": "h264", "quality": "high", "saturation": 1.0, "watermark": "off"})
    for changed in ({"saturation": 1.2}, {"codec": "h265"}, {"quality": "maximum"}, {"encoder": "cpu"}, {"smoothing": "light"},
                    {"watermark": "text"}, {"auto_contrast": True}):
        assert not server.idle(changed)


def test_an_idle_module_does_not_make_a_station_busy():
    from backend.modules import Stations
    st = object.__new__(Stations)
    st.steps = [("post", "output_save", None, {}), ("decode", "decode_vae", None, {})]
    st.idle = {"output_save": server.idle}
    assert st.has("post") and not st.busy("post", "save")
    st.steps[0] = ("post", "output_save", None, {"saturation": 1.3})
    assert st.busy("post", "save")
    st.steps.append(("save", "other", None, {}))
    st.steps[0] = ("post", "output_save", None, {})
    assert st.busy("post", "save")                       # a module that cannot say it is idle counts as busy


def test_a_streamed_clip_keeps_the_first_chunks_look_on_every_chunk():
    import types
    import torch
    state = {}
    dark, bright = torch.full((4, 8, 8, 3), 0.2), torch.full((4, 8, 8, 3), 0.8)
    dark[0, 0, 0] = 0.0
    bright[0, 0, 0] = 1.0
    outs = []
    for i, pics in enumerate((dark, bright)):
        values = {"pictures": pics, "chunk": i, "stream": state}
        run = types.SimpleNamespace(settings={"auto_brightness": True}, learned={}, values=values, note=lambda t: None)
        server.post(run)
        outs.append(values["pictures"])
    assert "look" in state
    expected = server.apply(bright, {"auto_brightness": True}, None, state["look"])
    assert torch.allclose(outs[1], expected)
