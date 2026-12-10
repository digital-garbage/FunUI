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
