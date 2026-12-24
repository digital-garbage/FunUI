"""The plan compiler, on fixture projects and fixture modules: no model, no torch."""

import copy

import pytest

from shared import manifest, vocab
from shared.compiler import compile_plan
from shared.contract import validate, validate_model

H = "a" * 64


def model(**over):
    decl = {
        "contract": vocab.CONTRACT_VERSION, "family": "sd15", "title": "SD 1.5",
        "traits": ["unet"], "components": ["denoiser", "text_encoder", "vae"], "outputs": ["picture"],
        "baseline": {"needs": ["prompt", "size"], "defaults": {"fps": 24}},
        "modes": {"i2i": {"title": "Picture to picture", "adds": ["source_image"]}},
    }
    decl.update(over)
    return validate_model(decl)


def module(mid, station="sample", **over):
    decl = {"contract": vocab.CONTRACT_VERSION, "id": mid, "title": mid.title(), "side": "server", "station": station}
    decl.update(over)
    return validate(decl)


def switched(mid, station="sample", default=True, **over):
    return module(mid, station, mount="generation.sampling", switch="enabled",
                  settings={"enabled": {"type": "bool", "default": default, "label": "On"}}, **over)


def project(**over):
    p = {
        "model": {"family": "sd15", "mode": "baseline",
                  "files": {"denoiser": {"name": "m.safetensors", "sha256": H},
                            "text_encoder": {"name": "m.safetensors", "sha256": H},
                            "vae": {"name": "m.safetensors", "sha256": H}}},
        "prompt": "a red bicycle", "size": {"width": 512, "height": 512, "length": 1, "fps": 24},
        "seed": 7, "sampling": {"steps": 20, "sampler": "euler", "scheduler": "normal"},
    }
    p.update(over)
    return p


def server(modules=(), **over):
    s = {"backend_version": "6.0.0-dev", "families": ["sd15"], "modules": list(modules), "providers": {}}
    s.update(over)
    return s


MODELS = {"sd15": model()}


def test_floor_alone_makes_a_valid_manifest():
    plan = compile_plan(project(), [], MODELS, server())
    assert plan.ok, plan.refusals
    assert plan.steps == []
    assert manifest.check(plan.manifest) == []
    assert plan.manifest["outputs"] == ["picture"]


def test_same_input_same_manifest_and_id():
    a = compile_plan(project(), [switched("x")], MODELS, server(["x"]))
    b = compile_plan(copy.deepcopy(project()), [switched("x")], MODELS, server(["x"]))
    assert manifest.job_id(a.manifest) == manifest.job_id(b.manifest)


@pytest.mark.parametrize("change, said", [
    ({"model": {}}, "No model is picked"),
    ({"prompt": "   "}, "prompt is empty"),
    ({"size": {"width": 0, "height": 512, "length": 1}}, "width"),
    ({"model": {"family": "nope"}}, "does not know"),
])
def test_missing_floor_input_refuses_and_names_it(change, said):
    plan = compile_plan(project(**change), [], MODELS, server())
    assert not plan.ok
    assert any(said in r for r in plan.refusals), plan.refusals


def test_missing_component_file_is_named():
    p = project()
    del p["model"]["files"]["vae"]
    plan = compile_plan(p, [], MODELS, server())
    assert any("VAE file" in r for r in plan.refusals)


def test_server_without_the_family_refuses():
    plan = compile_plan(project(), [], MODELS, server(families=[]))
    assert any("does not have that model family" in r for r in plan.refusals)


def test_mode_needs_its_input():
    p = project()
    p["model"]["mode"] = "i2i"
    plan = compile_plan(p, [], MODELS, server())
    assert any("source image" in r for r in plan.refusals)
    p["media"] = {"source_image": [{"sha256": H, "name": "a.png"}]}
    assert compile_plan(p, [], MODELS, server()).ok


def test_switched_off_module_is_inactive_not_an_error():
    plan = compile_plan(project(), [switched("x", default=False)], MODELS, server(["x"]))
    assert plan.ok
    assert ("x", "switched off") in plan.inactive
    assert "x" not in plan.manifest["settings"]


def test_bad_value_in_a_switched_off_module_stops_nothing():
    m = module("x", mount="m", switch="enabled", settings={
        "enabled": {"type": "bool", "default": False, "label": "On"},
        "amount": {"type": "float", "default": 0.5, "min": 0.0, "max": 1.0, "label": "Amount"}})
    plan = compile_plan(project(settings={"x": {"amount": 9.0}}), [m], MODELS, server(["x"]))
    assert plan.ok, plan.refusals


def test_bad_value_in_a_module_that_is_on_refuses():
    m = module("x", mount="m", settings={"amount": {"type": "float", "default": 0.5, "min": 0.0, "max": 1.0, "label": "A"}})
    plan = compile_plan(project(settings={"x": {"amount": 9.0}}), [m], MODELS, server(["x"]))
    assert not plan.ok and any("above its maximum" in r for r in plan.refusals)


def test_module_not_on_the_server_is_inactive():
    plan = compile_plan(project(), [switched("x")], MODELS, server([]))
    assert plan.ok and ("x", "not installed on the server") in plan.inactive


def test_module_for_another_model_is_hidden():
    plan = compile_plan(project(), [switched("x", requires=["audio_stream"])], MODELS, server(["x"]))
    assert plan.ok and plan.hidden and plan.hidden[0][0] == "x"


def test_client_module_never_joins_the_plan():
    m = validate({"contract": 2, "id": "ui", "title": "Ui", "side": "client"})
    plan = compile_plan(project(), [m], MODELS, server(["ui"]))
    assert plan.steps == [] and not plan.inactive


def test_reader_without_a_writer_is_inactive_and_strands_its_dependants():
    a = switched("a", station="prepare", reads=["a_src.thing"], writes=["a.out"])
    b = switched("b", station="sample", reads=["a.out"])
    plan = compile_plan(project(), [a, b], MODELS, server(["a", "b"]))
    assert plan.ok
    assert {m for m, _ in plan.inactive} == {"a", "b"}


def test_reading_a_value_made_only_later_is_inactive():
    m = switched("x", station="prepare", reads=["samples"])
    plan = compile_plan(project(), [m], MODELS, server(["x"]))
    assert plan.ok and plan.inactive[0][0] == "x"


def test_picture_model_has_no_video_to_read():
    m = switched("x", station="post", reads=["video"])
    plan = compile_plan(project(), [m], MODELS, server(["x"]))
    assert plan.inactive and plan.inactive[0][0] == "x"


def test_writer_runs_before_reader_whatever_the_names():
    w = switched("zz", station="prepare", writes=["cond"])
    r = switched("aa", station="prepare", reads=["cond"])
    plan = compile_plan(project(), [r, w], MODELS, server(["aa", "zz"]))
    assert plan.steps == [("prepare", "zz"), ("prepare", "aa")]


def test_two_writers_without_order_are_refused_with_both_names():
    a = switched("a", station="prepare", writes=["cond"])
    b = switched("b", station="prepare", writes=["cond"])
    plan = compile_plan(project(), [a, b], MODELS, server(["a", "b"]))
    assert not plan.ok
    assert any("A and B both change cond" in r for r in plan.refusals)


def test_two_writers_with_order_are_fine():
    a = switched("a", station="prepare", writes=["cond"])
    b = switched("b", station="prepare", writes=["cond"], after=["a"])
    plan = compile_plan(project(), [b, a], MODELS, server(["a", "b"]))
    assert plan.ok and plan.steps == [("prepare", "a"), ("prepare", "b")]


def test_a_circle_is_refused():
    a = switched("a", after=["b"])
    b = switched("b", after=["a"])
    plan = compile_plan(project(), [a, b], MODELS, server(["a", "b"]))
    assert any("circle" in r for r in plan.refusals)


def test_after_a_module_at_a_later_station_is_refused():
    a = switched("a", station="prepare", after=["b"])
    b = switched("b", station="sample")
    plan = compile_plan(project(), [a, b], MODELS, server(["a", "b"]))
    assert any("later station" in r for r in plan.refusals)


def test_stations_keep_their_order():
    late = switched("a", station="decode")
    early = switched("z", station="prepare")
    plan = compile_plan(project(), [late, early], MODELS, server(["a", "z"]))
    assert [s for s, _ in plan.steps] == ["prepare", "decode"]


def test_hook_chain_follows_run_order():
    a = switched("a", hooks=["model_call"], after=["b"])
    b = switched("b", hooks=["model_call", "schedule"])
    plan = compile_plan(project(), [a, b], MODELS, server(["a", "b"]))
    assert plan.hooks == {"model_call": ["b", "a"], "schedule": ["b"]}


def test_uses_needs_a_provider_that_takes_part():
    user = switched("user", uses=["thing"])
    giver = switched("giver", provides=["thing"], default=False)
    plan = compile_plan(project(), [user, giver], MODELS, server(["user", "giver"]))
    assert ("user", "needs thing, which no taking-part module offers") in plan.inactive
    plan = compile_plan(project(settings={"giver": {"enabled": True}}), [user, giver], MODELS, server(["user", "giver"]))
    assert ("sample", "user") in plan.steps


def test_unknown_saved_setting_is_skipped_and_said():
    plan = compile_plan(project(settings={"x": {"gone": 1}}), [switched("x")], MODELS, server(["x"]))
    assert plan.ok and any("gone" in n for n in plan.notes)


def test_missing_provider_falls_back_and_says_so():
    plan = compile_plan(project(providers={"attention": "sage"}), [], MODELS, server())
    assert plan.providers["attention"] == "sdpa"
    assert any("sage" in n for n in plan.notes)
    plan = compile_plan(project(providers={"attention": "sage"}), [], MODELS, server(providers={"attention": ["sage"]}))
    assert plan.providers["attention"] == "sage"


def test_settings_are_fully_resolved_in_the_manifest():
    m = module("x", mount="m", settings={"amount": {"type": "float", "default": 0.5, "label": "A"},
                                         "mode": {"type": "enum", "default": "a", "label": "M",
                                                  "options": [{"value": "a", "label": "A"}, {"value": "b", "label": "B"}]}})
    plan = compile_plan(project(settings={"x": {"mode": "b"}}), [m], MODELS, server(["x"]))
    assert plan.manifest["settings"]["x"] == {"amount": 0.5, "mode": "b"}


def _with_file(optional):
    spec = {"type": "model", "kind": "lora", "default": "", "label": "F", **({"optional": True} if optional else {})}
    return module("x", mount="m", switch="enabled",
                  settings={"enabled": {"type": "bool", "default": True, "label": "On"}, "file": spec})


def test_a_module_whose_file_is_optional_runs_without_one_and_one_with_no_switch_is_left_out():
    plan = compile_plan(project(), [_with_file(True)], MODELS, server(["x"]))
    assert "x" in plan.manifest["settings"] and not [i for i in plan.inactive if i[0] == "x"]
    m = module("x", mount="m", settings={"file": {"type": "model", "kind": "lora", "default": "", "label": "F"}})          # no switch: with no file it is simply not used
    plan = compile_plan(project(), [m], MODELS, server(["x"]))
    assert ("x", "no file picked") in plan.inactive and plan.ok


def test_a_choice_saved_as_text_for_a_numeric_option_is_that_option():
    from shared.settings import check_values
    settings = {"count": {"type": "enum", "default": 1, "label": "How many", "options": [{"value": n, "label": str(n)} for n in (1, 2, 3)]}}
    clean, problems, notes = check_values("lora", settings, {"count": "2"})
    assert clean["count"] == 2 and not problems and not notes


@pytest.mark.parametrize("key,value", [("size", [1, 2]), ("media", "x"), ("sampling", "x"), ("providers", "x"), ("model", "x")])
def test_a_project_of_the_wrong_shape_is_refused_not_a_crash(key, value):
    p = project()
    p[key] = value
    plan = compile_plan(p, [], MODELS, server())
    assert not plan.ok and plan.refusals


def test_a_media_item_without_a_hash_is_refused():
    p = project()
    p["media"] = {"source_image": [{"name": "a.png"}]}
    assert not compile_plan(p, [], MODELS, server()).ok


@pytest.mark.parametrize("text,ok", [("", False), ("abc", False), ("31-40", True), ("40", True), ("x,40", True)])
def test_a_block_list_that_names_no_block_is_refused_before_the_job(text, ok):
    m = module("x", "sample", mount="generation.sampling", switch="enabled", settings={
        "enabled": {"type": "bool", "default": False, "label": "On"},
        "blocks": {"type": "text", "model_blocks": True, "default": "31-40", "label": "Blocks", "when": {"enabled": True}}})
    plan = compile_plan(project(settings={"x": {"enabled": True, "blocks": text}}), [m], MODELS, server(["x"]))
    assert plan.ok is ok and (ok or "names no block" in plan.refusals[0])
    assert compile_plan(project(settings={"x": {"enabled": False, "blocks": text}}), [m], MODELS, server(["x"])).ok


def test_a_switched_on_part_without_its_file_is_said_before_the_run():
    on = compile_plan(project(settings={"x": {"enabled": True}}), [_with_file(False)], MODELS, server(["x"]))
    assert not on.ok and any("no file is picked for F" in r for r in on.refusals)
    off = compile_plan(project(settings={"x": {"enabled": False}}), [_with_file(False)], MODELS, server(["x"]))
    assert not any("no file" in r for r in off.refusals)


def test_a_required_text_that_is_empty_is_said_before_the_run_only_where_it_applies():
    m = module("x", mount="m", settings={
        "mark": {"type": "enum", "default": "off", "label": "M", "options": [{"value": "off", "label": "Off"}, {"value": "text", "label": "Text"}]},
        "words": {"type": "text", "default": "", "label": "W", "when": {"mark": "text"}, "required": "no text is written."}})
    said = lambda **v: compile_plan(project(settings={"x": v}), [m], MODELS, server(["x"])).refusals        # noqa: E731
    assert any("no text is written" in r for r in said(mark="text", words="  "))
    assert not said(mark="off") and not said(mark="text", words="Fox")


def test_two_modules_that_cannot_run_together_are_refused_with_the_way_out():
    mode = {"type": "enum", "default": "a", "label": "Mode", "options": [{"value": "a", "label": "A"}, {"value": "b", "label": "B"}]}
    on = {"type": "bool", "default": True, "label": "On"}
    one = module("one", mount="generation.sampling", switch="enabled", settings={"enabled": on, "mode": mode},
                 clashes=[{"with": "two", "when": {"mode": "b"}, "with_when": {"mode": ["b"]}, "say": "Switch One or Two off."}])
    two = module("two", mount="generation.sampling", switch="enabled", settings={"enabled": on, "mode": mode})
    both = [one, two]
    def said(**settings):  # noqa: E306
        return compile_plan(project(settings=settings), both, MODELS, server(["one", "two"])).refusals
    assert said(one={"mode": "b"}, two={"mode": "b"}) == ["Switch One or Two off."]
    assert not said(one={"mode": "a"}, two={"mode": "b"}) and not said(one={"mode": "b"}, two={"mode": "a"})
    assert not said(one={"mode": "b"}, two={"mode": "b", "enabled": False}), "switched off, it is in nobody's way"
    assert validate({"contract": vocab.CONTRACT_VERSION, **one.to_public()}).clashes == one.clashes
    with pytest.raises(Exception, match="CLASHES"):
        module("three", clashes=[{"with": "two"}])


def test_more_references_than_the_model_reads_are_refused_before_the_run():
    reader = {"sd15": model(traits=["unet", "references"], baseline={"needs": ["prompt", "size"], "defaults": {"references": {"image": 9, "video": 3, "audio": 0}}})}
    def said(*names):  # noqa: E306
        media = {f"reference_{i + 1}": [{"sha256": H, "name": n}] for i, n in enumerate(names)}
        return compile_plan(project(media=media), [], reader, server()).refusals
    assert not said("a.mp4", "b.mov", "c.webm", "d.png")
    assert said("a.mp4", "b.mp4", "c.mp4", "d.mp4") == ["SD 1.5 reads at most 3 clips as references in one scene, and this one has 4. Take 1 out."]
    assert said("a.wav") == ["SD 1.5 reads no sounds as references. Take it out."]


def test_saved_values_that_no_longer_fit_never_stop_a_run_and_typed_ones_do():
    from shared.settings import check_values
    options = lambda *names: [{"value": n, "label": n} for n in names]      # noqa: E731
    settings = {"method": {"type": "enum", "default": "plain", "options": options("plain", "file"), "renamed_options": {"old": "file"}},
                "file": {"type": "enum", "default": "a.pth", "options": options("a.pth"), "when": {"method": "file"}},
                "kept": {"type": "enum", "default": "", "keep_missing": True, "options": options("")},
                "amount": {"type": "float", "default": 0.5, "min": 0.0, "max": 1.0}}
    assert check_values("m", settings, {"method": "plain", "file": "gone.pth"})[0]["file"] == "a.pth"      # hidden by the other choice: said nowhere
    clean, problems, notes = check_values("m", settings, {"method": "file", "file": "gone.pth"})
    assert (clean["file"], problems, len(notes)) == ("a.pth", [], 1)
    assert check_values("m", settings, {"method": "old"})[0]["method"] == "file"
    clean, problems, notes = check_values("m", settings, {"kept": "gone.png"})
    assert (clean["kept"], problems, len(notes)) == ("gone.png", [], 1)
    clean, problems, notes = check_values("m", settings, {"amount": 9})
    assert clean["amount"] == 0.5 and len(problems) == 1


@pytest.mark.parametrize("role, runs", [("source_image", True), ("last_image", True), ("motion_context", False), ("reference_2", True), ("other", False)])
def test_a_shot_with_a_picture_needs_no_text(role, runs):
    plan = compile_plan(project(prompt="", media={role: [{"sha256": "a" * 64, "name": "p.png"}]}), [], MODELS, server())
    assert ("The prompt is empty." not in plan.refusals) == runs
