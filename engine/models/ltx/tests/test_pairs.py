"""The features that work inside LTX, two at a time, on the tiny model of test_run: the run finishes, nothing gives up on the way, and each
of the two still does something beside the other. MiniMax H3 has its own pairs in engine/tests/test_features_in_pairs.py."""

import itertools
import types

import pytest
import torch
from safetensors.torch import save_file

from client import catalog, learning, stations, taste
from engine.models import ltx
from engine.models.ltx import dit
from engine.tests.test_features_in_pairs import LEFT_OUT, ran_through

from .test_run import OWN, made, pinned, pytestmark, request, run  # noqa: F401 -- the fixture and the ffmpeg check are used by name

ON = {"enabled": True}
FEATURES = {
    "start picture": {"media": {"source_image": {"shade": 250}}},
    "last frame": {"media": {"last_image": {"shade": 20}}},
    "guide frame": {"media": {"guide_1": {"shade": 120, "at": 0.3, "strength": 0.8}}},
    "guidance": {"sampling": {"cfg": 3.0}},
    "consistency sampler": {"sampling": {"sampler": "h3_detail"}},
    "attention_steering forced": {"attention_steering": {**ON, "force": True, "force_prompt": 0.5, "force_previous": 1.0, "force_sound": -0.5}},
    "attention_steering learned": {"attention_steering": ON},
    "prompt reader": {"attention_steering": {**ON, "reader_adapter": True}},
    "motion adapter": {"attention_steering": {**ON, "motion_adapter": True}},
    "ideas add": {"ideas": {**ON, "use": "add"}},
    "ideas only": {"ideas": {**ON, "use": "only"}},
    "ideas exaggerate": {"ideas": {**ON, "use": "exaggerate"}},
    "ideas switch": {"ideas": {**ON, "use": "switch", "first": "prompt", "switch_at": 0.5}},
    "ideas beside": {"ideas": {**ON, "use": "beside"}},
    "lora": {"module.lora": {"file_1": "$lora"}},
    "two_stage": {"two_stage": {**ON, "size": 0.5, "steps": 2, "refine_steps": 2}},
}


@pytest.fixture(scope="module")
def pairs(made, tmp_path_factory):  # noqa: F811
    """clip(*names): one run of these features together, kept, as what went in and out of the model at its last call."""
    runner, _assets, caps = made
    folder = runner.library.own / "loras"
    folder.mkdir(exist_ok=True)
    g, name = torch.Generator().manual_seed(8), "diffusion_model.transformer_blocks.1.attn1.to_q"
    save_file({f"{name}.lora_A.weight": torch.randn(2, 32, generator=g), f"{name}.lora_B.weight": torch.randn(32, 2, generator=g)}, folder / "pairs.safetensors")
    runner.library.scan()
    runner.library.hash_all()
    listed = {**caps, "models": runner.library.listing()}
    lora = next(m["sha256"] for m in listed["models"] if m["name"] == "pairs.safetensors")
    kept, seen, real = {}, [], dit.LTXAVModel.forward

    def spy(self, video, audio, *a, **kw):
        out = real(self, video, audio, *a, **kw)
        seen[:] = [x.float().clone() for x in (video, audio, *out[:2])]
        return out

    def clip(*names):
        if names in kept:
            return kept[names]
        given, media = {"size": {"width": 128, "height": 128, "length": 17}, "prompt": {"negative": "the quiet sea"}, "sampling": {"steps": 4}}, {}
        for feature in names:
            for slot, values in FEATURES[feature].items():
                if slot == "media":
                    media.update({role: pinned(made, name=f"{role}.png", **picture) for role, picture in values.items()})
                else:
                    given[slot] = {**given.get(slot, {}), **{k: lora if v == "$lora" else v for k, v in values.items()}}
        manifest = request(listed, **given)
        manifest["inputs"]["media"] = media
        manifest, _pending, said = learning.prepare(manifest)
        if "ideas" in given:
            manifest["learned"]["ideas"] = {"ideas": {"own": OWN}}
        job = run(made, manifest)[2]
        kept[names] = types.SimpleNamespace(latents=list(seen), notes=job.notes + said)
        return kept[names]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(taste, "ROOT", tmp_path_factory.mktemp("pairs"))
        patch.setattr(dit.LTXAVModel, "forward", spy)
        yield clip


def same(a, b):
    return all(x.shape == y.shape and torch.equal(x, y) for x, y in zip(a.latents, b.latents))


def together(one, other):
    return not set(FEATURES[one]) & set(FEATURES[other]) - {"media", "sampling"}


@pytest.mark.parametrize("name", FEATURES)
def test_each_feature_acts_on_the_tiny_model(pairs, name):
    ran_through(pairs(name))
    acted = not same(pairs(name), pairs())
    assert acted, pairs(name).notes


@pytest.mark.parametrize("one, other", [p for p in itertools.combinations(FEATURES, 2) if together(*p)])
def test_two_features_work_together(pairs, one, other):
    clip = pairs(one, other)
    ran_through(clip)
    for alone, beside in ((one, other), (other, one)):
        acted = not same(clip, pairs(alone))
        assert acted, f"{beside} did nothing beside {alone}: {clip.notes}"



def test_the_adapters_act_beside_what_steering_already_does(pairs):
    plain = pairs("attention_steering learned")
    for name, said in (("prompt reader", "reader adapter"), ("motion adapter", "motion adapter 4/4 steps changed")):
        clip = pairs(name)
        assert not same(clip, plain) and any("Steering applied" in n and said in n for n in clip.notes), clip.notes


@pytest.mark.parametrize("more", [(), ("attention_steering forced",), ("motion adapter",), ("prompt reader",), ("guidance",)])
def test_a_suggestion_at_full_strength_in_every_step_is_the_clip_with_ideas_added(pairs, monkeypatch, more):
    monkeypatch.setitem(FEATURES, "whole", {"ideas": {**ON, "use": "beside", "beside": 1.0, "beside_steps": 8}})
    whole = pairs("whole", *more)
    ran_through(whole)
    assert same(whole, pairs("ideas add", *more)) and not same(whole, pairs(*more))


def test_switching_reaches_the_model_whatever_its_number_format_and_with_guidance(pairs, monkeypatch):
    """The words are copied into the clip's number format on the way, so nothing may look for them by identity."""
    monkeypatch.setitem(FEATURES, "late", {"ideas": {**ON, "use": "switch", "first": "ideas", "switch_at": 0.25}})
    assert not same(pairs("late", "guidance"), pairs("ideas only", "guidance"))


def test_every_feature_ltx_offers_has_its_pairs():
    found = stations.modules({"modules": sorted(catalog.module_decls())})
    inside = {i for i, d in found.items() if d.station in ("load", "prepare", "sample", "decode") and set(d.requires) <= set(ltx.TRAITS)}
    listed = {m.removeprefix("module.") for f in FEATURES.values() for m in f}
    missing = inside - listed - set(LEFT_OUT) - stations.HIDDEN_MODIFIERS
    assert not missing
