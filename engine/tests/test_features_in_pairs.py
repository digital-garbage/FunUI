"""Every feature that works inside the model, two at a time, on a whole tiny MiniMax H3: the run finishes, nothing gives up on the way, and
each of the two still does something beside the other. LTX has its own pairs in engine/models/ltx/tests/test_pairs.py."""

import importlib
import itertools
import sys
import types

import pytest
import torch
from safetensors.torch import save_file

from client import catalog, learning, stations, taste
from engine.models.h3 import server
from engine.modules.corrector.tests import test_corrector as corrector_files
from engine.modules.few_step.pi_h3.tests import test_pi_h3 as pi_files
from engine.modules.few_step.ptd.tests import test_ptd as ptd_files
from engine.modules.shot_memory import client as shot_memory
from engine.modules.shot_memory import server as shot_memory_server
from engine.modules.state_persistence import server as state_persistence

from . import tiny_h3

ON = {"enabled": True}
PROMPT = "a (red:1.5) fox runs over the fresh snow while the wind moves the tall trees behind it, " * 3 + "and then it stops"
OWN = [["scene", "a wooden boat"], ["scene", "a lighthouse"], ["action", "jumps over a log"], ["sound", "waves on rocks"]]
# The tiny clip is five blocks long: keeping those of the text and the sound would leave nothing to skip.
SLA = {**ON, "engine": "triton", "sparsity": 0.6, "protect_audio": False, "min_seq_len": 0, "dense_steps": "1"}

# name -> the settings that make it act on the tiny model, by module; "media" are the pictures the scene carries, "$name" a file of the bench.
# A module with ways of working that touch the model differently is here once for each.
FEATURES = {
    "start picture": {"media": {"source_image": "$start"}},
    "last frame": {"media": {"last_image": "$end"}},
    "reference": {"media": {"reference_1": "$reference"}},
    "attention_steering forced": {"attention_steering": {**ON, "force": True, "force_prompt": 1.0, "force_previous": 1.0}},
    "attention_steering interpretation": {"attention_steering": {**ON, "interpret": True, "motion_taste": True,
                                                            "favorites": True, "wide_interpret": True, "concepts": True, "reader_adapter": True, "motion_adapter": True, "evolve_chunks": True}},
    "attention_steering learned": {"attention_steering": ON},
    "block_repeat": {"block_repeat": {**ON, "blocks": "1"}},
    "codec_pruning": {"codec_pruning": ON, "media": {"reference_1": "$reference"}},
    "corrector": {"corrector": {**ON, "file": "$corrector"}},
    "few_step pi-H3": {"few_step": {**ON, "mode": "pi_h3", "pi_adapter": "$pi"}},
    "few_step PTD": {"few_step": {**ON, "mode": "ptd", "ptd_adapter": "$ptd"}},
    "few_step AnyFlow": {"few_step": {**ON, "mode": "anyflow", "anyflow_adapter": "$anyflow"}},
    "ideas add": {"ideas": {**ON, "use": "add"}},
    "ideas only": {"ideas": {**ON, "use": "only"}},
    "ideas exaggerate": {"ideas": {**ON, "use": "exaggerate"}},
    "ideas switch": {"ideas": {**ON, "use": "switch", "first": "prompt", "switch_at": 0.5}},
    "ideas beside": {"ideas": {**ON, "use": "beside"}},
    "lora": {"lora": {"file_1": "$lora"}},
    "shadow_negative": {"shadow_negative": ON},
    "sharpness": {"sharpness": {**ON, "amount": 1.0}},
    "shot_memory": {"shot_memory": {**ON, "mode": "manual"}},
    "sla": {"sla": SLA},
    "sla stabilized": {"sla": {**SLA, "stabilize_motion": True, "dense_steps": ""}},
    "state_persistence": {"state_persistence": ON},
    "streaming plain": {"streaming": ON},
    "streaming cached": {"streaming": {**ON, "motion_continuity": False, "cache": "on"}},
    "streaming mix": {"streaming": {**ON, "mode": "mix"}},
    "text_reading": {"text_reading": {**ON, "translator": 0.5, "early": 0.5, "middle": -0.5, "late": 0.5}},
    "text_reading understanding": {"text_reading": {**ON, "reading": "imagine", "memory": 0.5}},
    "trajectory_guidance": {"trajectory_guidance": {**ON, "strength": 0.2}},
    "two_stage": {"two_stage": {**ON, "steps": 2, "refine_steps": 2}},
    "two_stage growing": {"two_stage": {**ON, "finish_by": "c2s"}},
}

# Ways of working that need a model file of their own have no pairs either: Two stages with Steppe or a latent upscaler, SparkStreamer
# streaming, the Veda predictor of SLA. SLA's compiled kernel needs a CUDA card.
# The other modules of the model's stations, and why they have no pairs.
LEFT_OUT = {
    "compile_model": "needs a CUDA card",
    "fp16_accumulation": "needs a CUDA card",
    "full_control": "it only lifts limits, nothing is done to the model",
    "decode_vae": "it works after the model, on the finished latent",
    "prompt_enhancer": "it writes the prompt before the model reads it",
    "shot_camera": "it writes the prompt before the model reads it",
}
NOT_TOGETHER = {
    ("reference", "codec_pruning"): "Codec pruning works on a reference picture, so its own run has one",
    ("sla", "streaming mix"): "Mix Forcing runs an attention of its own and says so",
    ("sla stabilized", "streaming mix"): "Mix Forcing runs an attention of its own and says so",
}
REFUSED = {("streaming plain", "two_stage growing")}                     # the app says these two do not go together


def _anyflow_file(path, net):
    g = torch.Generator().manual_seed(3)
    made = {}
    for name, target in (("transformer_blocks.1.attn.to_out.0", net.blocks[1].attn.out_proj), ("transformer_blocks.2.attn.to_out.0", net.blocks[2].attn.out_proj),
                         ("proj_out.basis_proj", net.final_layer.video_out), ("audio_proj_out.basis_proj", net.final_layer.audio_out)):
        copies = 8 if "basis" in name else 1
        made[f"{name}.lora_A.weight"] = torch.randn(2, target.in_features, generator=g) * 0.2
        made[f"{name}.lora_B.weight"] = torch.randn(copies * target.out_features, 2, generator=g) * 0.2
    save_file(made, str(path), metadata={"horizon_steps": "4", "horizon_final_step_scale": "0.5", "horizon_basis": "triangular"})
    return path


def _lora_file(path, net):
    g, layer = torch.Generator().manual_seed(4), net.blocks[1].attn.out_proj
    save_file({"diffusion_model.blocks.1.attn.out_proj.lora_A.weight": torch.randn(2, layer.in_features, generator=g) * 0.3,
               "diffusion_model.blocks.1.attn.out_proj.lora_B.weight": torch.randn(layer.out_features, 2, generator=g) * 0.3}, str(path))
    return path


def _sparse_attention(q, k, v, lut, topk, block_q, block_k):
    """What the card's kernel computes, on the CPU. A block number past the end stops it, as it stops the card."""
    q, k, v = (x.transpose(1, 2) for x in (q, k, v))
    blocks = -(-k.shape[2] // block_k)
    assert 0 <= int(lut.min()) and int(lut.max()) < blocks, "a block number past the end of the sequence"
    allowed = torch.zeros(*lut.shape[:3], blocks, dtype=torch.bool).scatter_(-1, lut[..., :topk].long(), True)
    allowed = allowed.repeat_interleave(block_q, 2)[:, :, :q.shape[2]].repeat_interleave(block_k, 3)[..., :k.shape[2]]
    return torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=allowed).transpose(1, 2).contiguous()


def _triton_on_the_cpu(patch):
    from engine.modules.sla import core
    triton, language = types.ModuleType("triton"), types.ModuleType("triton.language")
    triton.jit, triton.language, language.constexpr = (lambda f: f), language, int
    name = "engine.modules.sla.block_map"
    patch.setitem(sys.modules, name, None)                                # so that the stand-in import is forgotten afterwards
    with pytest.MonkeyPatch.context() as reading:                         # the rest of the model must not find a Triton that cannot compile
        reading.setitem(sys.modules, "triton", triton)
        reading.setitem(sys.modules, "triton.language", language)
        patch.delitem(sys.modules, name)
        block_map = importlib.import_module(name)
    patch.setattr(block_map, "mean_pool", core._mean_pool_torch)
    kernel = types.ModuleType("engine.modules.sla.kernel")
    kernel.block_sparse_attention = _sparse_attention
    patch.setitem(sys.modules, kernel.__name__, kernel)
    patch.setattr(core, "triton_available", lambda: True)


def _reversals_in_noise(patch):
    """State persistence looks for a scene that falls back to an older look. Noise has none: every patch counts as staying in place and nearly any change as one."""
    def in_place(x, height, width, contrast):
        site = torch.arange(len(x) * height * width)
        return (site - height * width).clamp_min(0), site >= height * width

    patch.setattr(state_persistence, "_tracks", in_place)
    for name, value in (("SUDDEN", 0.5), ("CALM", 100.0), ("AGAIN", 100.0), ("NEARER", 10.0)):
        patch.setattr(state_persistence, name, value)


class Draws:
    """Shot memory's draw between a new shot and a liked one: always the liked one."""

    def __init__(self):
        self.next = 1.0

    def betavariate(self, *_):
        self.next /= 2
        return self.next


class Pairs:
    """The bench with its files, a few rated clips to learn from, and one run of each asked combination."""

    def __init__(self, root):
        self.bench, self.runs = tiny_h3.Bench(root / "assets"), {}
        self.files = {f"${n}": self.bench.add_picture(shade) for n, shade in (("start", 200), ("end", 40), ("reference", 120))}
        self.bench.clip(self.bench.request({}))                         # the adapter files are made to the model's own sizes
        model = self.bench.model()
        for name, kind, path in (("corrector", "corrector", self._corrector(root)), ("lora", "lora", _lora_file(root / "look.safetensors", model.denoiser)),
                                 ("anyflow", "lora", _anyflow_file(root / "anyflow.safetensors", model.denoiser)),
                                 ("ptd", "ptd_adapter", ptd_files.epfl_file(root, model)), ("pi", "pi_adapter", pi_files.make_file(root, model, lora=False))):
            self.files[f"${name}"] = self.bench.add_file(path, kind)
        for i in range(12):
            self._rated(f"rated{i}", "liked" if i % 2 else "disliked", i)
        for i, picture in enumerate(("start picture", "last frame", "reference")):          # Shot memory reuses shots of scenes with the same kind of picture
            self._rated(f"pictured{i}", "liked", i, picture)

    def _rated(self, name, rating, seed, *more):
        self._run(["attention_steering learned", "shot_memory", "trajectory_guidance", *more], name, seed=seed)
        taste.rate(name, rating)

    @staticmethod
    def _corrector(root):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(corrector_files, "KW", {**corrector_files.KW, "video_channels": 24, "text_dim": 24})
            return corrector_files.make_file(root)

    def _run(self, names, job="pair", seed=3):
        settings, media = {}, {}
        for name in names:
            for module, given in FEATURES[name].items():
                if module == "media":
                    media.update({role: self.files[f] for role, f in given.items()})
                else:
                    settings[module] = {k: self.files.get(v, v) if isinstance(v, str) else v for k, v in given.items()}
        manifest, pending, said = learning.prepare(self.bench.request(settings, PROMPT, media, seed=seed))
        if "ideas" in settings:
            manifest["learned"]["ideas"] = {"ideas": {"own": OWN}}
        clip = self.bench.clip(manifest, job)
        clip.notes += said
        learning.finish(job, pending, {"captures": clip.captures})
        return clip

    def clip(self, *names):
        """One run of these features together, kept: every pair is held against each of its two alone."""
        if names not in self.runs:
            self.runs[names] = self._run(names)
        return self.runs[names]


@pytest.fixture(scope="module")
def pairs(tmp_path_factory):
    from backend.sampling import judge
    with pytest.MonkeyPatch.context() as patch:
        root = tmp_path_factory.mktemp("pairs")
        patch.setattr(server, "H3", tiny_h3.TinyH3)
        patch.setattr(server, "mp4_bytes", lambda *a, **k: b"")
        patch.setattr(taste, "ROOT", root / "taste")
        patch.setattr(judge, "STEPS", 10)                               # enough to have a direction
        chosen = shot_memory.choose_parent
        patch.setattr(shot_memory_server, "CELL", 2)                    # a layout of the first of two stages must fit into 6x6
        patch.setattr(shot_memory, "choose_parent", lambda rows, cond, channels, _rng: chosen(rows, cond, channels, Draws()))
        _reversals_in_noise(patch)
        _triton_on_the_cpu(patch)
        yield Pairs(root)


def same(a, b):
    return len(a.latents) == len(b.latents) and all(x.shape == y.shape and torch.equal(x, y) for x, y in zip(a.latents, b.latents))


GAVE_UP = ("fail", "error", "stopped", "steering skipped", "not applied", "off this run", "never sparsified", "went on with")


def ran_through(clip):
    """The latents are numbers and no note says that something was given up. Notes on saving the file are not about the model."""
    gave_up = [n for n in clip.notes if not n.startswith("Save:") and any(w in n.lower() for w in GAVE_UP)]
    finite = all(torch.isfinite(x).all() for x in clip.latents)
    assert finite and not gave_up


def together(names):
    modules = [set(FEATURES[n]) - {"media"} for n in names]
    return not modules[0] & modules[1] and tuple(names) not in REFUSED | set(NOT_TOGETHER)


@pytest.mark.parametrize("name", FEATURES)
def test_each_feature_acts_on_the_tiny_model(pairs, name):
    clip = pairs.clip(name)
    ran_through(clip)
    acted = not same(clip, pairs.clip())
    assert acted, clip.notes


@pytest.mark.parametrize("one, other", [p for p in itertools.combinations(FEATURES, 2) if together(p)])
def test_two_features_work_together(pairs, one, other):
    clip = pairs.clip(one, other)
    ran_through(clip)
    for alone, beside in ((one, other), (other, one)):
        acted = not same(clip, pairs.clip(alone))
        assert acted, f"{beside} did nothing beside {alone}: {clip.notes}"



@pytest.mark.parametrize("beside", [None, "attention_steering forced", "two_stage", "shadow_negative"])
def test_a_suggestion_at_full_strength_in_every_step_is_the_clip_with_ideas_added(pairs, monkeypatch, beside):
    """So the second answer reads the prompt and the ideas, and whatever steers the first one steers it the same way."""
    if beside and beside not in FEATURES:
        beside = next(f for f in FEATURES if beside in FEATURES[f])
    more = (beside,) if beside else ()
    monkeypatch.setitem(FEATURES, "whole", {"ideas": {**ON, "use": "beside", "beside": 1.0, "beside_steps": 8}})
    whole = pairs._run(("whole", *more))
    ran_through(whole)
    assert same(whole, pairs.clip("ideas add", *more)) and not same(whole, pairs.clip(*more))
    assert any("no extra time" in n for n in whole.notes)
    monkeypatch.setitem(FEATURES, "none", {"ideas": {**ON, "use": "beside", "beside": 0.0}})
    none = pairs._run(("none", *more))
    assert same(none, pairs.clip(*more)) and "ideas_v2" not in none.captures.get("ideas", {})
    monkeypatch.setitem(FEATURES, "half", {"ideas": {**ON, "use": "beside", "beside": 0.5, "beside_steps": 1}})
    half = pairs._run(("half", *more))
    assert not same(half, whole) and not same(half, pairs.clip(*more))
    strength, moved = learning.decode_array(half.captures["ideas"]["beside_v1"])
    assert strength == .5 and moved > 0
    assert any("suggested beside your prompt in 1 model call" in n for n in half.notes)


def test_past_full_strength_the_picture_goes_further_and_the_sound_stays(pairs, monkeypatch):
    def run(strength):
        monkeypatch.setitem(FEATURES, "far", {"ideas": {**ON, "use": "beside", "beside": strength, "beside_steps": 2}})
        clip = pairs._run(("far",))
        ran_through(clip)
        return clip
    whole, far, further = run(1.0), run(1.5), run(3.0)
    assert not same(far, whole) and not same(further, far)
    assert learning.decode_array(far.captures["ideas"]["beside_v1"])[0] == 1.5


@pytest.mark.parametrize("strength, answers", [(0.0, 0), (0.5, 2), (1.0, 0), (2.0, 2)])
def test_only_a_mixed_suggestion_answers_a_step_twice(pairs, monkeypatch, strength, answers):
    from engine.models.h3.dit import MiniMaxH3Model
    calls, forward = [], MiniMaxH3Model.forward
    monkeypatch.setattr(MiniMaxH3Model, "forward", lambda self, *a, **kw: calls.append(1) or forward(self, *a, **kw))
    pairs._run(())
    plain = len(calls)
    monkeypatch.setitem(FEATURES, "some", {"ideas": {**ON, "use": "beside", "beside": strength, "beside_steps": 2}})
    calls.clear()
    pairs._run(("some",))
    assert plain and len(calls) == plain + answers


@pytest.mark.parametrize("one, other", sorted(REFUSED))
def test_a_pair_that_cannot_work_is_refused(pairs, one, other):
    with pytest.raises(AssertionError, match="does not work with"):
        pairs.clip(one, other)


def test_every_feature_of_the_model_has_its_pairs():
    """A new module that works inside the model goes into FEATURES, or into LEFT_OUT with the reason."""
    found = stations.modules({"modules": sorted(catalog.module_decls())})
    inside = {i for i, d in found.items() if d.station in ("load", "prepare", "sample", "decode") and i not in stations.HIDDEN_MODIFIERS}
    listed = {m for f in FEATURES.values() for m in f} - {"media"}
    assert listed | set(LEFT_OUT) >= inside and not listed & set(LEFT_OUT), (inside - listed - set(LEFT_OUT), listed & set(LEFT_OUT))
