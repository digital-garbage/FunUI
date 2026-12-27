"""A whole MiniMax H3 on random weights small enough for a CPU: the real run, tokenizer, text encoder, denoiser and modules. Only the
files, the VAEs and the video writer are stand-ins, so a clip's latent is what a test compares."""

import io
import json
import threading
import types

import torch
import torch.nn.functional as F
from PIL import Image

from backend.assets import Assets
from backend.jobs import Job
from backend.runner import Runner
from client import catalog, stations
from engine.models.h3 import dit, sampling, server, text_encoder
from engine.models.h3.tokenizer import H3Tokenizer

BLOCKS = 12                    # attention steering works from block 10 on
DENOISER = dict(hidden_size=128, num_layers=BLOCKS, token_refiner_num_layers=1, num_attention_heads=1, attention_head_dim=128,
                ffn_hidden_size=96, latents_dim=24, audio_latents_dim=32, text_dim=24, timestep_input_dim=16,
                time_embed_hidden_size=24, time_embed_dim=20, rope_inv_freq_len=2)
TEXT = text_encoder.H3Config(hidden_size=24, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=12,
                             mrope_section=(2, 2, 2), vision=text_encoder.VisionConfig(hidden_size=32, intermediate_size=32, depth=3, num_heads=2,
                                                                                    deepstack_visual_indexes=(0, 1, 2), out_hidden_size=24))


def random_weights(model, seed):
    g = torch.Generator().manual_seed(seed)
    for name, p in [*model.named_parameters(), *model.named_buffers()]:
        if not p.is_floating_point():
            continue
        value = torch.rand(p.shape, generator=g) * 0.9 + 0.05 if name.endswith("inv_freq") else \
            1.0 + 0.1 * torch.randn(p.shape, generator=g) if "norm" in name else 0.15 * torch.randn(p.shape, generator=g)
        p.data = value.to(p.dtype)
    return model.requires_grad_(False).eval()


class TinyH3(server.H3):
    def __init__(self, files, dtype=torch.float32, weights="stored", device=None, check=lambda: None):
        self.text_encoder = random_weights(text_encoder.H3TextEncoder(TEXT), 1)
        self.tokenizer = H3Tokenizer()
        self.denoiser = random_weights(dit.MiniMaxH3Model(**DENOISER, dtype=torch.bfloat16), 2)            # as on a card
        self.weights_note = ""
        self.video_vae, self.video_info, self.audio_vae = torch.nn.Identity(), None, torch.nn.Identity()
        self.audio_vae.sample_rate = 32000
        self.sampling = sampling.ModelSamplingAV(shift=self.denoiser.sigma_shift_video, audio_shift=self.denoiser.sigma_shift_audio)
        self.clips = []

    def denoise(self, *args, **kw):
        self.clips.append(super().denoise(*args, **kw))
        return self.clips[-1]

    def encode_video_frames(self, frames, device):
        """The picture at a sixteenth of its size in 24 channels, frames counted as the video VAE counts them."""
        small = F.avg_pool2d(frames[..., :3].float().movedim(-1, 1) * 2 - 1, 16)
        small = small[:1] if len(small) == 1 else small[::4][:server.latent_shapes(len(small), 32, 32)[0][2]]
        return small.repeat(1, 8, 1, 1).movedim(0, 1).unsqueeze(0)

    def encode_picture(self, image, device):
        return self.encode_video_frames(image[:1], device)

    def decode_video(self, video, decoder=None, pixels=None):
        return torch.zeros(5, 32, 32, 3)

    def decode_sound(self, audio):
        return torch.zeros(2, 32000)


FILES = {"dit": "denoiser", "te": "text_encoder", "video_vae": "vae", "audio_vae": "vae"}


class Library:
    """Names for files that do not exist, except those a test adds."""

    def __init__(self):
        self.paths = {}

    def find(self, sha):
        return self.paths.get(sha, sha)


class Control:
    def __init__(self):
        self.cancel, self.soft = threading.Event(), threading.Event()

    def __getattr__(self, name):
        return lambda *a, **k: None


class Bench:
    """The backend's runner around the tiny model. `clip(settings)` sends the request the app would send and gives back the run."""

    def __init__(self, root):
        self.library = Library()
        self.runner = Runner(self.library, Assets(root), device="cpu")
        self.models = [{"name": f"{n}.safetensors", "kind": kind, "sha256": f"{i}" * 64} for i, (n, kind) in enumerate(FILES.items(), 1)]

    def add_file(self, path, kind):
        """A small file the backend lists: its sha256, as a setting names it."""
        sha = f"{len(self.models) + 1:064x}"
        self.library.paths[sha] = str(path)
        self.models.append({"name": path.name, "kind": kind, "sha256": sha})
        return sha

    def add_picture(self, shade):
        made = io.BytesIO()
        Image.new("RGB", (128, 128), (shade, 90, 255 - shade)).save(made, format="PNG")
        return [{"sha256": self.runner.assets.put(made.getvalue(), "image/png"), "name": f"{shade}.png"}]

    def caps(self):
        return {"backend_version": "6.0.0", "families": {"h3": self.runner.families["h3"][0].to_public()}, "models": self.models,
                "modules": sorted(catalog.module_decls())}

    def request(self, settings, prompt="a red fox runs over the snow", media=None, steps=4, seed=3):
        """What the app sends for these module settings: through the module's own card where it has one, the settings tree otherwise."""
        slots = stations.slots_for("h3", self.caps())
        cards = {s["id"] for s in slots}
        given = {"prompt": {"text": prompt, "negative": "a grey blur"}, "size": {"width": 128, "height": 128, "length": 22},
                 "sampling": {"seed": seed, "steps": steps}, "settings": {"settings": json.dumps({k: v for k, v in settings.items() if f"module.{k}" not in cards})},
                 **{f"module.{k}": v for k, v in settings.items() if f"module.{k}" in cards}}
        slots, refused = stations.apply_inputs(slots, given)
        assert not refused, refused
        answer = stations.plan(slots, self.caps())
        assert answer["queueable"], answer["incomplete"]
        manifest = answer["prompt"]
        manifest["inputs"]["media"] = dict(media or {})
        return manifest

    def model(self):
        return next(m for m, _names in self.runner.cache.items.values() if isinstance(m, TinyH3))

    def clip(self, manifest, job="pair"):
        """-> the latents of every pass (a streamed clip has one a chunk), what the job said and what it kept for learning."""
        held = [m for m, _names in self.runner.cache.items.values() if isinstance(m, TinyH3)]
        for model in held:
            model.clips.clear()
        job = Job(id=job, manifest=manifest)
        self.runner(job, Control())
        return types.SimpleNamespace(latents=[x.float() for made in self.model().clips for x in made[:2]], notes=list(job.notes), captures=job.captures)
