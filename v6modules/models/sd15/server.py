"""Server side of the SD 1.5 model: read a checkpoint, encode prompts, denoise, decode."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

from server import weights
from server.sampling.discrete import DiscreteEps

from . import clip as clip_mod
from . import tokenizer as tok_mod
from .unet import UNet
from .vae import SCALE, AutoencoderKL

UNET, CLIP, VAE = "model.diffusion_model.", "cond_stage_model.transformer.", "first_stage_model."

SIGNATURE = {
    UNET: {"input_blocks.0.0.weight": (320, 4, 3, 3), "input_blocks.1.1.proj_in.weight": (320, 320, 1, 1),
           "out.2.weight": (4, 320, 3, 3)},
    CLIP: {"text_model.embeddings.token_embedding.weight": (49408, 768),
           "text_model.final_layer_norm.weight": (768,)},
    VAE: {"decoder.conv_in.weight": (512, 4, 3, 3), "encoder.conv_out.weight": (8, 512, 3, 3)},
}
WHAT = {UNET: "SD 1.5 denoiser", CLIP: "SD 1.5 text encoder", VAE: "SD 1.5 image decoder"}


def check(path) -> None:
    """Refuse a file that is not a full SD 1.5 checkpoint, before reading weights."""
    tensors, _ = weights.header(path)
    for prefix, expected in SIGNATURE.items():
        weights.require(path, tensors, prefix, expected, WHAT[prefix])


class SD15:
    def __init__(self, path, dtype: torch.dtype = torch.float32, attend=None):
        check(path)
        self.path, self.dtype = Path(path), dtype
        self.sampling = DiscreteEps()
        self.tokenizer = tok_mod.Tokenizer()
        self.unet = UNet(**({"attend": attend} if attend else {})).to(dtype).eval()
        self.clip = clip_mod.ClipL().float().eval()          # text encoding stays in float32
        self.vae = AutoencoderKL().to(dtype).eval()
        weights.assign(self.unet, weights.load(path, UNET), WHAT[UNET])
        state = weights.load(path, CLIP)
        state.pop("text_model.embeddings.position_ids", None)
        state.pop("text_projection.weight", None)
        state.pop("logit_scale", None)
        weights.assign(self.clip, state, WHAT[CLIP])
        vae_state = {k: v for k, v in weights.load(path, VAE).items() if not k.startswith("loss.")}
        weights.assign(self.vae, vae_state, WHAT[VAE])
        for m in (self.unet, self.clip, self.vae):
            m.requires_grad_(False)

    def parts(self) -> Dict[str, torch.nn.Module]:
        return {"sd15.unet": self.unet, "sd15.clip": self.clip, "sd15.vae": self.vae}

    @torch.no_grad()
    def encode(self, text: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """(context (1, 77*k, 768), pooled (1, 768)). Long prompts are cut into 77-token windows and joined."""
        device = next(self.clip.parameters()).device
        outs, pooled = [], None
        for window in self.tokenizer.chunks(text):
            hidden, pool = self.clip(torch.tensor([window], device=device))
            outs.append(hidden)
            pooled = pool if pooled is None else pooled
        return torch.cat(outs, dim=1), pooled

    def model_call(self, x: torch.Tensor, sigma: torch.Tensor, context: torch.Tensor,
                   block: Optional[List] = None) -> torch.Tensor:
        """The denoised x0 for x at noise level sigma."""
        ms = self.sampling
        xc = ms.model_input(sigma, x).to(self.dtype)
        t = ms.timestep(sigma).float()
        eps = self.unet(xc, t, context.to(self.dtype), block=block).float()
        return ms.denoised(sigma, eps, x)

    @staticmethod
    def latent_in(latent: torch.Tensor) -> torch.Tensor:
        return latent * SCALE

    @staticmethod
    def latent_out(latent: torch.Tensor) -> torch.Tensor:
        return latent / SCALE

    @torch.no_grad()
    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        device = next(self.vae.parameters()).device
        return self.vae.decode(latent.to(device, self.dtype)).float()

    @torch.no_grad()
    def encode_image(self, pixels: torch.Tensor) -> torch.Tensor:
        device = next(self.vae.parameters()).device
        return self.vae.encode(pixels.to(device, self.dtype)).float()
