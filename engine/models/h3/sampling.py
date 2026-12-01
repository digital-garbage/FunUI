"""Noise-level math for the MiniMax H3 denoisers (video, audio-video and image).

Ported from ComfyUI (GPL-3.0): comfy/ldm/minimax/model.py (time_shift_sigma, pdd_grid),
comfy/ldm/minimax/sampling.py, comfy/model_sampling.py (ModelSamplingAV, CONST) and the
audio-scale and denoise-mask parts of comfy/model_base.py (class MiniMaxH3).

The sampler carries the audio latent scaled onto the video schedule: audio_scale = shift_video / shift_audio.
The DiT undoes that scale itself (see dit.py), so a sampler only needs the functions here.
"""

import math

import torch
import torch.nn.functional as F

FRAME_PER_TOKEN = (1, 4, 4, 4, 4)   # pixel frames per video latent frame, repeating
FRAME_RESCALE = 5.0 / 3.0           # audio latent frames per pixel frame
VISUAL_COND_TIMESTEP = 0.999
AUDIO_COND_TIMESTEP = 1.0
SHIFT_VIDEO = 12.0
SHIFT_AUDIO = 3.0
TIMESTEP_MULTIPLIER = 1000


def time_snr_shift(alpha, t):
    # sigma = alpha * t / (1 + (alpha - 1) * t); works on floats and tensors
    if alpha == 1.0:
        return t
    return alpha * t / (1 + (alpha - 1) * t)


def time_shift_sigma(sigma, from_shift, to_shift):
    # invert sigma = s*b/(1+(s-1)*b) to the base grid, re-apply the other shift
    base = sigma / (from_shift + sigma * (1.0 - from_shift))
    return to_shift * base / (1.0 + (to_shift - 1.0) * base)


def pdd_grid(n, flow_shift):
    # the video PDD head banks are distilled on the uniform base grid under the stream's flow shift
    return [time_shift_sigma(k / n, 1.0, flow_shift) for k in range(n, -1, -1)]


def audio_scale_for(shift_video, shift_audio):
    # 1.0 when the audio has no shift of its own
    if shift_audio is None:
        return 1.0
    return shift_video / shift_audio


class _Const:
    # rectified flow: x_t = sigma * noise + (1 - sigma) * clean, the model predicts the velocity
    noise_scale = 1.0
    flow = True

    @staticmethod
    def _bc(sigma, ndim):
        if sigma.nelement() == 1:
            return sigma.view(())
        return sigma.view(sigma.shape[:1] + (1,) * (ndim - 1))

    def calculate_input(self, sigma, noise):
        return noise

    def calculate_denoised(self, sigma, model_output, model_input):
        return model_input - model_output * self._bc(sigma, model_output.ndim)

    def noise_scaling(self, sigma, noise, latent_image, max_denoise=False):
        sigma = self._bc(sigma, noise.ndim)
        return sigma * (self.noise_scale * noise) + (1.0 - sigma) * latent_image

    def inverse_noise_scaling(self, sigma, latent):
        return latent / (1.0 - self._bc(sigma, latent.ndim))


class ModelSamplingAV(_Const):
    """Flow sampling for the packed audio-video latent (video flow shift 12, audio 3).

    sigma is the video sigma; the model gets timestep = sigma * 1000.
    """

    def __init__(self, shift=SHIFT_VIDEO, audio_shift=SHIFT_AUDIO, multiplier=TIMESTEP_MULTIPLIER,
                 timesteps=1000, noise_scale=1.0):
        self.shift = shift
        self.audio_shift = audio_shift
        self.multiplier = multiplier
        self.noise_scale = float(noise_scale)
        self.sigmas = self.sigma((torch.arange(1, timesteps + 1, 1) / timesteps) * multiplier)

    @property
    def audio_scale(self):
        return audio_scale_for(self.shift, self.audio_shift)

    @property
    def sigma_min(self):
        return self.sigmas[0]

    @property
    def sigma_max(self):
        return self.sigmas[-1]

    def timestep(self, sigma):
        return sigma * self.multiplier

    def sigma(self, timestep):
        return time_snr_shift(self.shift, timestep / self.multiplier)

    def percent_to_sigma(self, percent):
        if percent <= 0.0:
            return 1.0
        if percent >= 1.0:
            return 0.0
        return time_snr_shift(self.shift, 1.0 - percent)


class ModelSamplingImage(_Const):
    """Flow sampling on the PDD sigma grid of an image checkpoint.

    sigma() is linear in the grid index, so uniform timesteps land on the grid the heads were
    distilled for. The flow shift is unused. The model gets timestep = sigma * 1000.
    """

    def __init__(self, pdd_sigmas, multiplier=TIMESTEP_MULTIPLIER, timesteps=1000, noise_scale=1.0):
        # the grid decreases from 1 to 0; stored ascending so index 0 is sigma 0
        self.grid = torch.tensor(pdd_sigmas, dtype=torch.float32).flip(0)
        self.multiplier = multiplier
        self.noise_scale = float(noise_scale)
        self.sigmas = self.sigma((torch.arange(1, timesteps + 1, 1) / timesteps) * multiplier)

    audio_scale = 1.0

    @property
    def sigma_min(self):
        return self.sigmas[0]

    @property
    def sigma_max(self):
        return self.sigmas[-1]

    def timestep(self, sigma):
        return sigma * self.multiplier

    def sigma(self, timestep):
        grid = self.grid.to(timestep.device)
        n = grid.shape[0] - 1
        pos = (timestep / self.multiplier).clamp(0.0, 1.0) * n
        i = pos.floor().long().clamp(max=n - 1)
        return torch.lerp(grid[i], grid[i + 1], pos - i)

    def percent_to_sigma(self, percent):
        if percent <= 0.0:
            return 1.0
        if percent >= 1.0:
            return 0.0
        return float(self.sigma(torch.tensor((1.0 - percent) * self.multiplier)))


def pack_latents(latents):
    # streams [B, ...] -> [B, 1, N] (video first), plus the shapes needed to undo it
    shapes = [t.shape for t in latents]
    return torch.cat([t.reshape(t.shape[0], 1, -1) for t in latents], dim=-1), shapes


def unpack_latents(packed, shapes):
    if len(shapes) == 1:
        return [packed]
    out = []
    for shape in shapes:
        cut = math.prod(shape[1:])
        out.append(packed[:, :, :cut].reshape([packed.shape[0]] + list(shape)[1:]))
        packed = packed[:, :, cut:]
    return out


def scale_audio(audio, scale):
    # audio latent -> the sampler's carried variable (scale) or back (1 / scale)
    return audio if scale == 1.0 else audio * scale


def pool_masks_to_token_grid(video_mask, audio_mask=None, patch_size=(1, 2, 2)):
    # pool per-pixel masks to the label grid with amax: video per 2x2 DiT patch, audio per latent frame
    h, w = video_mask.shape[-2:]
    ph, pw = patch_size[1:]
    lead = video_mask.shape[:-2]
    v = F.pad(video_mask.reshape((-1,) + video_mask.shape[-3:]), (0, -w % pw, 0, -h % ph), mode="replicate")
    v = v.reshape(lead + v.shape[-2:])
    v = v.reshape(v.shape[:-2] + (v.shape[-2] // ph, ph, v.shape[-1] // pw, pw)).amax(dim=(-3, -1))
    pooled = [v.repeat_interleave(ph, dim=-2).repeat_interleave(pw, dim=-1)[..., :h, :w]]
    if audio_mask is not None:
        pooled.append(audio_mask.amax(dim=1, keepdim=True).expand_as(audio_mask).contiguous())
    return pooled


def token_grid_masks(video_mask, audio_mask=None, patch_size=(1, 2, 2)):
    # rounded up to 1/256 steps so the values survive a bf16 cast
    return [torch.ceil(m * 256.0) / 256.0 for m in pool_masks_to_token_grid(video_mask, audio_mask, patch_size)]


def denoise_mask_values(video_mask, audio_mask=None, patch_size=(1, 2, 2)):
    """Per-pixel masks (1 = generate) -> the {'denoise_mask', 'audio_denoise_mask'} the DiT takes.

    A key is left out when every row fully generates.
    """
    masks = token_grid_masks(video_mask, audio_mask, patch_size)
    out = {}
    if torch.amin(masks[0]).item() < 1.0 - 1e-3:
        out["denoise_mask"] = masks[0][:1, :1].clone()
    if audio_mask is not None and torch.amin(masks[1]).item() < 1.0 - 1e-3:
        out["audio_denoise_mask"] = masks[1][:1].amax(dim=1, keepdim=True)
    return out


def scale_latent_inpaint(sigma, noises, cleans, xs=None, denoise_masks=None, audio_scale=1.0,
                         shift=SHIFT_VIDEO, audio_shift=SHIFT_AUDIO, patch_size=(1, 2, 2)):
    """Re-noise the preserved regions of the clean streams for inpainting, at the conditioning strength.

    noises, cleans, xs and denoise_masks are lists of per-stream tensors (video first, then audio).
    cleans[1] holds audio_scale * audio, as the sampler carries it. Returns the injected streams.
    """
    cleans = list(cleans)
    aug = VISUAL_COND_TIMESTEP
    cleans[0] = aug * cleans[0] + (1.0 - aug) * noises[0]
    if len(cleans) > 1 and audio_scale != 1.0:
        sigma_v = sigma.clamp(min=1e-6)
        sigma_a = time_shift_sigma(sigma_v, shift, audio_shift)
        factor = (sigma_v / sigma_a) / audio_scale
        cleans[1] = cleans[1] * factor.view(factor.shape[:1] + (1,) * (cleans[1].ndim - 1)).to(cleans[1].dtype)
    if xs is None or denoise_masks is None:
        return cleans
    grid = token_grid_masks(denoise_masks[0], denoise_masks[1] if len(denoise_masks) > 1 else None, patch_size)
    out = []
    for injected, x, mask, tg in zip(cleans, xs, denoise_masks, grid):
        w = (tg - mask) / (1.0 - mask).clamp(min=1e-6)
        w = torch.where(mask < 1.0, w.clamp(0.0, 1.0), torch.zeros_like(w))
        out.append(injected + w.to(injected.dtype) * (x - injected))
    return out
