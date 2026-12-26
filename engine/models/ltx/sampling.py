"""Noise-level math for the LTX audio-video denoiser.

Ported from ComfyUI (GPL-3.0), comfy/model_sampling.py (ModelSamplingFlux, CONST): rectified flow with a shift of 2.37.
"""

import math

import torch

SHIFT = 2.37


def _at(shift, t):
    return math.exp(shift) / (math.exp(shift) + (1.0 / t - 1.0))


class LTXSampling:
    flow, noise_scale = True, 1.0

    def __init__(self, tokens: int = 4096):
        self.tokens = tokens                                   # video latent tokens: the "ltx" schedule follows them
        self.sigmas = _at(SHIFT, torch.arange(1, 10001, dtype=torch.float32) / 10000)

    @property
    def sigma_min(self):
        return self.sigmas[0]

    @property
    def sigma_max(self):
        return self.sigmas[-1]

    def timestep(self, sigma):
        return sigma

    def sigma(self, timestep):
        return _at(SHIFT, timestep)

    def percent_to_sigma(self, percent):
        if percent <= 0.0:
            return 1.0
        if percent >= 1.0:
            return 0.0
        return _at(SHIFT, 1.0 - percent)

    @staticmethod
    def _bc(sigma, ndim):
        return sigma.view(()) if sigma.nelement() == 1 else sigma.view(sigma.shape[:1] + (1,) * (ndim - 1))

    def calculate_input(self, sigma, noise):
        return noise

    def calculate_denoised(self, sigma, model_output, model_input):
        return model_input - model_output * self._bc(sigma, model_output.ndim)

    def noise_scaling(self, sigma, noise, latent_image, max_denoise=False):
        sigma = self._bc(sigma, noise.ndim)
        return sigma * noise + (1.0 - sigma) * latent_image

    def inverse_noise_scaling(self, sigma, latent):
        return latent / (1.0 - self._bc(sigma, latent.ndim))
