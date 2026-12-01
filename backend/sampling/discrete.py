"""Noise levels of a model trained on 1000 discrete steps (SD 1.5 and its family), predicting noise (eps)."""

import math

import torch


class DiscreteEps:
    """sigma <-> timestep for a scaled-linear beta schedule, and the eps parametrisation."""

    def __init__(self, linear_start: float = 0.00085, linear_end: float = 0.012, steps: int = 1000):
        betas = torch.linspace(linear_start ** 0.5, linear_end ** 0.5, steps, dtype=torch.float64) ** 2
        alphas_cumprod = torch.cumprod(1.0 - betas, dim=0)
        sigmas = ((1 - alphas_cumprod) / alphas_cumprod) ** 0.5
        self.sigmas = sigmas.float()
        self.log_sigmas = sigmas.log().float()

    @property
    def sigma_min(self) -> torch.Tensor:
        return self.sigmas[0]

    @property
    def sigma_max(self) -> torch.Tensor:
        return self.sigmas[-1]

    def timestep(self, sigma: torch.Tensor) -> torch.Tensor:
        """The nearest trained step, by log distance."""
        dists = sigma.log().to(self.log_sigmas.device) - self.log_sigmas[:, None]
        return dists.abs().argmin(dim=0).view(sigma.shape).to(sigma.device)

    def sigma(self, timestep: torch.Tensor) -> torch.Tensor:
        """Noise level at a (possibly fractional) step, interpolated in log space."""
        t = torch.clamp(timestep.float().to(self.log_sigmas.device), min=0, max=len(self.sigmas) - 1)
        low, high, w = t.floor().long(), t.ceil().long(), t.frac()
        return ((1 - w) * self.log_sigmas[low] + w * self.log_sigmas[high]).exp().to(timestep.device)

    flow = False
    noise_scale = 1.0

    def percent_to_sigma(self, percent: float) -> torch.Tensor:
        """The noise level `percent` of the way through the training steps (0 is pure noise, 1 is clean)."""
        if percent <= 0.0:
            return torch.tensor(999999999.9)
        if percent >= 1.0:
            return torch.tensor(0.0)
        return self.sigma(torch.tensor((1.0 - percent) * (len(self.sigmas) - 1)))

    def noise_scaling(self, sigma: torch.Tensor, noise: torch.Tensor, latent: torch.Tensor) -> torch.Tensor:
        return latent + noise * sigma

    # eps parametrisation
    @staticmethod
    def model_input(sigma: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return x / (sigma.view(-1, *([1] * (x.ndim - 1))) ** 2 + 1.0) ** 0.5

    @staticmethod
    def denoised(sigma: torch.Tensor, model_output: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return x - model_output * sigma.view(-1, *([1] * (x.ndim - 1)))

    def start_noise(self, sigma0: torch.Tensor, noise: torch.Tensor, latent: torch.Tensor) -> torch.Tensor:
        """The first x of a run. At the top noise level the latent is drowned (its variance kept at 1 + sigma^2)."""
        top = math.isclose(float(self.sigma_max), float(sigma0), rel_tol=1e-05) or float(sigma0) > float(self.sigma_max)
        scale = torch.sqrt(1.0 + sigma0 ** 2.0) if top else sigma0
        return noise * scale + latent
