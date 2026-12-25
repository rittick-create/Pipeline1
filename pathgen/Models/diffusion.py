"""Gaussian diffusion following PathGen's epsilon-prediction workflow.

Adaptations: batched schedule extraction, registered buffers, standard DDPM
posterior standard deviation, no clamping of Gaussian intermediate states.
"""

import torch
from torch import nn
from torch.nn import functional as F


class GaussianDiffusion(nn.Module):
    def __init__(self, model, timesteps=1000):
        super().__init__()
        if timesteps < 2:
            raise ValueError("At least two diffusion timesteps are required.")
        self.model, self.timesteps = model, timesteps
        betas = torch.linspace(1e-4, 0.02, timesteps, dtype=torch.float64)
        alphas = 1 - betas
        cumulative = alphas.cumprod(0)
        previous = torch.cat([torch.ones(1, dtype=torch.float64), cumulative[:-1]])
        for name, value in {
            "betas": betas,
            "alphas": alphas,
            "cumulative": cumulative,
            "sqrt_cumulative": cumulative.sqrt(),
            "sqrt_one_minus": (1 - cumulative).sqrt(),
            "posterior_variance": betas * (1 - previous) / (1 - cumulative),
        }.items():
            self.register_buffer(name, value.float())

    @staticmethod
    def extract(schedule, time, reference):
        return schedule[time].reshape(-1, *([1] * (reference.ndim - 1)))

    def q_sample(self, clean, time, noise):
        return (
            self.extract(self.sqrt_cumulative, time, clean) * clean
            + self.extract(self.sqrt_one_minus, time, clean) * noise
        )

    def p_losses(self, clean, condition, time=None, noise=None):
        if time is None:
            time = torch.randint(self.timesteps, (len(clean),), device=clean.device)
        if noise is None:
            noise = torch.randn_like(clean)
        predicted = self.model(self.q_sample(clean, time, noise), time, condition)
        return 0.5 * (F.l1_loss(predicted, noise) + F.mse_loss(predicted, noise))

    def p_sample(self, noisy, condition, step, generator=None):
        time = torch.full((len(noisy),), step, device=noisy.device, dtype=torch.long)
        predicted = self.model(noisy, time, condition)
        mean = (
            noisy - self.betas[step] * predicted / self.sqrt_one_minus[step]
        ) / self.alphas[step].sqrt()
        if step == 0:
            return mean
        noise = torch.randn(
            noisy.shape, device=noisy.device, dtype=noisy.dtype, generator=generator
        )
        return mean + self.posterior_variance[step].sqrt() * noise

    @torch.no_grad()
    def sample(self, condition, generator=None):
        if self.training:
            raise RuntimeError("Call eval() before sampling to disable dropout.")
        noisy = torch.randn(
            (len(condition), 1024), device=condition.device, generator=generator
        )
        for step in reversed(range(self.timesteps)):
            noisy = self.p_sample(noisy, condition, step, generator)
        if not torch.isfinite(noisy).all():
            raise FloatingPointError("Reverse diffusion produced non-finite features.")
        return noisy
