"""Fixed 1,000-level Gaussian training and 100-evaluation DDIM (eta=0)."""

import torch
from torch import nn
from torch.nn import functional as F


class GaussianDiffusion(nn.Module):
    def __init__(self, model, timesteps=1000):
        super().__init__()
        if timesteps != 1000:
            raise ValueError("V2 fixes training at 1,000 noise levels.")
        self.model, self.timesteps = model, timesteps
        betas = torch.linspace(1e-4, 0.02, timesteps, dtype=torch.float64)
        cumulative = (1 - betas).cumprod(0)
        for name, value in {
            "betas": betas,
            "cumulative": cumulative,
            "sqrt_cumulative": cumulative.sqrt(),
            "sqrt_one_minus": (1 - cumulative).sqrt(),
        }.items():
            self.register_buffer(name, value.float())
        # Exactly 100 distinct denoiser calls, including both endpoints.
        self.register_buffer(
            "sampling_times", torch.linspace(999, 0, 100).round().long()
        )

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

    def ddim_step(self, noisy, condition, step, previous):
        """No added reverse noise: randomness comes only from the initial state."""
        time = torch.full((len(noisy),), step, device=noisy.device, dtype=torch.long)
        predicted = self.model(noisy, time, condition)
        alpha = self.cumulative[step]
        clean = (noisy - (1 - alpha).sqrt() * predicted) / alpha.sqrt()
        if previous < 0:
            return clean  # Terminal alpha_bar=1; no extra model evaluation.
        alpha_previous = self.cumulative[previous]
        return alpha_previous.sqrt() * clean + (1 - alpha_previous).sqrt() * predicted

    @torch.no_grad()
    def sample(self, condition, generator=None):
        if self.training:
            raise RuntimeError("Call eval() before sampling to disable dropout.")
        noisy = torch.randn(
            (len(condition), 16, 1024),
            device=condition.device,
            dtype=condition.dtype,
            generator=generator,
        )
        times = self.sampling_times.tolist()
        for step, previous in zip(times, times[1:] + [-1]):
            noisy = self.ddim_step(noisy, condition, step, previous)
        if not torch.isfinite(noisy).all():
            raise FloatingPointError("DDIM sampling produced non-finite features.")
        return noisy
