"""DDPM forward process, epsilon-MSE loss, DDPM and deterministic DDIM sampling."""
import torch
from torch import nn
from torch.nn import functional as F
from tqdm.auto import tqdm


class GaussianDiffusion(nn.Module):
    def __init__(self, steps=1000, beta_start=1e-4, beta_end=0.02):
        super().__init__()
        self.steps = int(steps)
        if self.steps < 2:
            raise ValueError("diffusion_steps must be >= 2")
        betas = torch.linspace(beta_start, beta_end, self.steps, dtype=torch.float64).float()
        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)
        alpha_bars_prev = F.pad(alpha_bars[:-1], (1, 0), value=1.0)
        posterior_variance = betas * (1 - alpha_bars_prev) / (1 - alpha_bars)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bars", alpha_bars)
        self.register_buffer("posterior_variance", posterior_variance)

    @staticmethod
    def at(values, t, shape):
        return values.gather(0, t).reshape(-1, *([1] * (len(shape) - 1)))

    def noisy_image(self, x0, t, noise):
        ab = self.at(self.alpha_bars, t, x0.shape)
        return ab.sqrt() * x0 + (1 - ab).sqrt() * noise

    def training_loss(self, model, images):
        b = images.size(0)
        t = torch.randint(0, self.steps, (b,), device=images.device)
        noise = torch.randn_like(images)
        noisy = self.noisy_image(images, t, noise)
        predicted = model(noisy, t)
        return F.mse_loss(predicted, noise)

    @torch.inference_mode()
    def sample(self, model, shape, method="ddim", sampling_steps=50,
               x_init=None, progress=False):
        """Returns images in [-1,1]; DDIM eta=0 is fast and deterministic."""
        device = self.betas.device
        x = x_init.to(device).clone() if x_init is not None else torch.randn(shape, device=device)
        if tuple(x.shape) != tuple(shape):
            raise ValueError(f"Expected initial noise {shape}, got {tuple(x.shape)}")
        model.eval()
        if method == "ddpm":
            indices = range(self.steps - 1, -1, -1)
            if progress:
                indices = tqdm(indices, desc="DDPM sampling", leave=False)
            for index in indices:
                t = torch.full((shape[0],), index, dtype=torch.long, device=device)
                eps = model(x, t).float()
                mean = (x - self.betas[index] / (1 - self.alpha_bars[index]).sqrt() * eps)
                mean = mean / self.alphas[index].sqrt()
                if index > 0:
                    x = mean + self.posterior_variance[index].sqrt() * torch.randn_like(x)
                else:
                    x = mean
        elif method == "ddim":
            if not 2 <= sampling_steps <= self.steps:
                raise ValueError("For DDIM, 2 <= sampling_steps <= diffusion_steps")
            times = torch.linspace(self.steps - 1, 0, sampling_steps,
                                   device=device).long().tolist()
            iterator = range(len(times))
            if progress:
                iterator = tqdm(iterator, desc="DDIM sampling", leave=False)
            for i in iterator:
                index = times[i]
                prev = times[i + 1] if i + 1 < len(times) else -1
                t = torch.full((shape[0],), index, dtype=torch.long, device=device)
                eps = model(x, t).float()
                ab = self.alpha_bars[index]
                x0 = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-1, 1)
                ab_prev = (self.alpha_bars[prev] if prev >= 0
                           else torch.ones((), device=device))
                x = ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * eps
        else:
            raise ValueError("method must be 'ddpm' or 'ddim'")
        return x.clamp(-1, 1)


def build_diffusion(config, device):
    return GaussianDiffusion(
        int(config["diffusion_steps"]), float(config["beta_start"]),
        float(config["beta_end"])).to(device)
