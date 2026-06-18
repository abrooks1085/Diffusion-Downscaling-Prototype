from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


class GlobalGridPad2d(nn.Module):
    def __init__(self, padding: int = 1) -> None:
        super().__init__()
        self.padding = padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = self.padding
        x = F.pad(x, (p, p, 0, 0), mode="circular")
        return F.pad(x, (0, 0, p, p), mode="replicate")


class PaddedConv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.pad = GlobalGridPad2d(1)
        self.conv = nn.Conv2d(in_channels, out_channels, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pad(x))


class TimeEmbedding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freq = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=t.device, dtype=torch.float32)
            / max(half - 1, 1)
        )
        angle = t.float().unsqueeze(1) * freq.unsqueeze(0)
        emb = torch.cat((angle.sin(), angle.cos()), dim=1)
        if self.dim % 2:
            emb = F.pad(emb, (0, 1))
        return self.mlp(emb)


class Block(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, time_dim: int) -> None:
        super().__init__()
        groups = 8 if out_channels >= 8 else 1
        self.conv1 = PaddedConv2d(in_channels, out_channels)
        self.conv2 = PaddedConv2d(out_channels, out_channels)
        self.norm1 = nn.GroupNorm(groups, out_channels)
        self.norm2 = nn.GroupNorm(groups, out_channels)
        self.time_proj = nn.Linear(time_dim, out_channels)
        self.skip = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        x = F.silu(self.norm1(self.conv1(x)))
        x = x + self.time_proj(t_emb).unsqueeze(-1).unsqueeze(-1)
        x = self.norm2(self.conv2(F.silu(x)))
        return F.silu(x + residual)


class ConditionalUNet(nn.Module):
    def __init__(self, conditioning_channels: int, time_dim: int = 64) -> None:
        super().__init__()
        self.time = TimeEmbedding(time_dim)
        self.pool = nn.MaxPool2d(2)
        self.enc1 = Block(conditioning_channels + 1, 16, time_dim)
        self.enc2 = Block(16, 32, time_dim)
        self.bottleneck = Block(32, 64, time_dim)
        self.up2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec2 = Block(64, 32, time_dim)
        self.up1 = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.dec1 = Block(32, 16, time_dim)
        self.out = nn.Conv2d(16, 1, 1)

    def forward(self, noisy_residual: torch.Tensor, conditioning: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_emb = self.time(t)
        x = torch.cat((noisy_residual, conditioning), dim=1)
        skip1 = self.enc1(x, t_emb)
        skip2 = self.enc2(self.pool(skip1), t_emb)
        x = self.bottleneck(self.pool(skip2), t_emb)
        x = self.dec2(torch.cat((self.up2(x), skip2), dim=1), t_emb)
        x = self.dec1(torch.cat((self.up1(x), skip1), dim=1), t_emb)
        return self.out(x)


@dataclass(frozen=True)
class DiffusionConfig:
    timesteps: int = 20
    beta_start: float = 1.0e-4
    beta_end: float = 2.0e-2


class GaussianDiffusion(nn.Module):
    def __init__(self, config: DiffusionConfig) -> None:
        super().__init__()
        self.timesteps = config.timesteps
        betas = torch.linspace(config.beta_start, config.beta_end, config.timesteps)
        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bars", alpha_bars)

    @staticmethod
    def extract(values: torch.Tensor, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return values.gather(0, t).view(-1, 1, 1, 1)

    def add_noise(self, clean: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        noise = torch.randn_like(clean)
        alpha_bar = self.extract(self.alpha_bars, t, clean)
        noisy = alpha_bar.sqrt() * clean + (1.0 - alpha_bar).sqrt() * noise
        return noisy, noise

    @torch.no_grad()
    def sample(self, model: ConditionalUNet, conditioning: torch.Tensor) -> torch.Tensor:
        x = torch.randn(
            conditioning.shape[0], 1, conditioning.shape[-2], conditioning.shape[-1],
            device=conditioning.device,
        )
        for step in reversed(range(self.timesteps)):
            t = torch.full((conditioning.shape[0],), step, dtype=torch.long, device=conditioning.device)
            predicted_noise = model(x, conditioning, t)
            beta = self.extract(self.betas, t, x)
            alpha = self.extract(self.alphas, t, x)
            alpha_bar = self.extract(self.alpha_bars, t, x)
            mean = (x - beta * predicted_noise / torch.sqrt(1.0 - alpha_bar)) / torch.sqrt(alpha)
            x = mean if step == 0 else mean + torch.sqrt(beta) * torch.randn_like(x)
        return x


class DiffusionDownscaler(nn.Module):
    def __init__(
        self,
        conditioning_mean: torch.Tensor,
        conditioning_std: torch.Tensor,
        residual_mean: torch.Tensor,
        residual_std: torch.Tensor,
        diffusion_config: DiffusionConfig = DiffusionConfig(),
    ) -> None:
        super().__init__()
        self.denoiser = ConditionalUNet(conditioning_channels=6)
        self.diffusion = GaussianDiffusion(diffusion_config)
        self.register_buffer("conditioning_mean", conditioning_mean.view(1, 6, 1, 1))
        self.register_buffer("conditioning_std", conditioning_std.view(1, 6, 1, 1))
        self.register_buffer("residual_mean", residual_mean.view(1, 1, 1, 1))
        self.register_buffer("residual_std", residual_std.view(1, 1, 1, 1))

    def prepare_conditioning(self, coarse: torch.Tensor, static: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        coarse_on_fine = F.interpolate(coarse, size=static.shape[-2:], mode="bicubic", align_corners=False)
        baseline = coarse_on_fine[:, :1]
        conditioning = torch.cat((coarse_on_fine, static), dim=1)
        conditioning = (conditioning - self.conditioning_mean) / self.conditioning_std.clamp_min(1.0e-6)
        return conditioning, baseline

    def training_loss(self, coarse: torch.Tensor, static: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        conditioning, baseline = self.prepare_conditioning(coarse, static)
        residual = (target - baseline - self.residual_mean) / self.residual_std.clamp_min(1.0e-6)
        t = torch.randint(0, self.diffusion.timesteps, (target.shape[0],), device=target.device)
        noisy_residual, true_noise = self.diffusion.add_noise(residual, t)
        predicted_noise = self.denoiser(noisy_residual, conditioning, t)
        return F.mse_loss(predicted_noise, true_noise)

    @torch.no_grad()
    def sample(self, coarse: torch.Tensor, static: torch.Tensor) -> dict[str, torch.Tensor]:
        conditioning, baseline = self.prepare_conditioning(coarse, static)
        residual_normalized = self.diffusion.sample(self.denoiser, conditioning)
        residual = residual_normalized * self.residual_std + self.residual_mean
        return {
            "baseline": baseline,
            "residual": residual,
            "prediction": (baseline + residual).clamp_min(0.0),
        }


def rmse(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(torch.mean((prediction - target) ** 2))

