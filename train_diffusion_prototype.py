from __future__ import annotations

import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from diffusion_downscaling import DiffusionConfig, DiffusionDownscaler, rmse


def make_synthetic_data(samples: int = 16):
    """
    Create a small synthetic coarse-to-fine precipitation downscaling dataset.

    The function generates random coarse-resolution atmospheric fields, then
    bicubically interpolates them onto a finer grid. The interpolated
    precipitation channel is used as a baseline, and artificial fine-scale
    spatial patterns are added to form the target precipitation field.

    Two fine-resolution static fields are also created:

    - synthetic topography
    - a binary land-fraction mask derived from the topography

    The fine-scale target contains both:

    - a fixed land-dependent spatial pattern shared by all samples
    - a sample-dependent pattern with a randomly selected amplitude

    The sample-dependent component gives the diffusion model some variability
    to learn rather than defining one completely deterministic correction.

    Parameters
    ----------
    samples : int, default=16
        Number of synthetic samples to generate.

    Returns
    -------
    coarse : torch.Tensor
        Random coarse-resolution dynamic fields with shape
        ``[samples, 4, 8, 16]``.

    target : torch.Tensor
        Synthetic fine-resolution precipitation target with shape
        ``[samples, 1, 32, 64]``.

    static : torch.Tensor
        Fine-resolution topography and land-fraction fields with shape
        ``[samples, 2, 32, 64]``.
    """
    torch.manual_seed(7)
    coarse = torch.rand(samples, 4, 8, 16)
    coarse_on_fine = F.interpolate(coarse, size=(32, 64), mode="bicubic", align_corners=False)
    baseline = coarse_on_fine[:, :1].clamp_min(0.0)

    lat = torch.linspace(-90.0, 90.0, 32)
    lon = torch.linspace(0.0, 360.0, 65)[:-1]
    lat2d, lon2d = torch.meshgrid(lat, lon, indexing="ij")

    # Create Synthetic Topography and Land Mask
    topography = torch.sin(torch.deg2rad(2 * lat2d)) * torch.cos(torch.deg2rad(3 * lon2d))
    land_fraction = (topography > 0).float()
    static = torch.stack((topography, land_fraction)).unsqueeze(0).expand(samples, -1, -1, -1).contiguous()

    # Create Synthetic fine feature over land; both fixed and variable
    fixed_pattern = 0.12 * land_fraction * torch.sin(torch.deg2rad(6 * lon2d)) * torch.cos(torch.deg2rad(3 * lat2d))
    amplitude = torch.rand(samples, 1, 1, 1) * 0.08
    variable_pattern = amplitude * land_fraction.view(1, 1, 32, 64) * torch.sin(torch.deg2rad(10 * lon2d)).view(1, 1, 32, 64)

    # Combine Synthetic interpolated coarse and fine features to create fine target that represents "truth"
    target = (baseline + fixed_pattern.view(1, 1, 32, 64) + variable_pattern).clamp_min(0.0)

    # Conservatively coarsen fine target and replace coarse
    coarse[:, :1] = F.avg_pool2d(target, kernel_size=4, stride=4)
    return coarse, target, static


def compute_statistics(coarse: torch.Tensor, target: torch.Tensor, static: torch.Tensor):
    coarse_on_fine = F.interpolate(coarse, size=target.shape[-2:], mode="bicubic", align_corners=False)
    conditioning = torch.cat((coarse_on_fine, static), dim=1)
    residual = target - coarse_on_fine[:, :1]
    return (
        conditioning.mean(dim=(0, 2, 3)),
        conditioning.std(dim=(0, 2, 3)).clamp_min(1.0e-6),
        residual.mean(dim=(0, 2, 3)),
        residual.std(dim=(0, 2, 3)).clamp_min(1.0e-6),
    )

def plot_precipitation(
    precipitation: torch.Tensor,
    static: torch.Tensor,
    filename: str,
    title: str,
) -> None:
    """
    Plot one fine-grid precipitation field with the synthetic coastline overlaid.
    """
    precip = precipitation.detach().cpu().squeeze()
    land_fraction = static.detach().cpu()[1]

    plt.figure(figsize=(10, 4))

    limit = precip.abs().max().item()

    image = plt.imshow(
        precip,
        origin="lower",
        extent=(0.0, 360.0, -90.0, 90.0),
        aspect="auto",
        vmin=-limit,
        vmax=limit,
    )

    plt.contour(
        land_fraction,
        levels=[0.5],
        origin="lower",
        extent=(0.0, 360.0, -90.0, 90.0),
        linewidths=1.0,
    )

    plt.colorbar(image, label="Synthetic Precipitation")
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()


def main():
    device = torch.device("cpu")
    coarse, target, static = make_synthetic_data()
    stats = compute_statistics(coarse, target, static)

    model = DiffusionDownscaler(
        *stats,
        diffusion_config=DiffusionConfig(timesteps=20),
    ).to(device)

    loader = DataLoader(TensorDataset(coarse, target, static), batch_size=4, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.0e-4, weight_decay=1.0e-5)

    for epoch in range(100):
        model.train()
        total_loss = 0.0
        for coarse_batch, target_batch, static_batch in loader:
            loss = model.training_loss(
                coarse_batch.to(device),
                static_batch.to(device),
                target_batch.to(device),
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"epoch={epoch + 1} noise_prediction_loss={total_loss / len(loader):.6f}")

    model.eval()
    first = model.sample(coarse[:4].to(device), static[:4].to(device))
    second = model.sample(coarse[:1].to(device), static[:1].to(device))

    # Generate multiple diffusion samples for the same four inputs.
    diffusion_samples = [
        model.sample(
            coarse[:4].to(device),
            static[:4].to(device),
        )["prediction"]
        for _ in range(16)
    ]

    # Average the 16 generated fields.
    ensemble_mean = torch.stack(diffusion_samples).mean(dim=0)


    print(f"bicubic_rmse={rmse(first['baseline'], target[:4]).item():.6f}")
    print(f"one_diffusion_sample_rmse={rmse(first['prediction'], target[:4]).item():.6f}")
    print(f"ensemble_mean_rmse={rmse(ensemble_mean, target[:4].to(device)).item():.6f}")
    print(
        "mean_difference_between_two_samples="
        f"{torch.mean(torch.abs(first['prediction'][:1] - second['prediction'])).item():.6f}"
    )



    plot_precipitation(
        target[0],
        static[0],
        "target_precipitation.png",
        "Synthetic fine-resolution target",
    )

    plot_precipitation(
        first["baseline"][0],
        static[0],
        "bicubic_precipitation.png",
        "Bicubic baseline",
    )

    plot_precipitation(
        first["prediction"][0],
        static[0],
        "diffusion_precipitation.png",
        "Diffusion downscaled sample",
    )

    plot_precipitation(
        ensemble_mean[0],
        static[0],
        "ensemble_mean_precipitation.png",
        "Diffusion ensemble mean",
    )

    plot_precipitation(
       target[0] - first["baseline"][0],
        static[0],
        "target_residual.png",
        "True fine-scale residual",
    )

    plot_precipitation(
        first["prediction"][0] - first["baseline"][0],
        static[0],
        "diffusion_residual.png",
        "Diffusion sample residual",
    )

    plot_precipitation(
        ensemble_mean[0] - first["baseline"][0],
        static[0],
        "ensemble_residual.png",
        "Ensemble-mean residual",
    )

if __name__ == "__main__":
    main()

