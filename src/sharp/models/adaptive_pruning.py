# DG [BEGIN]
from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from sharp.utils.gaussians import Gaussians3D


# per ogni strato prendiamo opacità, colore, profondità e dimensioni delle gaussiane
def gaussian_features(gaussians: Gaussians3D, grid_shape: tuple[int, int]) -> torch.Tensor:
    height, width = grid_shape
    batch, count = gaussians.opacities.shape
    if min(height, width) < 1 or count != 2 * height * width:
        raise ValueError("Expected two Gaussian layers covering the source grid.")
    attrs = torch.cat(
        (
            gaussians.opacities.unsqueeze(-1),
            gaussians.colors,
            gaussians.mean_vectors[..., 2:3].clamp_min(1e-8).log(),
            gaussians.singular_values.clamp_min(1e-8).log(),
        ),
        dim=-1,
    )
    return attrs.reshape(batch, 2, height, width, 8).permute(0, 1, 4, 2, 3).reshape(
        batch, 16, height, width
    )


class SeparableBlock(nn.Module):
    # usiamo un filtro 3×3 per ogni canale e un filtro 1×1 per combinare i canali
    def __init__(self, width: int):
        super().__init__()
        self.spatial = nn.Conv2d(width, width, 3, padding=1, groups=width)
        self.channels = nn.Conv2d(width, width, 1)

    # sommiamo il risultato delle convoluzioni alla mappa di partenza
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x + self.channels(F.relu(self.spatial(x))))


class SpatialScorer(nn.Module):
    # costruiamo la u-net su tre livelli da 24, 48 e 96 canali
    def __init__(self):
        super().__init__()
        self.fine = nn.Sequential(nn.Conv2d(16, 24, 1), nn.ReLU(), SeparableBlock(24))
        self.middle = nn.Sequential(
            nn.Conv2d(24, 48, 1), nn.ReLU(), SeparableBlock(48), SeparableBlock(48)
        )
        self.coarse = nn.Sequential(
            nn.Conv2d(48, 96, 1), nn.ReLU(), SeparableBlock(96), SeparableBlock(96)
        )
        self.up_middle = nn.Conv2d(96, 48, 1)
        self.decode_middle = SeparableBlock(48)
        self.up_fine = nn.Conv2d(48, 24, 1)
        self.decode_fine = SeparableBlock(24)

    # risaliamo alla risoluzione iniziale combinando le mappe con quelle dell'encoder
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fine = self.fine(x)
        middle = self.middle(F.avg_pool2d(fine, 2, ceil_mode=True))
        coarse = self.coarse(F.avg_pool2d(middle, 2, ceil_mode=True))
        up = F.interpolate(
            self.up_middle(coarse), middle.shape[-2:], mode="bilinear", align_corners=False
        )
        middle = self.decode_middle(middle + up)
        up = F.interpolate(
            self.up_fine(middle), fine.shape[-2:], mode="bilinear", align_corners=False
        )
        return self.decode_fine(fine + up)


class AdaptivePruner(nn.Module):
    architecture = "spatial"
    feature_mean: torch.Tensor
    feature_std: torch.Tensor

    # partiamo da una probabilità vicina a 0,5 per ogni gaussiana
    def __init__(self):
        super().__init__()
        self.encoder = SpatialScorer()
        self.head = nn.Conv2d(24, 2, 1)
        nn.init.xavier_uniform_(self.head.weight, gain=0.05)
        if self.head.bias is not None:
            nn.init.zeros_(self.head.bias)
        self.register_buffer("feature_mean", torch.zeros(1, 16, 1, 1))
        self.register_buffer("feature_std", torch.ones(1, 16, 1, 1))

    # salviamo media e deviazione standard di ogni canale calcolate sui dati di training
    @torch.no_grad()
    def set_normalization(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        if mean.numel() != 16 or std.numel() != 16:
            raise ValueError("Expected sixteen feature means and standard deviations.")
        if not (mean.isfinite().all() and std.isfinite().all()) or (std < 0).any():
            raise ValueError("Invalid feature statistics.")
        self.feature_mean.copy_(mean.reshape_as(self.feature_mean))
        self.feature_std.copy_(std.reshape_as(self.feature_std).clamp_min(1e-6))

    # normalizziamo i dati e calcoliamo due punteggi per posizione, uno per strato
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 4 or features.shape[1] != 16:
            raise ValueError("Expected unnormalized features shaped [B, 16, H, W].")
        x = (features - self.feature_mean) / self.feature_std
        return self.head(self.encoder(x))


# facciamo la media delle probabilità per stimare la frazione di gaussiane che teniamo
def expected_fraction(logits: torch.Tensor) -> torch.Tensor:
    return logits.float().sigmoid().mean()


# durante il training campioniamo un peso tra zero e uno per ogni gaussiana
def sample_gates(logits: torch.Tensor, temperature: float, generator: torch.Generator | None = None) -> torch.Tensor:
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Gate temperature must be finite and positive.")
    uniform = torch.rand(
        logits.shape, dtype=torch.float32, device=logits.device, generator=generator
    )
    eps = torch.finfo(uniform.dtype).eps
    noise = torch.logit(uniform.clamp(eps, 1 - eps))
    return torch.sigmoid((logits.float() + noise) / temperature)


# mettiamo le decisioni dei due strati nello stesso ordine delle gaussiane
def _flatten_decisions(gaussians: Gaussians3D, decisions: torch.Tensor) -> torch.Tensor:
    if decisions.ndim != 4 or decisions.shape[1] != 2:
        raise ValueError("Expected decisions shaped [B, 2, H, W].")
    decisions = decisions.flatten(1)
    if decisions.shape != gaussians.opacities.shape:
        raise ValueError("Decisions must match the Gaussian count and batch size.")
    return decisions


# durante il training moltiplichiamo l'opacità di ogni gaussiana per il suo peso
def gated_gaussians(gaussians: Gaussians3D, gates: torch.Tensor) -> Gaussians3D:
    gates = _flatten_decisions(gaussians, gates)
    return gaussians._replace(opacities=gaussians.opacities * gates)


# scegliamo una volta per scena quali gaussiane tenere, usando la soglia o un sorteggio per gaussiana
def select_gaussians(gaussians: Gaussians3D, logits: torch.Tensor, *, mode: str = "threshold", seed: int = 0) -> Gaussians3D:
    if gaussians.opacities.shape[0] != 1:
        raise ValueError("Hard selection requires a single scene.")
    scene_logits = _flatten_decisions(gaussians, logits)[0]
    if mode == "threshold":
        keep = scene_logits >= 0
    elif mode == "sampling":
        rng = torch.Generator(device="cpu").manual_seed(seed)
        draws = torch.rand(scene_logits.shape, generator=rng, device="cpu", dtype=torch.float32)
        keep = draws.to(scene_logits.device) < scene_logits.float().sigmoid()
    else:
        raise ValueError(f"Unknown learned pruning mode: {mode!r}")
    indices = torch.where(keep)[0]
    return Gaussians3D(*(field.index_select(1, indices) for field in gaussians))


# carichiamo i pesi della rete e i valori usati per normalizzare i dati
def load_pruner(checkpoint_path: Path | str, device: torch.device | str = "cpu") -> AdaptivePruner:
    checkpoint = torch.load(checkpoint_path, weights_only=True, map_location="cpu")
    architecture = checkpoint.get("architecture")
    if architecture != AdaptivePruner.architecture:
        raise ValueError(f"Expected a spatial U-Net checkpoint, got architecture {architecture!r}.")
    model = AdaptivePruner()
    model.load_state_dict(checkpoint["model_state"], strict=True)
    return model.to(device).eval()
# DG [END]
