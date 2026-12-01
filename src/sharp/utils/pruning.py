# DG [BEGIN]
import math

import torch
from torch.nn import functional as F

from sharp.utils.gaussians import Gaussians3D


# misuriamo quanto è forte il bordo in ogni punto della griglia
def _edge_response(image: torch.Tensor, grid_shape: tuple[int, int]) -> torch.Tensor:
    rgb = F.interpolate(image, size=grid_shape, mode="area")
    luminance = 0.299 * rgb[:, :1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]
    kernel = luminance.new_tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]]).view(1, 1, 3, 3)
    padded = F.pad(luminance, (1, 1, 1, 1), mode="replicate")
    return F.conv2d(padded, kernel).abs().flatten() / 4


# campioniamo la frazione richiesta di gaussiane in base all'opacità e ai bordi dell'immagine
@torch.no_grad()
def prune_gaussians(gaussians: Gaussians3D, image: torch.Tensor, grid_shape: tuple[int, int], keep_ratio: float, seed: int = 0) -> Gaussians3D:
    if not 0 < keep_ratio <= 1:
        raise ValueError("keep_ratio must be in (0, 1].")
    if keep_ratio == 1:
        return gaussians
    if gaussians.opacities.ndim != 2 or gaussians.opacities.shape[0] != 1:
        raise ValueError("Supply one Gaussian scene at a time.")
    if image.ndim != 4 or image.shape[:2] != (1, 3):
        raise ValueError("Expected an sRGB image of shape [1, 3, H, W].")
    count = gaussians.opacities.shape[1]
    cells = math.prod(grid_shape)
    if min(grid_shape) < 1 or count == 0 or count % cells:
        raise ValueError("Gaussian count must match whole layers of the source grid.")
    keep = math.floor(keep_ratio * count)
    if keep == 0:
        raise ValueError("keep_ratio retains fewer than one Gaussian.")

    edges = _edge_response(image, grid_shape)
    scores = gaussians.opacities.reshape(-1, cells) + edges
    weights = scores.flatten().to(device="cpu", dtype=torch.float32)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    if not torch.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Pruning weights must be finite and nonnegative.")
    if torch.count_nonzero(weights).item() >= keep:
        selected = torch.multinomial(weights, keep, replacement=False, generator=rng)
    else:
        # se i pesi positivi non bastano, scegliamo a caso tra le gaussiane con peso zero
        positive = torch.where(weights > 0)[0]
        zeros = torch.where(weights == 0)[0]
        fill = torch.randperm(len(zeros), generator=rng)[: keep - len(positive)]
        selected = torch.cat((positive, zeros[fill]))
    indices = selected.sort().values.to(gaussians.opacities.device)
    return Gaussians3D(*(field.index_select(1, indices) for field in gaussians))
# DG [END]
