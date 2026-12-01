# DG [BEGIN]
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import vgg


class FeatureGramLoss(nn.Module):
    """Compare four frozen VGG16 feature blocks and their spatial Gram matrices."""

    mean: torch.Tensor
    std: torch.Tensor

    # carichiamo i pesi locali di vgg16 e li teniamo fissi
    def __init__(self, checkpoint: Path):
        super().__init__()
        self.features = vgg.make_layers(vgg.cfgs["D"])[:23]
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.features.load_state_dict(
            {key: state["features." + key] for key in self.features.state_dict()}
        )
        self.requires_grad_(False)
        self.eval()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    # misuriamo quanto si attivano insieme i canali nelle diverse posizioni dell'immagine
    @staticmethod
    def gram(x: torch.Tensor) -> torch.Tensor:
        x = x.flatten(2)
        return (x @ x.transpose(1, 2)) / x.shape[2]

    # confrontiamo le feature delle due immagini e le rispettive matrici di gram
    def forward(self, prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # fuori dalla maschera usiamo la foto reale per avere lo stesso contesto in entrambe le immagini
        x = (torch.where(mask, prediction, target) - self.mean) / self.std
        y = (target.detach() - self.mean) / self.std
        loss = x.new_zeros(())
        for index, layer in enumerate(self.features.children()):
            x = layer(x)
            with torch.no_grad():
                y = layer(y)
            if index in (3, 8, 15, 22):
                loss = loss + F.mse_loss(x, y) + 10 * F.mse_loss(self.gram(x), self.gram(y))
        return loss


# calcoliamo la media sui pixel validi usando la stessa maschera per tutti i canali
def masked_mean(values: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    if mask is None:
        return values.mean()
    selected = mask.expand_as(values)
    return torch.where(selected, values, 0).sum() / selected.sum().clamp_min(1)


# calcoliamo le loss di colore e copertura per ogni vista e aggiungiamo la percettiva per la vista target
def view_losses(rgb, alpha, reference, mask=None, perceptual=None):
    color = masked_mean((rgb - reference).abs(), mask)
    coverage = masked_mean(-alpha.clamp(1e-6, 1).log(), mask)
    terms = {"color": color, "alpha": coverage}
    if perceptual is not None:
        terms["perceptual"] = perceptual(rgb, reference, mask)
    return terms


WEIGHTS = {"color": 1.0, "alpha": 1.0, "perceptual": 3.0}
# DG [END]
