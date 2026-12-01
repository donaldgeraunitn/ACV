# DG [BEGIN]
import copy
import unittest
from types import SimpleNamespace

import torch
from experiments.adaptive_pruning.losses import WEIGHTS
from experiments.adaptive_pruning.train import image_terms, step, verify_dense, views
from sharp.models.adaptive_pruning import (
    AdaptivePruner,
    expected_fraction,
    gated_gaussians,
    sample_gates,
)
from sharp.utils.gaussians import Gaussians3D


# simuliamo due viste di una scena con due strati sovrapposti
def paired_render(field, pose, intrinsics, width, height):
    layers = field.opacities.reshape(1, 2, height, width)
    background = layers[:, 1:2]
    if pose[0, 0, 3].item() > 0:
        background = background.roll(1, dims=-1)
    alpha = 1.0 - (1.0 - layers[:, :1]) * (1.0 - background)
    rgb = torch.cat([layers[:, :1], alpha, background], dim=1)
    return SimpleNamespace(color=rgb, alpha=alpha)


class TestPruningTraining(unittest.TestCase):
    """Check the staged derivative against the end-to-end objective."""

    # controlliamo che calcolare i gradienti una vista alla volta o insieme dia lo stesso risultato
    def test_staged_backward_matches_monolithic_objective(self):
        torch.manual_seed(21)
        h, w = 3, 4
        n = 2 * h * w
        field = Gaussians3D(
            torch.rand(1, n, 3),
            torch.ones(1, n, 3),
            torch.rand(1, n, 4),
            torch.rand(1, n, 3),
            torch.rand(1, n) * 0.8 + 0.1,
        )
        sample = {
            "field": field,
            "features": torch.randn(1, 16, h, w),
            "Ks": torch.eye(4)[None],
            "Kt": torch.eye(4)[None],
            "pose": torch.eye(4)[None],
            "source": torch.rand(1, 3, h, w),
            "target": torch.rand(1, 3, h, w),
            "mask": torch.ones(1, 1, h, w, dtype=torch.bool),
        }
        sample["mask"][:, :, :, 0] = False
        sample["pose"][0, 0, 3] = 0.03

        # per il test usiamo l'errore quadratico sui pixel validi
        def perceptual(prediction, target, mask):
            return ((prediction - target).square() * mask).mean()

        model = AdaptivePruner()
        reference = copy.deepcopy(model)
        logits = reference(sample["features"])
        gates = sample_gates(logits, 0.8, torch.Generator().manual_seed(13))
        masked = gated_gaussians(field, gates)
        reconstruction = logits.new_zeros(())
        for view in views(sample):
            terms = image_terms(paired_render, masked, view, perceptual)
            reconstruction = reconstruction + sum(
                WEIGHTS[key] * value for key, value in terms.items()
            )
        image_grads = torch.autograd.grad(
            reconstruction, tuple(reference.parameters()), retain_graph=True
        )
        expected_image_norm = torch.cat([gradient.flatten() for gradient in image_grads]).norm()
        expected = reconstruction + 0.15 * expected_fraction(logits)
        expected.backward()
        torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.0)

        optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
        self.assertEqual(verify_dense(paired_render, sample), 0)
        for audit in (False, True):
            actual = step(model, optimizer, paired_render, perceptual, sample, 0.15, 0.8, 13, audit)
            self.assertAlmostEqual(actual["objective"], expected.item(), places=5)
            if audit:
                self.assertGreater(actual["grad_reconstruction_parameters_l2"], 0)
                self.assertAlmostEqual(
                    actual["grad_reconstruction_parameters_l2"],
                    expected_image_norm.item(),
                    places=5,
                )
            for a, b in zip(model.parameters(), reference.parameters(), strict=True):
                torch.testing.assert_close(a.grad, b.grad)
# DG [END]
