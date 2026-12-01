# DG [BEGIN]
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import create_autospec

import numpy as np
import torch
from click.testing import CliRunner
from sharp.cli.predict import predict_cli, predict_image
from sharp.models import RGBGaussianPredictor
from sharp.models.adaptive_pruning import (
    AdaptivePruner,
    expected_fraction,
    gated_gaussians,
    gaussian_features,
    load_pruner,
    sample_gates,
    select_gaussians,
)
from sharp.utils.gaussians import Gaussians3D, load_ply, save_ply


# creiamo due strati in cui ogni gaussiana ha una profondità diversa
def scene(height, width):
    indices = torch.arange(2 * height * width).reshape(1, -1)
    depth = 1.0 + indices.float()
    rotations = torch.zeros(1, depth.shape[1], 4)
    rotations[..., 0] = 1.0
    return Gaussians3D(
        mean_vectors=torch.stack((depth * 0.1, depth * 0.2, depth), -1),
        singular_values=depth[..., None].expand(-1, -1, 3) / 100,
        quaternions=rotations,
        colors=depth[..., None].expand(-1, -1, 3) / (indices.numel() + 1),
        opacities=1.0 / depth,
    )


class TestAdaptivePruning(unittest.TestCase):
    """Check training and inference on aligned Gaussian attributes."""

    # controlliamo che i 16 canali seguano lo stesso ordine dei due strati di sharp
    def test_composer_layout(self):
        field = scene(3, 5)
        features = gaussian_features(field, (3, 5))
        for layer in range(2):
            offset = 8 * layer
            ids = slice(15 * layer, 15 * (layer + 1))
            torch.testing.assert_close(features[0, offset].flatten(), field.opacities[0, ids])
            torch.testing.assert_close(
                features[0, offset + 1 : offset + 4].flatten(1).T, field.colors[0, ids]
            )
            torch.testing.assert_close(
                features[0, offset + 4].flatten(), field.mean_vectors[0, ids, 2].log()
            )
            torch.testing.assert_close(
                features[0, offset + 5 : offset + 8].flatten(1).T,
                field.singular_values[0, ids].log(),
            )
        with self.assertRaises(ValueError):
            gaussian_features(field, (5, 6))

    # controlliamo il conteggio atteso e che il gradiente raggiunga il selettore
    def test_train_gate_gradients_and_exact_count_cost(self):
        field = scene(3, 5)
        model = AdaptivePruner()
        logits = model(gaussian_features(field, (3, 5)))
        self.assertEqual(logits.shape, (1, 2, 3, 5))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 42914)
        rng = torch.Generator().manual_seed(9)
        gates = sample_gates(logits, 1.0, rng)
        gated = gated_gaussians(field, gates)
        self.assertIs(gated.colors, field.colors)
        torch.testing.assert_close(gated.opacities, gates.flatten(1) * field.opacities)
        self.assertEqual(expected_fraction(torch.zeros_like(logits)).item(), 0.5)
        objective = gated.opacities.mean() + expected_fraction(logits)
        objective.backward()
        bias = model.head.bias
        if bias is None or bias.grad is None:
            self.fail("Expected a gradient for the pruning head bias.")
        self.assertGreater(bias.grad.norm().item(), 0)
        self.assertTrue(
            all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
        )

    # controlliamo quali gaussiane superano la soglia, anche quando le teniamo tutte o nessuna
    def test_export_matches_modal_decision_and_preserves_attributes(self):
        field = scene(3, 5)
        logits = torch.arange(30).reshape(1, 2, 3, 5) % 3 - 1
        expected = torch.where(logits.flatten() >= 0)[0]
        kept = select_gaussians(field, logits)
        for original, output in zip(field, kept, strict=True):
            torch.testing.assert_close(original.index_select(1, expected), output)
        all_kept = select_gaussians(field, torch.ones_like(logits))
        for source, unchanged in zip(field, all_kept, strict=True):
            torch.testing.assert_close(unchanged, source, rtol=0, atol=0)
        empty = select_gaussians(field, -torch.ones_like(logits))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "empty.ply"
            saved = save_ply(empty, 100, (12, 20), path)
            self.assertEqual(saved["vertex"].count, 0)
            np.testing.assert_array_equal(saved["disparity"]["disparity"], [0, 0])
            reloaded, meta = load_ply(path)
            self.assertEqual(meta.resolution_px, (20, 12))
            self.assertEqual(reloaded.opacities.shape, (1, 0))

    # testiamo il sorteggio sui due strati e controlliamo che gli attributi restino allineati
    def test_sampling_uses_each_probability_and_a_local_seed(self):
        field = scene(3, 5)
        probabilities = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0]).repeat(6)
        logits = probabilities.logit().reshape(1, 2, 3, 5)
        rng_state = torch.random.get_rng_state()
        for seed in (0, 23):
            with self.subTest(seed=seed):
                rng = torch.Generator(device="cpu").manual_seed(seed)
                draws = torch.rand(probabilities.shape, generator=rng)
                indices = torch.where(draws < probabilities)[0]
                kept = select_gaussians(field, logits, mode="sampling", seed=seed)
                for original, selected in zip(field, kept, strict=True):
                    torch.testing.assert_close(selected, original.index_select(1, indices), rtol=0, atol=0)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng_state))

    # controlliamo che il sorteggio possa tenere tutte le gaussiane oppure nessuna
    def test_sampling_accepts_full_and_empty_scenes(self):
        field = scene(2, 3)
        for logit, count in ((float("-inf"), 0), (float("inf"), 12)):
            with self.subTest(logit=logit):
                logits = torch.full((1, 2, 2, 3), logit)
                selected = select_gaussians(field, logits, mode="sampling")
                self.assertEqual(selected.opacities.shape, (1, count))

    # ricarichiamo il checkpoint e confrontiamo i punteggi e i valori di normalizzazione
    def test_spatial_checkpoint_reproduces_logits_and_normalization(self):
        features = gaussian_features(scene(5, 7), (5, 7))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            model = AdaptivePruner()
            model.set_normalization(features.mean((0, 2, 3)), features.std((0, 2, 3)))
            expected = model(features)
            torch.save({"architecture": "spatial", "model_state": model.state_dict()}, path)
            loaded = load_pruner(path)
            self.assertFalse(loaded.training)
            torch.testing.assert_close(loaded(features), expected, rtol=0, atol=0)
            torch.testing.assert_close(loaded.feature_mean, model.feature_mean)
            torch.testing.assert_close(loaded.feature_std, model.feature_std)

    # controlliamo che il caricamento segnali un'architettura mancante o incompatibile
    def test_checkpoint_requires_spatial_architecture(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            for metadata in ({"architecture": "unsupported"}, {}):
                with self.subTest(metadata=metadata):
                    torch.save(metadata, path)
                    with self.assertRaisesRegex(ValueError, "spatial"):
                        load_pruner(path)

    # controlliamo che il comando rifiuti il checkpoint e la percentuale fissa usati insieme
    def test_cli_rejects_conflicting_modes_before_loading_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "model.pt"
            weights.touch()
            result = CliRunner().invoke(
                predict_cli,
                ["-i", tmp, "-o", tmp, "--pruner-checkpoint", str(weights), "--keep-ratio", "0.5"],
            )
        self.assertEqual(result.exit_code, 2)
        self.assertIn("Choose either", result.output)

    # il sorteggio della rete richiede i pesi del selettore
    def test_cli_sampling_requires_pruner_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = CliRunner().invoke(predict_cli, ["-i", tmp, "-o", tmp, "--pruner-mode", "sampling"])
        self.assertEqual(result.exit_code, 2)
        self.assertIn("--pruner-mode requires --pruner-checkpoint", result.output)

    # controlliamo quali gaussiane restituisce sharp quando applichiamo il selettore
    def test_native_prediction_enters_learned_branch(self):
        # usiamo una scena fissa per verificare solo la scelta delle gaussiane
        predictor = create_autospec(RGBGaussianPredictor, instance=True)
        predictor.init_model = SimpleNamespace(stride=768)
        predictor.return_value = scene(2, 2)

        image = np.zeros((12, 16, 3), dtype=np.uint8)
        pruner = AdaptivePruner()
        bias = pruner.head.bias
        if bias is None:
            self.fail("Expected a bias in the pruning head.")
        with torch.no_grad():
            pruner.head.weight.zero_()
            bias[:] = torch.tensor([-1.0, 1.0])
        original = predict_image(predictor, image, 20.0, torch.device("cpu"))
        compact = predict_image(predictor, image, 20.0, torch.device("cpu"), pruner=pruner)
        for full, kept in zip(original, compact, strict=True):
            torch.testing.assert_close(kept, full[:, 4:])
        logits = bias.detach().reshape(1, 2, 1, 1).expand(1, 2, 2, 2)
        expected = select_gaussians(original, logits, mode="sampling", seed=19)
        sampled = predict_image(
            predictor, image, 20.0, torch.device("cpu"), pruner=pruner, pruner_mode="sampling", prune_seed=19
        )
        for kept, reference in zip(sampled, expected, strict=True):
            torch.testing.assert_close(kept, reference)
        with torch.no_grad():
            bias.fill_(-1.0)
        empty = predict_image(predictor, image, 20.0, torch.device("cpu"), pruner=pruner)
        self.assertEqual(empty.opacities.shape, (1, 0))
# DG [END]
