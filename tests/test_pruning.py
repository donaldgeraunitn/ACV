# DG [BEGIN]
import unittest

import torch
from sharp.utils.gaussians import Gaussians3D
from sharp.utils.pruning import prune_gaussians


# usiamo la prima coordinata del centro per riconoscere ogni gaussiana dopo il pruning
def indexed_gaussians(opacities: torch.Tensor) -> Gaussians3D:
    rows = torch.arange(opacities.numel(), dtype=torch.float32).view(1, -1, 1)
    return Gaussians3D(
        mean_vectors=rows.expand(-1, -1, 3),
        singular_values=(rows + 1).expand(-1, -1, 3),
        quaternions=(rows + 2).expand(-1, -1, 4),
        colors=(rows + 3).expand(-1, -1, 3),
        opacities=opacities.view(1, -1),
    )


class TestPruning(unittest.TestCase):
    # controlliamo che tenendo tutte le gaussiane venga restituita la scena originale
    def test_keep_all_is_identity(self):
        scene = indexed_gaussians(torch.ones(48))
        image = torch.zeros(1, 3, 3, 8)
        self.assertIs(prune_gaussians(scene, image, (3, 8), 1.0), scene)

    # ripetiamo il campionamento e controlliamo il numero, l'ordine e gli attributi delle gaussiane
    def test_exact_count_and_aligned_attributes(self):
        scene = indexed_gaussians(torch.linspace(0.1, 0.9, 48))
        image = torch.zeros(1, 3, 3, 8)
        result = prune_gaussians(scene, image, (3, 8), 0.45, seed=7)
        replay = prune_gaussians(scene, image, (3, 8), 0.45, seed=7)
        indices = result.mean_vectors[0, :, 0].long()
        self.assertEqual(indices.numel(), 21)
        self.assertTrue((indices[1:] > indices[:-1]).all().item())
        for source, retained, repeated in zip(scene, result, replay):
            self.assertTrue(torch.equal(source.index_select(1, indices), retained))
            self.assertTrue(torch.equal(retained, repeated))

    # con opacità zero controlliamo che il bordo venga selezionato in entrambi gli strati
    def test_vertical_edge_selects_both_layers(self):
        image = torch.zeros(1, 3, 3, 8)
        image[:, :, :, 4:] = 1.0
        scene = indexed_gaussians(torch.zeros(48))
        result = prune_gaussians(scene, image, (3, 8), 0.25)
        indices = result.mean_vectors[0, :, 0].long()
        all_indices = torch.arange(48)
        expected = all_indices[(all_indices % 8 == 3) | (all_indices % 8 == 4)]
        self.assertTrue(torch.equal(indices, expected))

    # controlliamo che su un'immagine uniforme tutte le gaussiane scelte possano venire dallo stesso strato
    def test_flat_image_uses_opacity_without_layer_quota(self):
        image = torch.zeros(1, 3, 3, 8)
        scene = indexed_gaussians(torch.cat((torch.zeros(24), torch.ones(24))))
        result = prune_gaussians(scene, image, (3, 8), 0.5)
        self.assertTrue(torch.equal(result.mean_vectors, scene.mean_vectors[:, 24:]))

    # confrontiamo il campionamento con quello atteso calcolando a mano i pesi sul bordo
    def test_combines_rgb_edges_and_opacity_at_the_source_grid(self):
        image = torch.zeros(1, 3, 6, 16)
        image[:, :, :, 8:] = 1
        scene = indexed_gaussians(torch.linspace(0.1, 0.9, 48))
        weights = scene.opacities.clone().reshape(2, 3, 8)
        weights[:, :, 3:5] += 2 * 0.25
        rng = torch.Generator().manual_seed(19)
        expected = torch.multinomial(weights.flatten(), 15, replacement=False, generator=rng)
        result = prune_gaussians(scene, image, (3, 8), 0.32, seed=19)
        self.assertTrue(torch.equal(result.mean_vectors, scene.mean_vectors[:, expected.sort()[0]]))

    # con tutti i pesi a zero controlliamo che il campionamento sia ripetibile e senza duplicati
    def test_flat_zero_weights_still_sample_without_replacement(self):
        image = torch.zeros(1, 3, 3, 8)
        scene = indexed_gaussians(torch.zeros(48))
        result = prune_gaussians(scene, image, (3, 8), 0.5, seed=17)
        replay = prune_gaussians(scene, image, (3, 8), 0.5, seed=17)
        indices = result.mean_vectors[0, :, 0].long()
        self.assertEqual(indices.numel(), 24)
        self.assertEqual(indices.unique().numel(), 24)
        self.assertTrue(torch.equal(result.mean_vectors, replay.mean_vectors))
# DG [END]
