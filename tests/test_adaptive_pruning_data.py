# DG [BEGIN]
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from experiments.adaptive_pruning.data import read_split, target_mask
from PIL import Image


class TestAdaptivePruningData(unittest.TestCase):
    """Exercise the split and projection on independently constructed fixtures."""

    # prepariamo una cartella temporanea per i dati del test
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    # creiamo quattro coppie per ciascuna delle 17 scene di ogni categoria
    def make_manifest(self):
        categories = ["one", "two", "three", "four"]
        rows = [
            dict(
                category=category,
                scene=f"{category}__{scene:02}",
                split="train",
                source_frame=i,
                target_frame=i + 4,
            )
            for category in categories
            for scene in range(17, 0, -1)
            for i in range(4)
        ]
        rows.append(dict(rows[0], scene="external_validation_scene", split="val"))
        path = self.root / "runs/da3-multicategory68/data/manifest.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(dict(categories=categories, pairs=rows)), encoding="utf-8")
        return path, categories

    # controlliamo che le quattro coppie di una scena rimangano nello stesso gruppo
    def test_split_is_by_scene_and_category(self):
        _, categories = self.make_manifest()
        split = read_split(self.root)
        train = {row["scene"] for row in split["train"]}
        held = {row["scene"] for row in split["val"]}
        self.assertEqual(held, {f"{c}__{i:02}" for c in categories for i in (3, 9, 15)})
        self.assertTrue(train.isdisjoint(held))
        self.assertEqual(len(train), 56)
        self.assertNotIn("external_validation_scene", train | held)
        for name, scenes in (("train", train), ("val", held)):
            ids = {row["id"] for row in split[name]}
            self.assertEqual(len(ids), 4 * len(scenes))

    # controlliamo che una coppia duplicata venga segnalata
    def test_duplicate_pair_is_rejected(self):
        path, _ = self.make_manifest()
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["pairs"][1] = manifest["pairs"][0]
        path.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Duplicate pair identifier"):
            read_split(self.root)

    # calcoliamo la maschera usando una focale di quattro pixel
    def mask(self, depth_mm, pose, calibration_hw=None):
        h, w = depth_mm.shape
        shape = calibration_hw or (h, w)
        Image.fromarray(depth_mm).save(self.root / "depth.tif")
        row = dict(
            root=self.root, target_depth="depth.tif", id="toy", height=shape[0], width=shape[1]
        )
        intrinsics = torch.eye(4).unsqueeze(0)
        intrinsics[0, 0, 0] = intrinsics[0, 1, 1] = 4.0
        intrinsics[0, 0, 2] = w / 2
        intrinsics[0, 1, 2] = h / 2
        return target_mask(row, intrinsics, intrinsics, pose[None])

    # con le camere nella stessa posa teniamo solo i pixel con profondità positiva e finita
    def test_identity_excludes_invalid_depth(self):
        depth = np.array([[1000, 0, np.nan, 2000], [np.inf, 1200, -100, 900]], dtype=np.float32)
        actual = self.mask(depth, torch.eye(4))
        self.assertEqual(actual.shape, (1, 1, 2, 4))
        self.assertEqual(actual.dtype, torch.bool)
        np.testing.assert_array_equal(actual[0, 0].numpy(), np.isfinite(depth) & (depth > 0))

    # spostiamo la camera di mezzo metro e controlliamo lo spostamento dei pixel a due profondità
    def test_translation_depends_on_depth_and_pose_direction(self):
        depth = np.array([[1000] * 8, [2000] * 8], dtype=np.uint16)
        pose = torch.eye(4)
        pose[0, 3] = 0.5
        expected = torch.ones(2, 8, dtype=torch.bool)
        expected[0, :2] = False
        expected[1, :1] = False
        self.assertTrue(torch.equal(self.mask(depth, pose)[0, 0], expected))

    # controlliamo i punti dietro la camera e il caso in cui le dimensioni di calibrazione siano errate
    def test_behind_source_and_mismatched_shape(self):
        depth = np.full((3, 4), 1000, dtype=np.uint16)
        pose = torch.eye(4)
        pose[2, 3] = 1.5
        self.assertFalse(self.mask(depth, pose).any())
        with self.assertRaisesRegex(ValueError, "size mismatch"):
            self.mask(depth, pose, calibration_hw=(4, 3))


# DG [END]
