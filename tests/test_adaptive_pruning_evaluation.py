# DG [BEGIN]
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from experiments.adaptive_pruning import evaluate


class TestMatchedSampling(unittest.TestCase):
    # controlliamo che ogni metodo riprenda il proprio conteggio anche se una selezione è vuota
    def test_both_controls_follow_their_scene_counts(self):
        frame = np.zeros((2, 3, 3), dtype=np.float32)
        counts = {"a": {"learned": 5, "sampling": 0}, "b": {"learned": 2, "sampling": 6}}
        expected = {"matched": "learned", "matched_sampling": "sampling"}
        scores = {"sampling": 0.1, "matched_sampling": 0.3}

        def fake_render(scene, arm, model, pruner, renderer, directory, keep=None, repeats=5, warmup=False, seed=0):
            if warmup:
                return None
            name = scene.name.removesuffix("-perfect")
            if arm in expected:
                self.assertEqual(keep, counts[name][expected[arm]])
                count = keep
            else:
                self.assertIsNone(keep)
                count = 6 if arm == "sharp" else counts[name][arm]
            return frame, dict(arm=arm, count=count, source_to_first_render_ms=0.0)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(
                archive=root, metrics_dir=root, data=root, output=root,
                sharp=root, checkpoint=root, repeats=1, prune_seed=17,
            )
            (root / "results").mkdir()
            evaluate.write_json(root / "results/middlebury-inputs.json", {name + "-perfect": {} for name in counts})
            evaluate.write_json(root / "render-protocol.json", {
                "torch_matmul_tf32": evaluate.torch.backends.cuda.matmul.allow_tf32,
                "cudnn_tf32": evaluate.torch.backends.cudnn.allow_tf32,
                "torch_threads": evaluate.torch.get_num_threads(),
            })
            for name in counts:
                archive = root / "renders" / name
                archive.mkdir(parents=True)
                np.save(archive / "sharp.npy", frame)
                evaluate.write_json(archive / "render.json", {"sharp_sha256": evaluate.sha(archive / "sharp.npy")})
            with (
                patch("sharp.models.create_predictor"),
                patch("sharp.models.adaptive_pruning.load_pruner"),
                patch("sharp.utils.gsplat.GSplatRenderer"),
                patch.object(evaluate.torch, "load", return_value={}),
                patch.object(evaluate, "render_arm", side_effect=fake_render),
            ):
                evaluate.render_all(args, list(counts))
            records = []
            for name in counts:
                rows = evaluate.read_json(root / name / "renders.json")
                for control, method in expected.items():
                    self.assertEqual(rows[control]["matched_to"], method)
                    self.assertEqual(rows[control]["count"], rows[method]["count"])
                for arm in (*evaluate.ARMS, "historical_half"):
                    count = 3 if arm == "historical_half" else rows[arm]["count"]
                    score = scores.get(arm, 0.2)
                    records.append(dict(scene=name, arm=arm, count=count, kept_fraction=count / 6, **dict.fromkeys(evaluate.QUALITY, score)))
            evaluate.summarize(root, records)
            summary = evaluate.read_json(root / "summary.json")
            self.assertEqual(summary["scenes"], 2)
            self.assertAlmostEqual(summary["sampling_minus_comparator"]["matched_sampling"]["lpips"], -0.2)
            self.assertAlmostEqual(summary["sampling_minus_comparator"]["sharp"]["dists"], -0.1)
# DG [END]
