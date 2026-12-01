# DG [BEGIN]
import argparse
from pathlib import Path

import torch
from sharp.models.adaptive_pruning import load_pruner
from sharp.utils.gsplat import GSplatRenderer

from . import data
from .losses import FeatureGramLoss
from .train import atomic_save, validate


# confrontiamo soglia e campionamento sulle stesse coppie di validazione
def main():
    parser = argparse.ArgumentParser()
    for name in ("assets", "cache", "checkpoint", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda")
    torch.set_num_threads(4)
    rows = data.read_split(args.assets)["val"]
    model = load_pruner(args.checkpoint, device)
    renderer = GSplatRenderer(color_space="linearRGB").to(device).eval()
    perceptual = FeatureGramLoss(args.assets / "cache/torch/hub/checkpoints/vgg16-397923af.pth").to(device).eval()
    results = []
    for mode, seed in (("threshold", 0), ("sampling", 0), ("sampling", 1), ("sampling", 2)):
        # usiamo solo la ricostruzione per confrontare reti addestrate con penalità diverse
        means, pairs = validate(model, renderer, perceptual, rows, args.cache, device, 0.0, mode=mode, seed=seed)
        for record in (means, *pairs):
            record["reconstruction"] = record.pop("objective")
        results.append(dict(mode=mode, seed=seed if mode == "sampling" else None, means=means, pairs=pairs))
        print(f"{mode} seed={seed}: kept={means['fraction']:.4f}, reconstruction={means['reconstruction']:.4f}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_save({
        "checkpoint_sha256": data.file_hash(args.checkpoint),
        "cache_protocol_file_sha256": data.file_hash(args.cache / "protocol.json"),
        "scenes": len({row["scene"] for row in rows}),
        "pairs": len(rows),
        "results": results,
    }, args.output)


if __name__ == "__main__":
    main()
# DG [END]
