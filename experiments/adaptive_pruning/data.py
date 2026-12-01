# DG [BEGIN]
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sharp.utils.gaussians import Gaussians3D, unproject_gaussians


# per ogni categoria teniamo la terza, la nona e la quindicesima scena per la validazione
def read_split(assets: Path) -> dict[str, list[dict]]:
    manifest = assets.resolve() / "runs/da3-multicategory68/data/manifest.json"
    source = json.loads(manifest.read_text(encoding="utf-8"))
    rows = [row for row in source["pairs"] if row["split"] == "train"]
    validation = set()
    for category in source["categories"]:
        scenes = sorted({row["scene"] for row in rows if row["category"] == category})
        if len(scenes) != 17:
            raise ValueError(f"Expected 17 scenes in {category}, found {len(scenes)}")
        validation.update(scenes[i] for i in (2, 8, 14))
    split = {"train": [], "val": []}
    for row in rows:
        key = f"{row['scene']}__{row['source_frame']:05}_{row['target_frame']:05}"
        group = "val" if row["scene"] in validation else "train"
        split[group].append(dict(row, id=key, root=manifest.parent))
    if len(split["train"]) != 224 or len(split["val"]) != 48:
        raise ValueError("Incomplete 56/12-scene WildRGB-D split")
    if len({row["id"] for row in split["train"] + split["val"]}) != len(rows):
        raise ValueError("Duplicate pair identifier")
    return split


# inseriamo la calibrazione della camera in una matrice 4x4
def matrix4(values, device):
    matrix = torch.eye(4, device=device)
    matrix[:3, :3] = torch.as_tensor(values, dtype=torch.float32, device=device)
    return matrix.unsqueeze(0)


# carichiamo la foto come tensore rgb alla risoluzione originale
def rgb(path, device):
    with Image.open(path) as image:
        pixels = np.array(image.convert("RGB"))
    return torch.from_numpy(pixels).to(device, torch.float32).permute(2, 0, 1)[None] / 255


# usiamo la profondità per trovare i pixel della vista target che rientrano nel campo della camera sorgente con un margine del 5%
def target_mask(row, source_K, target_K, pose):
    with Image.open(row["root"] / row["target_depth"]) as image:
        depth = torch.from_numpy(np.array(image, dtype=np.float32)).to(pose.device) * 0.001
    h, w = row["height"], row["width"]
    if depth.shape != (h, w):
        raise ValueError(f"Target depth/calibration size mismatch: {row['id']}")
    y, x = torch.meshgrid(
        torch.arange(h, device=pose.device, dtype=torch.float32),
        torch.arange(w, device=pose.device, dtype=torch.float32),
        indexing="ij",
    )
    pixels = torch.stack((x + 0.5, y + 0.5, torch.ones_like(x))).reshape(3, -1)
    target = torch.linalg.solve(target_K[0, :3, :3], pixels) * depth.reshape(1, -1)
    inverse = torch.linalg.inv(pose[0])
    source = inverse[:3, :3] @ target + inverse[:3, 3:]
    xy = (source_K[0, :3, :3] @ source)[:2] / source[2].clamp_min(1e-8)
    mask = (
        (source[2] > 0)
        & ((2 * xy[0] / w - 1).abs() <= 1.05)
        & ((2 * xy[1] / h - 1).abs() <= 1.05)
        & (depth.flatten() > 0)
    )
    return mask.reshape(1, 1, h, w)


# carichiamo le gaussiane, gli input del selettore, le due foto e la loro calibrazione
def load_sample(row, cache: Path, device):
    packed = torch.load(
        cache / (row["id"] + ".pt"), map_location="cpu", mmap=True, weights_only=True
    )
    if packed["id"] != row["id"]:
        raise ValueError("Frozen field and target do not match")
    ks, kt = (matrix4(row[name], device) for name in ("K_source", "K_target"))
    pose = torch.tensor(row["target_from_source"], dtype=torch.float32, device=device)[None]
    source, target = (rgb(row["root"] / row[key], device) for key in ("source", "target"))
    if list(source.shape[2:]) != [row["height"], row["width"]] or source.shape != target.shape:
        raise ValueError(f"RGB/calibration size mismatch: {row['id']}")
    mask = target_mask(row, ks, kt, pose)
    if not mask.any():
        raise ValueError(f"Empty target frustum: {row['id']}")
    return {
        "field": Gaussians3D(*(a.to(device) for a in packed["field"])),
        "features": packed["features"].to(device),
        "source": source,
        "target": target,
        "mask": mask,
        "Ks": ks,
        "Kt": kt,
        "pose": pose,
    }


# leggiamo media e deviazione standard calcolate sulle sole immagini di training
def normalization(cache: Path):
    data = torch.load(cache / "normalization.pt", map_location="cpu", weights_only=True)
    return data["mean"], data["std"]


# scriviamo prima un file temporaneo per evitare di lasciare dati incompleti nella cache
def atomic_save(data, path):
    temporary = path.with_suffix(".partial")
    torch.save(data, temporary)
    temporary.replace(path)


# salviamo le feature del selettore e le gaussiane in coordinate camera per questa coppia
@torch.no_grad()
def prepare_row(model, row, cache, device):
    from sharp.models.adaptive_pruning import gaussian_features

    image = rgb(row["root"] / row["source"], device)
    h, w = image.shape[-2:]
    if (h, w) != (row["height"], row["width"]):
        raise ValueError(f"Image and calibrated camera disagree for {row['id']}")
    image = F.interpolate(image, (1536, 1536), mode="bilinear", align_corners=True)
    ks = matrix4(row["K_source"], device)[0]
    dense = model(image, (ks[0, 0] / w).reshape(1))
    stride = model.init_model.stride
    features = gaussian_features(dense, (1536 // stride, 1536 // stride)).contiguous()
    ks[0] *= 1536 / w
    ks[1] *= 1536 / h
    metric = unproject_gaussians(dense, torch.eye(4, device=device), ks, (1536, 1536))
    if not all(t.isfinite().all() for t in (features, *metric)):
        raise ValueError(f"Nonfinite frozen prediction: {row['id']}")
    std, mean = torch.std_mean(features.double(), dim=(0, 2, 3), unbiased=False)
    payload = {
        "id": row["id"],
        "features": features.cpu(),
        "field": tuple(t.cpu() for t in metric),
        "mean": mean.cpu(),
        "second_moment": (std.square() + mean.square()).cpu(),
    }
    atomic_save(payload, cache / (row["id"] + ".pt"))


# calcoliamo l'hash del file per riconoscere il checkpoint e la versione dei dati
def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


# prepariamo le coppie che mancano nella cache e calcoliamo le statistiche sul training set
def prepare(args):
    from sharp.models import PredictorParams, create_predictor

    assets, cache = args.assets.resolve(), args.cache.resolve()
    split = read_split(assets)
    cache.mkdir(parents=True, exist_ok=True)
    weights = assets / "models/sharp_2572gikvuh.pt"
    protocol = {
        "format": 1,
        "checkpoint_sha256": file_hash(weights),
        "manifest_sha256": file_hash(assets / "runs/da3-multicategory68/data/manifest.json"),
        "split": {key: [row["id"] for row in rows] for key, rows in split.items()},
        "feature_schema": "layer-major: opacity,r,g,b,log_z,log_s0,log_s1,log_s2",
    }
    metadata = cache / "protocol.json"
    if metadata.exists() and json.loads(metadata.read_text()) != protocol:
        raise ValueError("Existing cache uses a different checkpoint, split or format")
    if not metadata.exists():
        tmp = metadata.with_suffix(".partial")
        tmp.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
        tmp.replace(metadata)
    rows = split["train"] + split["val"]
    if args.limit is not None:
        rows = rows[: args.limit]
    pending = [row for row in rows if not (cache / (row["id"] + ".pt")).exists()]
    if pending:
        torch.set_num_threads(6)
        model = create_predictor(PredictorParams())
        model.load_state_dict(torch.load(weights, map_location="cpu", mmap=True, weights_only=True))
        model.requires_grad_(False).eval().to(args.device)
        for i, row in enumerate(pending, 1):
            prepare_row(model, row, cache, args.device)
            print(f"{i}/{len(pending)} prepared {row['id']}", flush=True)
    if all((cache / (row["id"] + ".pt")).is_file() for row in split["train"]):
        means, seconds = [], []
        for row in split["train"]:
            entry = torch.load(cache / (row["id"] + ".pt"), mmap=True, weights_only=True)
            means.append(entry["mean"].clone())
            seconds.append(entry["second_moment"].clone())
        mean = torch.stack(means).mean(0)
        std = (torch.stack(seconds).mean(0) - mean.square()).clamp_min(1e-12).sqrt()
        atomic_save({"mean": mean.float(), "std": std.float()}, cache / "normalization.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int)
    prepare(parser.parse_args())
# DG [END]
