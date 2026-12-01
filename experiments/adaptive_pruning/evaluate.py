# DG [BEGIN]
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import statistics
import sys
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

SOURCE = Path(__file__).resolve().parents[2] / "src"
sys.path.insert(0, str(SOURCE))
ARMS = ("learned", "matched", "sampling", "matched_sampling", "sharp")
MATCHED_TO = {"matched": "learned", "matched_sampling": "sampling"}
QUALITY = ("lpips", "dists", "psnr_db", "ssim_rgb")
MIB = 1024**2


# calcoliamo l'hash del file per verificare che sia quello usato nel confronto
def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


# leggiamo i dati dal file json
def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


# scriviamo il json in un file temporaneo e lo rinominiamo quando è completo
def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


# carichiamo dal percorso indicato il modulo usato per calcolare le metriche
def module_at(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load metric module {name!r} from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# misuriamo il tempo in millisecondi aspettando che la gpu finisca il lavoro
def timed(function, *args):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = function(*args)
    torch.cuda.synchronize()
    return result, (time.perf_counter() - start) * 1000


# campioniamo in base a opacità e bordi tenendo lo stesso numero di gaussiane della rete
def sample_matched(field, image, grid, keep, seed):
    from sharp.utils.pruning import _edge_response

    n = field.opacities.shape[1]
    if not 0 <= keep <= n:
        raise ValueError(f"Count {keep} outside [0, {n}]")
    if keep == n:
        return field
    if keep == 0:
        return type(field)(*(part[:, :0] for part in field))
    score = field.opacities.reshape(-1, math.prod(grid)) + 2 * _edge_response(image, grid)
    weight = score.flatten().to("cpu", torch.float32)
    if not torch.isfinite(weight).all() or (weight < 0).any():
        raise ValueError("Invalid opacity or edge weight")
    rng = torch.Generator(device="cpu").manual_seed(seed)
    if weight.count_nonzero().item() >= keep:
        indices = torch.multinomial(weight, keep, replacement=False, generator=rng)
    else:
        positive = torch.where(weight > 0)[0]
        zero = torch.where(weight == 0)[0]
        extra = torch.randperm(len(zero), generator=rng)[: keep - len(positive)]
        indices = torch.cat((positive, zero[extra]))
    indices = indices.sort().values.to(field.opacities.device)
    return type(field)(*(part.index_select(1, indices) for part in field))


# carichiamo la calibrazione stereo e prepariamo la foto sinistra per sharp
def inputs(scene):
    with Image.open(scene / "im0.png") as file:
        rgb = np.array(file.convert("RGB"))
    h, w = rgb.shape[:2]
    data = dict(
        line.split("=", 1) for line in (scene / "calib.txt").read_text().splitlines() if "=" in line
    )
    if (int(data["width"]), int(data["height"])) != (w, h):
        raise ValueError(f"Calibration dimensions disagree with the source: {scene}")
    cameras = [
        np.fromstring(data[k].strip("[]").replace(";", " "), sep=" ").reshape(3, 3)
        for k in ("cam0", "cam1")
    ]
    left = torch.eye(4, device="cuda")
    left[:3, :3] = torch.as_tensor(cameras[0], device="cuda", dtype=torch.float32)
    left[0] *= 1536 / w
    left[1] *= 1536 / h
    pose = torch.eye(4, device="cuda")[None]
    pose[0, 0, 3] = -float(data["baseline"]) / 1000
    right = torch.as_tensor(cameras[1], device="cuda", dtype=torch.float32)[None]
    f_px = float(cameras[0][0, 0])
    image = torch.from_numpy(rgb).float().to("cuda").permute(2, 0, 1)[None] / 255
    image = F.interpolate(image, (1536, 1536), mode="bilinear", align_corners=True)
    factor = torch.tensor([f_px / w], device="cuda", dtype=torch.float32)
    return image, factor, left, pose, right, f_px, h, w


# generiamo la vista destra con il metodo scelto e misuriamo tempi, memoria e dimensione del ply
def render_arm(scene: Path, arm: str, model, pruner, renderer, directory, keep=None, repeats=5, warmup=False, seed=0):
    from sharp.models.adaptive_pruning import gaussian_features, select_gaussians
    from sharp.utils.gaussians import save_ply, unproject_gaussians

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    image, factor, left, pose, right, f_px, h, w = inputs(scene)
    dense, predict_ms = timed(model, image, factor)
    n = dense.opacities.shape[1]
    stride = model.init_model.stride
    grid = (image.shape[-2] // stride, image.shape[-1] // stride)
    select_ms = 0.0
    if arm in ("learned", "sampling"):
        mode = "threshold" if arm == "learned" else "sampling"

        # scegliamo le gaussiane una volta sola prima di renderizzare le viste
        def select(field_ndc):
            logits = pruner(gaussian_features(field_ndc, grid))
            return select_gaussians(field_ndc, logits, mode=mode, seed=seed)

        field, select_ms = timed(select, dense)
    elif arm in MATCHED_TO:
        field, select_ms = timed(sample_matched, dense, image, grid, keep, 0)
    elif arm == "sharp":
        field = dense
    else:
        raise ValueError(f"Unknown rendering method: {arm!r}")
    count = field.opacities.shape[1]
    del dense, image, factor
    if count:
        field, unproject_ms = timed(
            unproject_gaussians, field, torch.eye(4, device="cuda"), left, (1536, 1536)
        )
    else:
        unproject_ms = 0.0

    # generiamo la vista destra oppure un'immagine nera se la scena è vuota
    def render():
        if count == 0:
            return torch.zeros((1, 3, h, w), device="cuda")
        return renderer(field, pose, right, w, h).color

    color, _ = timed(render)
    if warmup:
        return
    to_first_ms = (time.perf_counter() - start) * 1000
    peak = torch.cuda.max_memory_allocated()
    frame = color[0].permute(1, 2, 0).clamp(0, 1).contiguous().cpu().numpy()
    del color
    if not np.isfinite(frame).all():
        raise ValueError(f"Non-finite rendered color: {scene.name}/{arm}")
    samples, peaks = [], []
    for _ in range(repeats):
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        output, elapsed = timed(render)
        samples.append(elapsed)
        peaks.append(torch.cuda.max_memory_allocated() - before)
        del output
    # misuriamo il file ply esportato, mentre per il rendering usiamo le gaussiane a piena precisione
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        ply = Path(tmp) / "scene.ply"
        serialized, ply_ms = timed(save_ply, field, f_px, (h, w), ply)
        if serialized["vertex"].count != count:
            raise ValueError("Serialized count differs from the compact Gaussian field")
        ply_bytes = ply.stat().st_size
    row = dict(
        arm=arm,
        scene=scene.name.removesuffix("-perfect"),
        count=count,
        dense_count=n,
        kept_fraction=count / n,
        ply_bytes=ply_bytes,
        predict_ms=predict_ms,
        select_ms=select_ms,
        unproject_ms=unproject_ms,
        render_ms=statistics.median(samples),
        export_ms=ply_ms,
        source_to_first_render_ms=to_first_ms,
        pipeline_peak_mib=peak / MIB,
        render_incremental_peak_mib=max(peaks) / MIB,
    )
    if arm == "sampling":
        row["prune_seed"] = seed
    return frame, row


# controlliamo che foto e calibrazione delle scene scelte coincidano con quelle del confronto originale
def audit(args):
    spec = read_json(args.metrics_dir / "results" / "middlebury-inputs.json")
    if len(spec) != 23:
        raise ValueError("Expected the 23-scene Middlebury evaluation manifest")
    all_names = [label.removesuffix("-perfect") for label in sorted(spec)]
    names = args.scenes or all_names
    if len(set(names)) != len(names) or set(names) - set(all_names):
        raise ValueError("Unknown or duplicate scene name")
    for name in names:
        label = name + "-perfect"
        for filename, digest in spec[label].items():
            if sha(args.data / label / filename) != digest:
                raise ValueError(
                    f"Middlebury input differs from the scored benchmark: {label}/{filename}"
                )
    return names


# generiamo la vista destra di ogni scena e misuriamo ogni metodo separatamente
def render_all(args, names):
    from sharp.models import PredictorParams, create_predictor
    from sharp.models.adaptive_pruning import load_pruner
    from sharp.utils.gsplat import GSplatRenderer

    # per il rendering usiamo la stessa precisione del confronto originale
    archive_protocol = read_json(args.archive / "render-protocol.json")
    torch.backends.cuda.matmul.allow_tf32 = archive_protocol["torch_matmul_tf32"]
    torch.backends.cudnn.allow_tf32 = archive_protocol["cudnn_tf32"]
    torch.set_num_threads(archive_protocol["torch_threads"])
    state = torch.load(args.sharp, mmap=True, map_location="cpu", weights_only=True)
    model = create_predictor(PredictorParams())
    model.load_state_dict(state)
    del state
    model.eval().to("cuda")
    pruner = load_pruner(args.checkpoint, device="cuda")
    renderer = GSplatRenderer(color_space="linearRGB").eval()
    labels = sorted(read_json(args.metrics_dir / "results/middlebury-inputs.json"))
    scene_order = {label.removesuffix("-perfect"): i for i, label in enumerate(labels)}
    warmed = False
    for name in names:
        scene = args.data / (name + "-perfect")
        folder = args.output / name
        folder.mkdir(exist_ok=True)
        record = folder / "renders.json"
        if record.is_file():
            print(f"Using completed renders for {name}", flush=True)
            continue
        if not warmed:
            render_arm(scene, "learned", model, pruner, renderer, folder, warmup=True)
            warmed = True
        reference = args.archive / "renders" / name
        meta = read_json(reference / "render.json")
        rows = {}
        scene_seed = (args.prune_seed + scene_order[name]) % (2**63)
        arms = ARMS if scene_order[name] % 2 else ("sharp", "sampling", "matched_sampling", "learned", "matched")
        for arm in arms:
            # per ogni controllo riprendiamo il conteggio effettivo della sua selezione su questa scena
            paired_arm = MATCHED_TO.get(arm)
            keep = rows[paired_arm]["count"] if paired_arm is not None else None
            result = render_arm(
                scene, arm, model, pruner, renderer, folder, keep, args.repeats, seed=scene_seed
            )
            if result is None:
                raise RuntimeError(f"No measured render for {name}/{arm}")
            frame, row = result
            if paired_arm is not None:
                if row["count"] != keep:
                    raise RuntimeError(f"{name}/{arm}: expected {keep} Gaussians from {paired_arm}, got {row['count']}")
                row["matched_to"] = paired_arm
            same = False
            if arm == "sharp":
                archived = reference / "sharp.npy"
                if sha(archived) != meta["sharp_sha256"]:
                    raise ValueError(f"Archived dense render checksum mismatch for {name}")
                original = np.load(archived, mmap_mode="r", allow_pickle=False)
                if original.shape != frame.shape:
                    raise ValueError(f"Archived baseline dimensions disagree for {name}")
                difference = np.abs(original - frame)
                row["archived_max_abs"] = float(difference.max())
                row["archived_mean_abs"] = float(difference.mean(dtype=np.float64))
                del original, difference
                if not 0 <= row["archived_mean_abs"] <= 5e-5:
                    raise ValueError(
                        f"{name}: dense SHARP differs from the archive, "
                        f"mean absolute error {row['archived_mean_abs']:.7g}"
                    )
                same = row["archived_max_abs"] == 0
            row["archived_exact"] = same
            if same:
                row["frame_sha"] = meta["sharp_sha256"]
            else:
                path = folder / (arm + ".npy")
                np.save(path, frame, allow_pickle=False)
                row["frame_sha"] = sha(path)
            rows[arm] = row
            print(
                f"{name} {arm}: {row['count']:,} Gaussians; "
                f"first view {row['source_to_first_render_ms']:.0f} ms",
                flush=True,
            )
        write_json(record, rows)


# recuperiamo le metriche già calcolate e verifichiamo che corrispondano ai rendering archiviati
def historical(args, name):
    folder = args.archive / "renders" / name
    meta = read_json(folder / "render.json")
    scores = read_json(args.archive / "scores" / (name + ".json"))
    sig = scores["signature"]
    if (
        sig["sharp"] != meta["sharp_sha256"]
        or sig["phgs"] != meta["phgs_sha256"]
        or sig["protocol"] != sha(args.archive / "quality-protocol.json")
        or sig["render_meta"] != sha(folder / "render.json")
    ):
        raise ValueError(f"Historical scores are not linked to the verified render for {name}")
    scores = scores["scores"] | read_json(args.archive / "pixel-scores" / (name + ".json"))
    result = {}
    for arm in ("sharp", "phgs"):
        result[arm] = {metric: scores[f"{arm}_{metric}"] for metric in QUALITY}
    result["phgs"] |= {
        "count": meta["phgs_count"],
        "dense_count": meta["sharp_count"],
        "kept_fraction": meta["phgs_count"] / meta["sharp_count"],
    }
    return result


# confrontiamo la vista destra generata con la foto reale alla risoluzione originale
def score_all(args, names):
    import lpips
    from DISTS_pytorch import DISTS

    protocol = read_json(args.archive / "quality-protocol.json")
    checkpoints = args.assets / "cache/torch/hub/checkpoints"
    local_files = {
        "alexnet": checkpoints / "alexnet-owt-7be5be79.pth",
        "vgg16": checkpoints / "vgg16-397923af.pth",
        "lpips_linear": Path(lpips.__file__).parent / "weights/v0.1/alex.pth",
        "dists_alpha_beta": Path(sys.prefix) / "weights.pt",
        "metrics": args.metrics_dir / "metrics.py",
        "inputs": args.metrics_dir / "results/middlebury-inputs.json",
    }
    for name, path in local_files.items():
        if sha(path) != protocol["hashes"][name]:
            raise ValueError(f"Metric weights or protocol differ from the benchmark: {path}")
    if version("lpips") != protocol["lpips"] or version("DISTS-pytorch") != protocol["dists"]:
        raise ValueError("LPIPS/DISTS versions differ from the selected benchmark")
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(4)
    dists = module_at("full_frame_metrics", args.metrics_dir / "metrics.py").dists_full_frame
    ssim = module_at("native_pixel_metrics", args.archive / "pixel_scores.py").ssim_rgb
    percept = lpips.LPIPS(net="alex", version="0.1", verbose=False).eval().cuda()
    structural = DISTS().eval().cuda()
    for name in names:
        folder = args.output / name
        stored = folder / "scores.json"
        if stored.is_file():
            discard_scored_frames(folder, args.keep_renders)
            continue
        rows = read_json(folder / "renders.json")
        with Image.open(args.data / (name + "-perfect") / "im1.png") as im:
            ref = np.asarray(im.convert("RGB"), dtype=np.float32) / 255
        reference = torch.from_numpy(ref).permute(2, 0, 1).cuda()
        history = historical(args, name)
        pairs = [("learned", "sampling"), ("matched", "matched_sampling")]
        if rows["sharp"]["archived_exact"]:
            rows["sharp"].update(history["sharp"])
        else:
            pairs.append(("sharp", "sharp"))
        for first, second in pairs:
            frames = []
            for arm in dict.fromkeys((first, second)):
                path = folder / (arm + ".npy")
                if sha(path) != rows[arm]["frame_sha"]:
                    raise ValueError(f"Render hash mismatch: {name}/{arm}")
                pred = np.load(path, mmap_mode="c", allow_pickle=False)
                mse = np.square(ref - pred).mean(dtype=np.float64)
                rows[arm]["psnr_db"] = -10 * math.log10(max(mse, np.finfo(np.float64).tiny))
                rows[arm]["ssim_rgb"] = ssim(ref, pred)
                frame = torch.from_numpy(pred).permute(2, 0, 1).cuda()
                rows[arm]["lpips"] = percept(reference[None], frame[None], normalize=True).item()
                frames.append(frame)
                del frame, pred
            images = torch.stack((reference, frames[0], frames[-1]))
            left, right = dists(images, structural)
            rows[first]["dists"], rows[second]["dists"] = float(left), float(right)
            del frames, images
        rows["historical_half"] = dict(scene=name, arm="historical_half", **history["phgs"])
        values = list(rows.values())
        write_json(stored, values)
        discard_scored_frames(folder, args.keep_renders)
        print(
            f"{name}: threshold LPIPS {rows['learned']['lpips']:.4f}, DISTS {rows['learned']['dists']:.4f}, "
            f"sampling LPIPS {rows['sampling']['lpips']:.4f}, DISTS {rows['sampling']['dists']:.4f}",
            flush=True,
        )
    return [row for name in names for row in read_json(args.output / name / "scores.json")]


# eliminiamo i rendering temporanei se le metriche sono già salvate e le immagini non servono più
def discard_scored_frames(folder, keep):
    if not keep:
        for arm in ARMS:
            (folder / (arm + ".npy")).unlink(missing_ok=True)


# salviamo le misure per scena, le medie e le differenze tra la rete e gli altri metodi
def summarize(run, records):
    temp = run / "per-scene.tmp"
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(dict.fromkeys(k for r in records for k in r))
        )
        writer.writeheader()
        writer.writerows(records)
    temp.replace(run / "per-scene.csv")
    grouped = {arm: [r for r in records if r["arm"] == arm] for arm in (*ARMS, "historical_half")}
    means = {}
    for arm, rows in grouped.items():
        means[arm] = {
            key: statistics.mean(r[key] for r in rows)
            for key, value in rows[0].items()
            if key != "prune_seed" and type(value) in (int, float)
        }
    paired = {}
    for control, candidate in MATCHED_TO.items():
        paired[f"{candidate}_minus_comparator"] = {
            other: {metric: means[candidate][metric] - means[other][metric] for metric in QUALITY}
            for other in ("sharp", control, "historical_half")
        }
    write_json(
        run / "summary.json",
        {
            "scenes": len(grouped["learned"]),
            "means": means,
            **paired,
            "sampling_minus_threshold": {
                key: means["sampling"][key] - means["learned"][key]
                for key in ("count", "kept_fraction", *QUALITY)
            },
        },
    )


# eseguiamo le fasi di valutazione richieste sulle scene selezionate
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True, help="Local experiment assets root")
    parser.add_argument("--checkpoint", type=Path, help="Validation-selected learned pruner")
    parser.add_argument("--sharp", type=Path, help="Released SHARP checkpoint")
    parser.add_argument("--data", type=Path, help="Middlebury 2014 scene directory")
    parser.add_argument("--archive", type=Path, help="Verified prior benchmark run")
    parser.add_argument(
        "--metrics-dir",
        type=Path,
        help="Project directory with metrics.py and results/middlebury-inputs.json",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--phase", choices=("all", "audit", "render", "score"), default="all")
    parser.add_argument(
        "--scenes", nargs="+", help="Optional explicit scene subset for a smoke run"
    )
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--prune-seed", type=int, default=0, help="Base seed for U-Net sampling.")
    parser.add_argument(
        "--keep-renders",
        action="store_true",
        help="Keep full-resolution NumPy frames after scores are saved",
    )
    args = parser.parse_args()
    args.data = args.data or args.assets / "datasets" / "middlebury2014"
    args.archive = args.archive or args.assets / "runs" / "middlebury-phgs-half"
    args.metrics_dir = (
        args.metrics_dir
        or args.assets / "runs" / "publish-da3-learned" / "experiments" / "da3_full"
    )
    args.sharp = args.sharp or args.assets / "models" / "sharp_2572gikvuh.pt"
    names = audit(args)
    if args.phase == "audit":
        print(f"Verified the source, target and calibration for {len(names)} scenes.")
        return
    if args.output is None or args.checkpoint is None or args.repeats < 1:
        parser.error("Provide --checkpoint, --output and a positive --repeats")
    if not 0 <= args.prune_seed < 2**63:
        parser.error("--prune-seed must be between 0 and 2**63 - 1.")
    if not torch.cuda.is_available():
        parser.error("Full-resolution rendering and perceptual scoring require CUDA")
    os.environ["TORCH_HOME"] = str((args.assets / "cache" / "torch").resolve())
    os.environ["HF_HUB_OFFLINE"] = "1"
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = {
        "sharp": sha(args.sharp),
        "checkpoint": sha(args.checkpoint),
        "evaluator": sha(Path(__file__)),
        "pruner": sha(SOURCE / "sharp/models/adaptive_pruning.py"),
        "metrics": sha(args.metrics_dir / "metrics.py"),
        "ssim": sha(args.archive / "pixel_scores.py"),
        "inputs": sha(args.metrics_dir / "results/middlebury-inputs.json"),
        "archive_render": sha(args.archive / "render-protocol.json"),
        "archive_scores": sha(args.archive / "quality-protocol.json"),
        "keep_renders_after_scoring": args.keep_renders,
        "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name(),
        "render_repeats": args.repeats,
        "learned": "Keep Gaussians with a nonnegative U-Net logit (probability >= 0.5).",
        "sampling": "One independent draw per Gaussian using the same U-Net checkpoint. "
        "Scene seed = (base seed + zero-based index in the sorted full scene list) modulo 2**63.",
        "prune_seed": args.prune_seed,
        "control": "CPU sampling without replacement, opacity + 2*edge, seed 0, matched per scene to the actual count of each U-Net mode",
        "matched_to": MATCHED_TO,
        "timing": "Source decode through first target render per arm; synchronized after warmup. "
        "Export is timed separately. "
        "Render time is the median of additional renders, and VRAM is PyTorch allocated memory. "
        "Dense runs first or last on alternating scenes. Count-matching follows learned pruning "
        "and may benefit from warmed caches or experience later thermal throttling.",
    }
    file = args.output / "protocol.json"
    if protocol["sharp"] != read_json(args.archive / "render-protocol.json")["sharp_weights"]:
        raise ValueError("The baseline requires the original SHARP checkpoint used in the archive")
    if file.is_file() and read_json(file) != protocol:
        raise ValueError("Different weights, code or protocol: select a fresh output directory")
    write_json(file, protocol)
    with torch.inference_mode():
        if args.phase in ("all", "render"):
            render_all(args, names)
        if args.phase in ("all", "score"):
            torch.cuda.empty_cache()
            summarize(args.output, score_all(args, names))


if __name__ == "__main__":
    main()
# DG [END]
