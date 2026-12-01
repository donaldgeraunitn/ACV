# DG [BEGIN]
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import torch
from sharp.models.adaptive_pruning import (
    AdaptivePruner,
    expected_fraction,
    gated_gaussians,
    sample_gates,
    select_gaussians,
)
from sharp.utils.gsplat import GSplatRenderer
from torch.utils.checkpoint import checkpoint

from . import data
from .losses import WEIGHTS, FeatureGramLoss, view_losses


# scriviamo prima in un file temporaneo per evitare di salvare un checkpoint o un report incompleto
def atomic_save(payload, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".json":
        temporary.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    else:
        torch.save(payload, temporary)
    temporary.replace(path)


# calcoliamo colore e opacità per una vista, anche quando la scena è vuota
def render(renderer, field, pose, intrinsics, reference):
    height, width = reference.shape[-2:]
    if field.opacities.numel() == 0:
        return torch.zeros_like(reference), torch.zeros_like(reference[:, :1])
    output = renderer(field, pose, intrinsics, width, height)
    return output.color, output.alpha


# per ogni vista prendiamo la posa, i parametri della camera e la foto di riferimento
def views(sample):
    identity = torch.eye(4, device=sample["pose"].device, dtype=sample["pose"].dtype)[None]
    yield "source", identity, sample["Ks"], sample["source"], None
    yield "target", sample["pose"], sample["Kt"], sample["target"], sample["mask"]


# calcoliamo le loss per una vista e usiamo quella percettiva solo per la vista target
def image_terms(renderer, field, view, perceptual):
    name, pose, camera, reference, mask = view
    rgb, alpha = render(renderer, field, pose, camera, reference)
    return view_losses(rgb, alpha, reference, mask, perceptual if name == "target" else None)


# sommiamo i valori delle loss delle due viste senza conservare il grafo del rendering
def add_measurements(values, terms):
    for name, term in terms.items():
        values[name] = values.get(name, 0.0) + term.detach().item()


# sommiamo le loss delle due viste e aggiungiamo una sola volta la penalità sul conteggio
def record_objective(values, cost):
    values["objective"] = (
        sum(WEIGHTS[key] * values[key] for key in WEIGHTS) + cost * values["fraction"]
    )
    if not all(math.isfinite(value) for value in values.values()):
        raise FloatingPointError(f"Nonfinite loss or gradient: {values}")


# aggiorniamo la rete usando i gradienti delle due viste e la penalità sul conteggio
def step(model: AdaptivePruner, optimizer, renderer, perceptual, sample, cost, temperature, seed, audit=False):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = checkpoint(model, sample["features"], use_reentrant=False)
    if not isinstance(logits, torch.Tensor):
        raise TypeError("The pruning model must return a tensor of logits.")
    rng = torch.Generator(device=logits.device).manual_seed(seed)
    gates = sample_gates(logits, temperature, generator=rng)
    fraction = expected_fraction(logits)
    masked = gated_gaussians(sample["field"], gates)
    # usiamo la stessa maschera per le due viste e calcoliamo i gradienti una vista alla volta
    opacity_leaf = masked.opacities.detach().requires_grad_(True)
    field = masked._replace(opacities=opacity_leaf)
    grad_alpha = torch.zeros_like(opacity_leaf)
    component_grads = {}
    values = {"fraction": fraction.detach().item()}
    for view in views(sample):
        terms = image_terms(renderer, field, view, perceptual)
        add_measurements(values, terms)
        if audit:
            for i, (name, value) in enumerate(terms.items()):
                grad = torch.autograd.grad(
                    WEIGHTS[name] * value, opacity_leaf, retain_graph=i + 1 < len(terms)
                )[0]
                if name not in component_grads:
                    component_grads[name] = torch.zeros_like(grad)
                component_grads[name].add_(grad)
                grad_alpha.add_(grad)
        else:
            objective = sum(
                (WEIGHTS[name] * value for name, value in terms.items()),
                start=opacity_leaf.new_zeros(()),
            )
            grad_alpha.add_(torch.autograd.grad(objective, opacity_leaf)[0])
        del terms
    if audit:
        # misuriamo sui logit il gradiente di ogni termine della loss con il suo peso
        for name, grad in component_grads.items():
            derivative = torch.autograd.grad(masked.opacities, logits, grad, retain_graph=True)[0]
            values[f"grad_{name}_logits_l2"] = derivative.norm().item()
        derivative = torch.autograd.grad(fraction, logits, retain_graph=True)[0]
        values["grad_fraction_logits_l2_unweighted"] = derivative.norm().item()
        values["grad_cost_logits_l2"] = cost * derivative.norm().item()
        image_grads = torch.autograd.grad(
            masked.opacities, tuple(model.parameters()), grad_alpha, retain_graph=True
        )
        values["grad_reconstruction_parameters_l2"] = (
            torch.stack([gradient.norm() for gradient in image_grads]).norm().item()
        )
    torch.autograd.backward((masked.opacities, fraction), (grad_alpha, fraction.new_tensor(cost)))
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    values["grad_parameters_l2"] = norm.item()
    record_objective(values, cost)
    optimizer.step()
    return values


# sulle scene di validazione misuriamo la loss e contiamo quante gaussiane restano dopo il pruning
@torch.no_grad()
def validate(model, renderer, perceptual, rows, cache, device, cost, *, mode: str = "threshold", seed: int = 0):
    model.eval()
    records = []
    for index, row in enumerate(rows):
        sample = data.load_sample(row, cache, device)
        logits = model(sample["features"])
        scene_seed = (seed + index) % (2**63)
        field = select_gaussians(sample["field"], logits, mode=mode, seed=scene_seed)
        count = field.opacities.numel()
        values = {
            "fraction": count / logits.numel(),
            "expected_fraction": expected_fraction(logits).item(),
        }
        for view in views(sample):
            add_measurements(values, image_terms(renderer, field, view, perceptual))
        record_objective(values, cost)
        record = dict(values, id=row["id"], scene=row["scene"], retained=count)
        if mode == "sampling":
            record["prune_seed"] = scene_seed
        records.append(record)
        del sample, field, logits
    keys = ("objective", "fraction", "expected_fraction", *WEIGHTS)
    return {k: sum(r[k] for r in records) / len(records) for k in keys}, records


# controlliamo che tenendo tutte le gaussiane si ottengano gli stessi attributi e lo stesso rendering
@torch.no_grad()
def verify_dense(renderer, sample):
    dense = sample["field"]
    _, pose, K, reference, _ = list(views(sample))[-1]
    logits = torch.ones_like(dense.opacities).reshape(1, 2, *sample["features"].shape[-2:])
    selected = select_gaussians(dense, logits)
    if any(not torch.equal(x, y) for x, y in zip(dense, selected)):
        raise RuntimeError("Keeping all Gaussians changed their attributes.")
    rgb, alpha = render(renderer, dense, pose, K, reference)
    other_rgb, other_alpha = render(renderer, selected, pose, K, reference)
    error = max((rgb - other_rgb).abs().max().item(), (alpha - other_alpha).abs().max().item())
    if error > 1e-5:
        raise RuntimeError(f"Dense render parity failed: max error {error:g}")
    return error


# addestriamo la rete e salviamo il checkpoint con la loss di validazione più bassa
def run(args):
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    split = data.read_split(args.assets)
    val_rows = split["val"]
    train_rows = split["train"]
    keys = [str(row["id"]) for row in train_rows + val_rows]
    cache_protocol = json.loads((args.cache / "protocol.json").read_text(encoding="utf-8"))
    canonical_protocol = json.dumps(cache_protocol, sort_keys=True, separators=(",", ":")).encode()
    vgg_file = args.assets / "cache/torch/hub/checkpoints/vgg16-397923af.pth"
    config = {
        "architecture": AdaptivePruner.architecture,
        "cost": args.cost,
        "lr": args.lr,
        "seed": args.seed,
        "patience": args.patience,
        "protocol": 2,
        "objective_version": "two-view-rgb-alpha-target-masked-vgg16-gram-and-count-v1",
        "image_loss_weights": WEIGHTS,
        "gaussian_features": cache_protocol["feature_schema"],
        "cache_protocol_sha256": hashlib.sha256(canonical_protocol).hexdigest(),
        "vgg16_sha256": data.file_hash(vgg_file),
        "train_pairs": len(train_rows),
        "val_pairs": len(val_rows),
        "order_sha256": hashlib.sha256("\n".join(keys).encode()).hexdigest(),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    latest = args.output / "last.pt"
    if latest.exists() and not args.resume and not args.smoke:
        raise FileExistsError(f"{latest} already exists, use --resume or another output directory.")
    model = AdaptivePruner()
    if args.smoke and not (args.cache / "normalization.pt").is_file():
        entry = torch.load(args.cache / (train_rows[0]["id"] + ".pt"), mmap=True, weights_only=True)
        mean = entry["mean"]
        std = (entry["second_moment"] - mean.square()).clamp_min(1e-12).sqrt()
        del entry
    else:
        mean, std = data.normalization(args.cache)
    model.set_normalization(mean, std)
    stats = torch.cat((mean.reshape(-1), std.reshape(-1))).float().contiguous().numpy()
    config["normalization_sha256"] = hashlib.sha256(stats.tobytes()).hexdigest()
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    perceptual = FeatureGramLoss(vgg_file).to(device)
    renderer = GSplatRenderer(color_space="linearRGB").eval()
    start, best, stale = 0, math.inf, 0
    if args.resume:
        saved = torch.load(latest, map_location="cpu", weights_only=True)
        architecture = saved.get("architecture")
        if architecture != config["architecture"]:
            raise ValueError(
                f"Expected a spatial U-Net checkpoint, got architecture {architecture!r}."
            )
        if saved["config"] != config:
            raise ValueError("Checkpoint and current run configurations differ.")
        model.load_state_dict(saved["model_state"])
        optimizer.load_state_dict(saved["optimizer_state"])
        start, best, stale = saved["epoch"], saved["best"], saved["stale"]
    if args.smoke:
        sample = data.load_sample(train_rows[0], args.cache, device)
        error = verify_dense(renderer, sample)
        values = step(
            model, optimizer, renderer, perceptual, sample, args.cost, 1.0, args.seed, audit=True
        )
        if values["grad_reconstruction_parameters_l2"] <= 0:
            raise RuntimeError("No reconstruction gradient reached the scorer.")
        result = {
            "id": train_rows[0]["id"],
            "dense_max_error": error,
            **values,
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        }
        atomic_save(result, args.output / "smoke.json")
        print(json.dumps(result), flush=True)
        return
    for epoch in range(start, args.epochs):
        if stale >= args.patience:
            break
        clock = time.monotonic()
        order = torch.randperm(
            len(train_rows), generator=torch.Generator().manual_seed(args.seed + epoch)
        )
        sums = {}
        torch.cuda.reset_peak_memory_stats()
        for index, row_index in enumerate(order.tolist()):
            row = train_rows[row_index]
            sample = data.load_sample(row, args.cache, device)
            progress = epoch + (index + 1) / len(order)
            temperature = max(0.25, 1.0 - 0.75 * (progress / 4))
            effective_cost = args.cost * min(1.0, progress)
            global_step = epoch * len(order) + index
            values = step(
                model,
                optimizer,
                renderer,
                perceptual,
                sample,
                effective_cost,
                temperature,
                args.seed + global_step,
                audit=(index == 0),
            )
            if index == 0:
                atomic_save(
                    dict(values, id=row["id"], cost=effective_cost, temperature=temperature),
                    args.output / f"gradient-epoch-{epoch + 1:02d}.json",
                )
            for name in ("objective", "fraction", *WEIGHTS, "grad_parameters_l2"):
                sums[name] = sums.get(name, 0.0) + values[name]
            if (index + 1) % 16 == 0 or index == 0:
                print(
                    f"Epoch {epoch + 1} step {index + 1}/{len(order)} "
                    f"loss={sums['objective'] / (index + 1):.5f} "
                    f"E[keep]={sums['fraction'] / (index + 1):.3f}",
                    flush=True,
                )
            del sample
        validation, records = validate(
            model, renderer, perceptual, val_rows, args.cache, device, args.cost
        )
        info = {
            "epoch": epoch + 1,
            "train": {k: v / len(order) for k, v in sums.items()},
            "validation": validation,
            "validation_pairs": records,
            "seconds": time.monotonic() - clock,
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        }
        improved = validation["objective"] < best
        if improved:
            best, stale = validation["objective"], 0
        else:
            stale += 1
        state = {
            "model_state": model.state_dict(),
            "architecture": config["architecture"],
            "epoch": epoch + 1,
            "config": config,
            "validation": validation,
        }
        atomic_save(info, args.output / f"epoch-{epoch + 1:02d}.json")
        if improved:
            atomic_save(state, args.output / "best.pt")
        atomic_save(
            dict(state, optimizer_state=optimizer.state_dict(), best=best, stale=stale), latest
        )
        print(f"Completed epoch {epoch + 1}: {validation}; {info['seconds']:.1f} s", flush=True)


# leggiamo i parametri da riga di comando e avviamo il training
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("assets", "cache", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument(
        "--cost", type=float, required=True, help="Cost for an expected retained fraction of one."
    )
    parser.add_argument("--epochs", default=20, type=int)
    parser.add_argument("--patience", default=4, type=int)
    parser.add_argument("--lr", default=1e-3, type=float)
    parser.add_argument("--seed", default=19, type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument(
        "--smoke", action="store_true", help="Verify dense rendering and run one audited update."
    )
    args = parser.parse_args()
    if not math.isfinite(args.cost) or args.cost < 0 or min(args.epochs, args.patience) < 1:
        parser.error("Specify a finite nonnegative cost and positive epoch and patience counts.")
    run(args)


if __name__ == "__main__":
    main()
# DG [END]
