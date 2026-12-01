"""Contains `sharp predict` CLI implementation.

For licensing see accompanying LICENSE file.
Copyright (C) 2025 Apple Inc. All Rights Reserved.
"""

from __future__ import annotations

import logging
from pathlib import Path

import click
import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.data

from sharp.models import (
    PredictorParams,
    RGBGaussianPredictor,
    create_predictor,
)

# DG [BEGIN]
from sharp.models.adaptive_pruning import (
    AdaptivePruner,
    gaussian_features,
    load_pruner,
    select_gaussians,
)

# DG [END]
from sharp.utils import io
from sharp.utils import logging as logging_utils
from sharp.utils.gaussians import (
    Gaussians3D,
    SceneMetaData,
    save_ply,
    unproject_gaussians,
)

# DG [BEGIN]
from sharp.utils.pruning import prune_gaussians

# DG [END]
from .render import render_gaussians

LOGGER = logging.getLogger(__name__)

DEFAULT_MODEL_URL = "https://ml-site.cdn-apple.com/models/sharp/sharp_2572gikvuh.pt"


@click.command()
@click.option(
    "-i",
    "--input-path",
    type=click.Path(path_type=Path, exists=True),
    help="Path to an image or containing a list of images.",
    required=True,
)
@click.option(
    "-o",
    "--output-path",
    type=click.Path(path_type=Path, file_okay=False),
    help="Path to save the predicted Gaussians and renderings.",
    required=True,
)
@click.option(
    "-c",
    "--checkpoint-path",
    type=click.Path(path_type=Path, dir_okay=False),
    default=None,
    help="Path to the .pt checkpoint. If not provided, downloads the default model automatically.",
    required=False,
)
@click.option(
    "--render/--no-render",
    "with_rendering",
    is_flag=True,
    default=False,
    help="Whether to render trajectory for checkpoint.",
)
@click.option(
    "--device",
    type=str,
    default="default",
    help="Device to run on. ['cpu', 'mps', 'cuda']",
)
@click.option("-v", "--verbose", is_flag=True, help="Activate debug logs.")

# DG [BEGIN]
@click.option(
    "--pruner-checkpoint",
    type=click.Path(path_type=Path, dir_okay=False, exists=True),
    help="Select Gaussians with a trained adaptive pruning model.",
)

@click.option(
    "--pruner-mode",
    type=click.Choice(("threshold", "sampling")),
    help="With --pruner-checkpoint, use the 0.5 threshold (default) or sample once per Gaussian.",
)

@click.option(
    "--keep-ratio",
    type=click.FloatRange(0, 1, min_open=True),
    default=1.0,
    show_default=True,
    help="Fraction of Gaussians to keep with sampling. 1 disables pruning.",
)

@click.option(
    "--prune-seed",
    type=click.IntRange(0, 2**63 - 1),
    default=0,
    show_default=True,
    help="Random seed for sampling each scene.",
)
# DG [END]

def predict_cli(
    input_path: Path,
    output_path: Path,
    checkpoint_path: Path,
    with_rendering: bool,
    device: str,
    verbose: bool,
    # DG [BEGIN]
    keep_ratio: float = 1.0,
    prune_seed: int = 0,
    pruner_checkpoint: Path | None = None,
    pruner_mode: str | None = None,
    # DG [END]
):
    """Predict Gaussians from input images."""
    logging_utils.configure(logging.DEBUG if verbose else logging.INFO)
    # DG [BEGIN]
    if pruner_checkpoint is not None and keep_ratio != 1.0:
        raise click.UsageError("Choose either --pruner-checkpoint or a fixed --keep-ratio.")
    if pruner_mode is not None and pruner_checkpoint is None:
        raise click.UsageError("--pruner-mode requires --pruner-checkpoint.")
    # DG [END]

    extensions = io.get_supported_image_extensions()

    image_paths = []
    if input_path.is_file():
        if input_path.suffix in extensions:
            image_paths = [input_path]
    else:
        for ext in extensions:
            image_paths.extend(list(input_path.glob(f"**/*{ext}")))

    if len(image_paths) == 0:
        LOGGER.info("No valid images found. Input was %s.", input_path)
        return

    LOGGER.info("Processing %d valid image files.", len(image_paths))

    if device == "default":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    LOGGER.info("Using device %s", device)
    # DG [BEGIN]
    pruner = load_pruner(pruner_checkpoint, device) if pruner_checkpoint is not None else None
    # DG [END]

    if with_rendering and device != "cuda":
        LOGGER.warning("Can only run rendering with gsplat on CUDA. Rendering is disabled.")
        with_rendering = False

    # Load or download checkpoint
    if checkpoint_path is None:
        LOGGER.info("No checkpoint provided. Downloading default model from %s", DEFAULT_MODEL_URL)
        state_dict = torch.hub.load_state_dict_from_url(DEFAULT_MODEL_URL, progress=True)
    else:
        LOGGER.info("Loading checkpoint from %s", checkpoint_path)
        state_dict = torch.load(checkpoint_path, weights_only=True)

    gaussian_predictor = create_predictor(PredictorParams())
    gaussian_predictor.load_state_dict(state_dict)
    gaussian_predictor.eval()
    gaussian_predictor.to(device)

    output_path.mkdir(exist_ok=True, parents=True)

    for image_path in image_paths:
        LOGGER.info("Processing %s", image_path)
        image, _, f_px = io.load_rgb(image_path)
        height, width = image.shape[:2]
        intrinsics = torch.tensor(
            [
                [f_px, 0, (width - 1) / 2.0, 0],
                [0, f_px, (height - 1) / 2.0, 0],
                [0, 0, 1, 0],
                [0, 0, 0, 1],
            ],
            device=device,
            dtype=torch.float32,
        )
        gaussians = predict_image(
            gaussian_predictor,
            image,
            f_px,
            torch.device(device),
            # DG [BEGIN]
            keep_ratio = keep_ratio,
            prune_seed = prune_seed,
            pruner=pruner,
            pruner_mode=pruner_mode,
            # DG [END]
        )

        LOGGER.info("Saving 3DGS to %s", output_path)
        save_ply(gaussians, f_px, (height, width), output_path / f"{image_path.stem}.ply")

        if with_rendering:
            # DG [BEGIN]
            if gaussians.opacities.shape[1] == 0:
                LOGGER.warning("Empty scene saved; no camera trajectory can be inferred.")
                continue
            # DG [END]
            output_video_path = (output_path / image_path.stem).with_suffix(".mp4")
            LOGGER.info("Rendering trajectory to %s", output_video_path)

            metadata = SceneMetaData(intrinsics[0, 0].item(), (width, height), "linearRGB")
            render_gaussians(gaussians, metadata, output_video_path)


@torch.no_grad()
def predict_image(
    predictor: RGBGaussianPredictor,
    image: np.ndarray,
    f_px: float,
    device: torch.device,
    # DG [BEGIN]
    *,
    keep_ratio: float = 1.0,
    prune_seed: int = 0,
    pruner: AdaptivePruner | None = None,
    pruner_mode: str | None = None,
    # DG [END]
) -> Gaussians3D:
    """Predict Gaussians from an image."""
    internal_shape = (1536, 1536)

    LOGGER.info("Running preprocessing.")
    image_pt = torch.from_numpy(image.copy()).float().to(device).permute(2, 0, 1) / 255.0
    _, height, width = image_pt.shape
    disparity_factor = torch.tensor([f_px / width]).float().to(device)

    image_resized_pt = F.interpolate(
        image_pt[None],
        size=(internal_shape[1], internal_shape[0]),
        mode="bilinear",
        align_corners=True,
    )

    # Predict Gaussians in the NDC space.
    LOGGER.info("Running inference.")
    gaussians_ndc = predictor(image_resized_pt, disparity_factor)
    # DG [BEGIN]
    if pruner_mode is not None and pruner is None:
        raise ValueError("A learned pruning mode requires a pruner.")
    if keep_ratio != 1.0 or pruner is not None:
        if pruner is not None and keep_ratio != 1.0:
            raise ValueError("Learned pruning and fixed-ratio sampling are mutually exclusive.")
        stride = getattr(predictor.init_model, "stride", None)
        if not isinstance(stride, int) or stride < 1:
            raise ValueError("Gaussian pruning requires a positive integer initializer stride.")
        grid_shape = (image_resized_pt.shape[-2] // stride, image_resized_pt.shape[-1] // stride)
        total = gaussians_ndc.opacities.shape[1]
        if pruner is None:
            gaussians_ndc = prune_gaussians(
                gaussians_ndc, image_resized_pt, grid_shape, keep_ratio, prune_seed
            )
        else:
            logits = pruner(gaussian_features(gaussians_ndc, grid_shape))
            mode = "threshold" if pruner_mode is None else pruner_mode
            gaussians_ndc = select_gaussians(gaussians_ndc, logits, mode=mode, seed=prune_seed)
        LOGGER.info("Kept %d of %d Gaussians.", gaussians_ndc.opacities.shape[1], total)
        if gaussians_ndc.opacities.shape[1] == 0:
            return gaussians_ndc
    # DG [END]

    LOGGER.info("Running postprocessing.")
    intrinsics = (
        torch.tensor(
            [
                [f_px, 0, width / 2, 0],
                [0, f_px, height / 2, 0],
                [0, 0, 1, 0],
                [0, 0, 0, 1],
            ]
        )
        .float()
        .to(device)
    )
    intrinsics_resized = intrinsics.clone()
    intrinsics_resized[0] *= internal_shape[0] / width
    intrinsics_resized[1] *= internal_shape[1] / height

    # Convert Gaussians to metrics space.
    gaussians = unproject_gaussians(
        gaussians_ndc, torch.eye(4).to(device), intrinsics_resized, internal_shape
    )

    return gaussians
