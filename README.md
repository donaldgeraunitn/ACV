# Sharp Monocular View Synthesis in Less Than a Second

[![Project Page](https://img.shields.io/badge/Project-Page-green)](https://apple.github.io/ml-sharp/)
[![arXiv](https://img.shields.io/badge/arXiv-2512.10685-b31b1b.svg)](https://arxiv.org/abs/2512.10685)

This software project accompanies the research paper: _Sharp Monocular View Synthesis in Less Than a Second_
by _Lars Mescheder, Wei Dong, Shiwei Li, Xuyang Bai, Marcel Santos, Peiyun Hu, Bruno Lecouat, Mingmin Zhen, Amaël Delaunoy,
Tian Fang, Yanghai Tsin, Stephan Richter and Vladlen Koltun_.

![](data/teaser.jpg)

We present SHARP, an approach to photorealistic view synthesis from a single image. Given a single photograph, SHARP regresses the parameters of a 3D Gaussian representation of the depicted scene. This is done in less than a second on a standard GPU via a single feedforward pass through a neural network. The 3D Gaussian representation produced by SHARP can then be rendered in real time, yielding high-resolution photorealistic images for nearby views. The representation is metric, with absolute scale, supporting metric camera movements. Experimental results demonstrate that SHARP delivers robust zero-shot generalization across datasets. It sets a new state of the art on multiple datasets, reducing LPIPS by 25–34% and DISTS by 21–43% versus the best prior model, while lowering the synthesis time by three orders of magnitude.

## Getting started

We recommend to first create a python environment:

```
conda create -n sharp python=3.13
```

Afterwards, you can install the project using

```
pip install -r requirements.txt
```

To test the installation, run

```
sharp --help
```

## Using the CLI

To run prediction:

```
sharp predict -i /path/to/input/images -o /path/to/output/gaussians
```

The model checkpoint will be downloaded automatically on first run and cached locally at `~/.cache/torch/hub/checkpoints/`.

Alternatively, you can download the model directly:

```
wget https://ml-site.cdn-apple.com/models/sharp/sharp_2572gikvuh.pt
```

To use a manually downloaded checkpoint, specify it with the `-c` flag:

```
sharp predict -i /path/to/input/images -o /path/to/output/gaussians -c sharp_2572gikvuh.pt
```

The results will be 3D gaussian splats (3DGS) in the output folder. The 3DGS `.ply` files are compatible to various public 3DGS renderers. We follow the OpenCV coordinate convention (x right, y down, z forward). The 3DGS scene center is roughly at (0, 0, +z). When dealing with 3rdparty renderers, please scale and rotate to re-center the scene accordingly.

<!-- // DG inizio -->
### Optional Gaussian pruning

```sh
sharp predict -i image.png -o output --keep-ratio 0.5 --prune-seed 0
```

The default keep ratio of 1 runs original SHARP. For a smaller ratio, the predictor
samples `floor(keep_ratio * N)` Gaussians without replacement across both layers,
before unprojection and PLY export. Choose a ratio that retains at least one Gaussian.
In this working copy each Gaussian's sampling weight is its predicted opacity plus
the source pixel's edge response. The archived 50% experiment and its count-matched
control use twice the edge response, following the
[original sampling rule, §3.1](https://arxiv.org/html/2609.20623v1#S3.SS1).

For the edge map, this implementation area-averages the resized sRGB image onto
the Gaussian grid and computes luma with weights 0.299, 0.587 and 0.114. It takes
the absolute four-neighbour Laplacian with replicated borders and divides by four
to place the response in [0, 1]. The same edge response is shared by both layers.
The seed controls sampling for each image. The baseline predictor still evaluates
the full grid, while export and rendering use the retained subset.
<!-- // DG fine -->

<!-- // DG inizio -->
### Learned Gaussian pruning

`sharp predict -i image.png -o output --pruner-checkpoint best.pt` uses a
trained scorer to select the Gaussians for each image. Omit the checkpoint to
run dense SHARP. The default `--pruner-mode threshold` keeps Gaussians with
probability at least 0.5. To sample each Gaussian independently with its predicted
probability, use `--pruner-mode sampling --prune-seed 0`. The seed can be
changed to draw another subset. Both modes select once per image, keep the
original Gaussian attributes, and reuse the same selection for every rendered
view. Either mode can produce an empty scene.

The experiment uses the released SHARP weights and calibrated WildRGB-D pairs.
The scorer learns from L1 color and alpha coverage on both views, frozen VGG16
feature and Gram losses on the novel view, and a cost on the expected number of
retained Gaussians. The cost is applied once per pair. Training uses continuous
stochastic gates. Checkpoint selection on the validation split uses the 0.5 threshold.
To compare the two rules on held-out WildRGB-D pairs, call `train.validate` on
the same model and ordered validation rows with `mode="threshold"` and with
`mode="sampling", seed=0`. Each pair uses one selection for both views.

Run from this checkout with its `src` directory on `PYTHONPATH`. For the four
fixed-budget WildRGB-D runs, use the existing cached SHARP predictions and a
separate output directory:

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$assets = (Resolve-Path ../sharp-assets).Path
& "$assets/tools/cuda-python.cmd" -u -m experiments.adaptive_pruning.sweep --assets $assets --cache "$assets/runs/adaptive-pruning-learned/cache" --output "$assets/runs/adaptive-pruning-wildrgbd-4costs" --fixed-epochs 20
```

The sweep checks differentiability on one real pair, caches native-resolution
fields, and trains the U-Net scorer with four cost weights
(0, 0.01, 0.05 and 0.2). The 224 training pairs and 48 validation pairs have
disjoint scenes. With `--fixed-epochs 20` each run starts from seed 19, makes
4,480 Adam updates at a learning rate of 0.001, and uses its final checkpoint.
Without that option the sweep uses early stopping and the best validation checkpoint.
It reports validation reconstruction and retention for the threshold and for sampling
with seeds 0, 1 and 2 in `validation/`. On the 23 Middlebury scenes it evaluates both
the 0.5 threshold (`learned`) and probability-based pruning (`sampling`). Controls
include dense SHARP, the archived 50% baseline, and opacity-and-edge sampling with
exactly the count selected on each scene by the threshold (`matched`) or by sampling
(`matched_sampling`). Each summary reports quality differences against dense SHARP
and each method's own count-matched control.
The evaluator's `--prune-seed` sets the base seed (default 0). Each sampled
scene records its actual seed for replay with `sharp predict`. Use a separate
output directory for each base seed. Rerunning the command resumes from saved fields,
epoch checkpoints and scored scenes. The output directory contains logs,
checkpoints, per-scene metrics and the cross-run `comparison.csv`.
<!-- // DG fine -->

### Rendering trajectories (CUDA GPU only)

Additionally you can render videos with a camera trajectory. While the gaussians prediction works for all CPU, CUDA, and MPS, rendering videos via the `--render` option currently requires a CUDA GPU. The gsplat renderer takes a while to initialize at the first launch.

```
sharp predict -i /path/to/input/images -o /path/to/output/gaussians --render

# Or from the intermediate gaussians:
sharp render -i /path/to/output/gaussians -o /path/to/output/renderings
```

## Evaluation

Please refer to the paper for both quantitative and qualitative evaluations.
Additionally, please check out this [qualitative examples page](https://apple.github.io/ml-sharp/) containing several video comparisons against related work.

## Citation

If you find our work useful, please cite the following paper:

```bibtex
@inproceedings{Sharp2025:arxiv,
  title      = {Sharp Monocular View Synthesis in Less Than a Second},
  author     = {Lars Mescheder and Wei Dong and Shiwei Li and Xuyang Bai and Marcel Santos and Peiyun Hu and Bruno Lecouat and Mingmin Zhen and Ama\"{e}l Delaunoy and Tian Fang and Yanghai Tsin and Stephan R. Richter and Vladlen Koltun},
  journal    = {arXiv preprint arXiv:2512.10685},
  year       = {2025},
  url        = {https://arxiv.org/abs/2512.10685},
}
```

## Acknowledgements

Our codebase is built using multiple opensource contributions, please see [ACKNOWLEDGEMENTS](ACKNOWLEDGEMENTS) for more details.

## License

Please check out the repository [LICENSE](LICENSE) before using the provided code and
[LICENSE_MODEL](LICENSE_MODEL) for the released models.
