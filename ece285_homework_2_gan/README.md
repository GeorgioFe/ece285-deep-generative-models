# ECE 285 Homework 2 — WikiArt Painting Generation Using DCGAN

This is a standalone, 128×128 RGB PyTorch DCGAN implementation using the same modular layout as `ece285_homework_1_vae` in https://github.com/GeorgioFe/ece285-deep-generative-models.

## Dataset

Assigned WikiArt release: https://www.kaggle.com/datasets/steubk/wikiart

Download and extract the paintings into `data/wikiart/`. Nested folders are supported; only image files are read. By default, a seeded random subset of at most 12,000 images is selected, split into 80% training, 10% validation, and 10% held-out testing. The **exact file lists** are saved in `outputs/baseline/split_manifest.json`. The GAN is unconditional and does not use style/artist labels. The validation split is recorded but not used for checkpoint selection; use fixed-noise sample grids and held-out evaluation instead.

Preprocessing: convert to RGB, resize shorter side to 128 (bicubic), center-crop to 128×128, normalize to [-1,1]. For a full-dataset run, change `max_images` to `null` **before** the first training run. Do not alter image splits mid-run.

## Setup: Windows + RTX 3070

Recommended Python 3.11. From PowerShell, in this project folder:

```powershell
py -3.11 -m venv .venv311
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv311\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Dependencies match the Homework 1 CUDA 12.1 + PyTorch 2.5.1 environment. The default `batch_size: 16` is a conservative starting point for an RTX 3070 (8 GB); increase only after checking VRAM. `num_workers: 0` works on Windows without multiprocessing hassles.

## Workflow

**Model shape sanity check** (does not need the dataset):

```powershell
python -m src.model
```

**Tiny smoke test** (requires extracted dataset):

```powershell
python -m src.train --config config.yaml --device cuda --epochs 1 --max-train-batches 2 --output-dir outputs/smoke
```

**Full baseline**:

```powershell
python -m src.train --config config.yaml --device cuda
```

**Resume toward a new TOTAL epoch count of 40** (not 40 more):

```powershell
python -m src.train --config config.yaml --device cuda --epochs 40 --resume outputs/baseline/checkpoints/last.pt
```

**If GPU memory is too high**, edit `batch_size` in config or pass `--batch-size 8` to training. Checkpoints include weights, both optimizer states, fixed noise, and RNG state.

**Generate paintings**:

```powershell
python -m src.generate --config config.yaml --checkpoint outputs/baseline/checkpoints/last.pt --num-samples 25
```

**Compute FID and IS**:

```powershell
python -m src.evaluate --config config.yaml --checkpoint outputs/baseline/checkpoints/last.pt
```

**Create the separate report figures**:

```powershell
python -m scripts.make_figures --config config.yaml --checkpoint outputs/baseline/checkpoints/last.pt
```

Report figure outputs are `outputs/baseline/figures/loss_curves.png` and `generated_examples.png`. Copy these to `report/figures/` for the LaTeX report. Copy `neurips_2025.sty` from the Homework 1 Overleaf project into `report/` or compile in Overleaf with that package available.

## Evaluation and limitations

FID and Inception Score use the PyTorch-Ignite default ImageNet-pretrained InceptionV3. The default FID compares 1,000-dimensional classifier logits rather than the standard 2,048-dimensional pooled embeddings, so its numerical scores **are not directly comparable** to common published FID. The 1,024-real-image default is limited to the available held-out test set. Inception weights may be downloaded on first evaluation. Neither metric replaces qualitative inspection of artwork quality, style diversity, and mode collapse.

## Files

- `config.yaml`: data, model, optimization, and evaluation settings
- `src/model.py`: 128×128 generator/discriminator
- `src/dataset.py`: recursive image discovery and persistent random split
- `src/utils.py`: configuration, device, RNG, checkpoint helpers
- `src/train.py`: alternating D/G updates, loss logging, GPU peak memory, checkpoints
- `src/generate.py`: independent unconditional samples
- `src/evaluate.py`: held-out PyTorch-Ignite FID and IS
- `scripts/make_figures.py`: losses and generated image grid
- `report/main.tex`: NeurIPS paper draft with result placeholders

The assignment specifies a two-page NeurIPS report and report upload to Gradescope. Insert **real** losses, output figures and metrics before submitting. No metrics have been run or fabricated in this starter project.
