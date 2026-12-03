# ECE 285 Homework 3 — Histopathology generation with DDPM

A PyTorch implementation of an unconditional denoising diffusion probabilistic model (DDPM) with a small time-conditioned U-Net, Adam, exponential moving average (EMA) weights, checkpoint resumption, DDIM/DDPM sampling, and PyTorch-Ignite FID/Inception Score. Project layout mirrors Homework 1/2.

## Dataset

Download https://www.kaggle.com/datasets/rushilprajapati/data-final and extract **only** the `Histopathology` image collection to `data/histopathology/`. Nested subfolders are okay. The assignment specifies 5,179 files, but the script prints the actual usable count. Do not place other scientific-image datasets inside that folder.

## Windows RTX 3070 setup

Run PowerShell from this Homework 3 directory, using Python 3.11 rather than MSYS Python 3.10:

```powershell
py -3.11 -m venv .venv311
.\.venv311\Scripts\python.exe -m pip install --upgrade pip
# Skip the next line if your existing environment already has the matching GPU versions:
.\.venv311\Scripts\python.exe -m pip install torch==2.5.1+cu121 torchvision==0.20.1+cu121 --index-url https://download.pytorch.org/whl/cu121
.\.venv311\Scripts\python.exe -m pip install -r requirements.txt
.\.venv311\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

All commands below use `python` assuming the environment is activated. If PowerShell blocks activation, use `\.venv311\Scripts\python.exe` instead of `python`. No PowerShell policy change is required.

## Usage

```powershell
# Small pipeline smoke test (writes to outputs/baseline/smoke_test):
python -m src.train --config config.yaml --epochs 1 --max-train-batches 3

# Full training with the configured 128 x 128 resolution:
python -m src.train --config config.yaml

# Resume from the last COMPLETED epoch (set --epochs to total desired count):
python -m src.train --config config.yaml --resume outputs/baseline/checkpoints/last.pt --epochs 70

# Generate 25 new images with EMA weights and 50-step DDIM:
python -m src.generate --config config.yaml --checkpoint outputs/baseline/checkpoints/best.pt --num-samples 25

# Generate optional slower ancestral DDPM samples (1000 reverse steps):
python -m src.generate --config config.yaml --checkpoint outputs/baseline/checkpoints/best.pt --num-samples 5 --sampling-method ddpm

# Evaluate real test images vs synthetic images; the first call downloads InceptionV3 weights:
python -m src.evaluate --config config.yaml --checkpoint outputs/baseline/checkpoints/best.pt

# Plot losses and copy report figures:
python -m scripts.make_figures --config config.yaml --checkpoint outputs/baseline/checkpoints/best.pt
```

The smoke test intentionally has a separate output directory and should not be used for final evaluation. The smoke test's image preview is slow on CPU; on a CUDA GPU it is more manageable.

## Outputs

`outputs/baseline/` contains `config_used.yaml`, `split_manifest.json`, `history.csv`, `checkpoints/{last.pt,best.pt,epoch_NNN.pt}`, `figures/samples_epoch_NNN.png`, `figures/generated_examples.png`, `figures/loss_curves.png`, and `metrics.json`.

`report/main.tex` is a **template** matching the Homework 1 NeurIPS style, with placeholders for real metrics, epoch, and qualitative findings. Add your `neurips_2025.sty` file to `report/` in Overleaf. Update placeholders after evaluation and verify it compiles to 2 pages. The report GitHub link assumes the folder is pushed under the existing repository.

## Experiment details

- Dataset: only Histopathology, held-out deterministic random 80/10/10 split (separate file manifest).
- Architecture: RGB U-Net, residual conv blocks, sinusoidal timestep embedding, 1/8-resolution self-attention.
- Objective: predict Gaussian noise from a random forward diffusion timestep by mean squared error.
- Schedule: linearly increasing beta from 0.0001 to 0.02, T=1000.
- Inference: DDIM eta=0, 50 sampling steps by default. This is a faster sampler for the trained DDPM noise predictor, not 50 training timesteps.
- Sampling and FID/IS use EMA network. The reference set uses unseen images from the held-out test split.
- FID: Ignite's default 1,000-dimensional InceptionV3 *logits* (not conventional 2,048-dimensional pooled-feature FID). Do not compare this raw number directly to standard FID results or other differently configured evaluations. ImageNet-based Inception metrics do not validate histopathologic realism.

## Troubleshooting

- CUDA out of memory: `--batch-size 4`, or set `image_size: 64` **before** training a new run (image size cannot change when resuming a saved model configuration).
- Slow previews/evaluation: reduce `sample_num_images`, `sampling_steps`, or `eval_num_images` for debugging only; report the values actually used for final metrics.
- Slow dataloader: try `num_workers: 2` on Windows with fast storage. Keep `0` for safest initial setup.
- Avoid committing `data/`, `outputs/`, and generated medical images unless the dataset license allows it.
