"""Train a DDPM noise predictor with EMA, validation, checkpoints, and progress bars."""
import argparse
import copy
import csv
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.optim import Adam
from torchvision.utils import save_image
from tqdm.auto import tqdm

from src.dataset import build_dataloaders
from src.diffusion import build_diffusion
from src.model import build_model
from src.utils import (get_device, get_rng_state, load_checkpoint,
                       load_config, restore_rng_state, save_checkpoint,
                       save_config, set_seed)

FIELDS = ("epoch", "train_loss", "val_loss", "seconds", "peak_gpu_gib")


def amp_context(device, enabled):
    if device.type == "cuda" and enabled:
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


@torch.no_grad()
def update_ema(ema_model, model, decay):
    for averaged, current in zip(ema_model.parameters(), model.parameters()):
        averaged.lerp_(current, 1 - decay)
    for averaged, current in zip(ema_model.buffers(), model.buffers()):
        averaged.copy_(current)


@torch.inference_mode()
def validate(model, diffusion, loader, device, use_amp):
    model.eval()
    total, weighted = 0, 0.0
    for images, _ in tqdm(loader, desc="Validation", leave=False):
        images = images.to(device, non_blocking=True)
        with amp_context(device, use_amp):
            loss = diffusion.training_loss(model, images)
        total += images.size(0)
        weighted += float(loss.item()) * images.size(0)
    return weighted / total


@torch.inference_mode()
def save_preview(model, diffusion, fixed_noise, config, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = int(config["sample_batch_size"])
    output = []
    for part in fixed_noise.split(count):
        samples = diffusion.sample(model, part.shape,
                                   method=config["sampling_method"],
                                   sampling_steps=int(config["sampling_steps"]),
                                   x_init=part)
        output.append(samples.cpu())
    save_image(torch.cat(output), path, nrow=5,
               normalize=True, value_range=(-1, 1), padding=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--device")
    parser.add_argument("--data-dir")
    parser.add_argument("--output-dir")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--resume", help="Path to last.pt or epoch_NNN.pt")
    parser.add_argument("--max-train-batches", type=int, help="Smoke test only")
    args = parser.parse_args()

    config = load_config(args.config)
    for arg_name, name in (("device", "device"), ("data_dir", "data_dir"),
                           ("output_dir", "output_dir"), ("epochs", "epochs"),
                           ("batch_size", "batch_size")):
        value = getattr(args, arg_name)
        if value is not None:
            config[name] = value
    if args.max_train_batches is not None:
        # Protect full run history from accidental smoke-test epochs.
        config["output_dir"] = str(Path(config["output_dir"]) / "smoke_test")

    set_seed(int(config["seed"]))
    device = get_device(config["device"])
    use_amp = bool(config["mixed_precision"]) and device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    out = Path(config["output_dir"])
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    save_config(config, out / "config_used.yaml")

    loaders = build_dataloaders(config, out, device)
    print("Device:", device, flush=True)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(device), flush=True)
    print("Data splits:", {name: len(loader.dataset) for name, loader in loaders.items()}, flush=True)

    model = build_model(config).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    diffusion = build_diffusion(config, device)
    optimizer = Adam(model.parameters(), lr=float(config["learning_rate"]),
                     weight_decay=float(config["weight_decay"]))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    fixed_rng = torch.Generator(device="cpu").manual_seed(int(config["seed"]) + 100)
    fixed_noise = torch.randn((int(config["sample_num_images"]), 3,
                               int(config["image_size"]), int(config["image_size"])),
                              generator=fixed_rng).to(device)
    best_val = float("inf")
    global_step = 0
    start_epoch = 1
    if args.resume:
        checkpoint = load_checkpoint(args.resume, device)
        saved = checkpoint["config"]
        for key in ("image_size", "base_channels", "time_embed_dim",
                    "diffusion_steps", "beta_start", "beta_end"):
            if saved[key] != config[key]:
                raise ValueError(f"Cannot resume with changed {key}: {saved[key]} vs {config[key]}")
        model.load_state_dict(checkpoint["model"])
        ema.load_state_dict(checkpoint["ema"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if checkpoint.get("scaler") and use_amp:
            scaler.load_state_dict(checkpoint["scaler"])
        fixed_noise = checkpoint["fixed_noise"].to(device)
        best_val = checkpoint["best_val"]
        global_step = checkpoint["global_step"]
        start_epoch = int(checkpoint["epoch"]) + 1
        restore_rng_state(checkpoint.get("rng_state"))
        print(f"Resuming from epoch {start_epoch - 1}", flush=True)

    history_path = out / "history.csv"
    if start_epoch == 1:
        with history_path.open("w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writeheader()
    elif not history_path.is_file():
        raise FileNotFoundError(f"Resume needs history.csv: {history_path}")

    for epoch in range(start_epoch, int(config["epochs"]) + 1):
        tic = time.perf_counter()
        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        weighted = 0.0
        seen = 0
        iterator = tqdm(loaders["train"], desc=f"Epoch {epoch}/{config['epochs']}", leave=False)
        for i, (images, _) in enumerate(iterator):
            if args.max_train_batches is not None and i >= args.max_train_batches:
                break
            images = images.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with amp_context(device, use_amp):
                loss = diffusion.training_loss(model, images)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            global_step += 1
            update_ema(ema, model, float(config["ema_decay"]))
            b = images.size(0)
            seen += b
            weighted += float(loss.item()) * b
            iterator.set_postfix(mse=f"{weighted / seen:.4f}")
        if not seen:
            raise RuntimeError("No training batches processed")
        train_loss = weighted / seen
        val_loss = validate(model, diffusion, loaders["val"], device, use_amp)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            peak = torch.cuda.max_memory_reserved(device) / 1024 ** 3
        else:
            peak = 0.0
        elapsed = time.perf_counter() - tic
        row = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
               "seconds": elapsed, "peak_gpu_gib": peak}
        with history_path.open("a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writerow(row)
        print(f"Epoch {epoch:03d}: train={train_loss:.5f} val={val_loss:.5f} "
              f"time={elapsed/60:.1f}min peak VRAM={peak:.2f}GiB", flush=True)

        # Preview uses fixed initial noise and EMA weights, not real input images.
        if epoch % int(config["sample_every"]) == 0 or epoch == int(config["epochs"]):
            save_preview(ema, diffusion, fixed_noise, config,
                         out / "figures" / f"samples_epoch_{epoch:03d}.png")

        improved = val_loss < best_val
        best_val = min(best_val, val_loss)
        state = {"epoch": epoch, "global_step": global_step,
                 "model": model.state_dict(), "ema": ema.state_dict(),
                 "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                 "fixed_noise": fixed_noise.cpu(), "config": config,
                 "best_val": best_val, "rng_state": get_rng_state()}
        save_checkpoint(out / "checkpoints" / "last.pt", state)
        if improved:
            save_checkpoint(out / "checkpoints" / "best.pt", state)
        if epoch % int(config["save_every"]) == 0:
            save_checkpoint(out / "checkpoints" / f"epoch_{epoch:03d}.pt", state)
    print("Finished training in", out, flush=True)


if __name__ == "__main__":
    main()
