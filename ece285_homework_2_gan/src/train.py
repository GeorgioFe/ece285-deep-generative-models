"""Train 128x128 DCGAN with alternating G/D updates and resumable checkpoints."""
import argparse
import csv
import time
from pathlib import Path

import torch
from torch import nn
from torch.optim import Adam
from torchvision.utils import save_image
from tqdm.auto import tqdm

from src.dataset import build_dataloaders
from src.model import build_models
from src.utils import (
    get_device, get_rng_state, load_checkpoint, load_config,
    restore_rng_state, save_checkpoint, save_config, set_seed,
)

FIELDS = ("epoch", "g_loss", "d_loss", "d_real_loss", "d_fake_loss",
          "d_real_prob", "d_fake_prob", "seconds", "peak_gpu_gib")


def train_epoch(g, d, loader, opt_g, opt_d, criterion,
                device, latent_dim, epoch, epochs, max_batches=None):
    g.train()
    d.train()
    sums = {name: 0.0 for name in FIELDS[1:7]}
    total = 0
    progress = tqdm(loader, desc=f"Epoch {epoch}/{epochs}", leave=False)

    for idx, (real, _) in enumerate(progress):
        if max_batches is not None and idx >= max_batches:
            break
        real = real.to(device, non_blocking=True)
        b = real.shape[0]
        ones = torch.ones(b, device=device)
        zeros = torch.zeros(b, device=device)

        # Update D. We do not need to retain a G computation graph here.
        opt_d.zero_grad(set_to_none=True)
        real_logits = d(real)
        loss_real = criterion(real_logits, ones)
        with torch.no_grad():
            z = torch.randn(b, latent_dim, 1, 1, device=device)
            fake = g(z)
        fake_logits = d(fake)
        loss_fake = criterion(fake_logits, zeros)
        loss_d = loss_real + loss_fake
        loss_d.backward()
        opt_d.step()

        # Update G. Freeze D parameters (but keep gradients through D to G).
        opt_g.zero_grad(set_to_none=True)
        for parameter in d.parameters():
            parameter.requires_grad_(False)
        try:
            z = torch.randn(b, latent_dim, 1, 1, device=device)
            fake = g(z)
            logits_for_g = d(fake)
            loss_g = criterion(logits_for_g, ones)
            loss_g.backward()
            opt_g.step()
        finally:
            for parameter in d.parameters():
                parameter.requires_grad_(True)

        record = {
            "g_loss": loss_g.item(),
            "d_loss": loss_d.item(),
            "d_real_loss": loss_real.item(),
            "d_fake_loss": loss_fake.item(),
            "d_real_prob": real_logits.detach().sigmoid().mean().item(),
            "d_fake_prob": fake_logits.detach().sigmoid().mean().item(),
        }
        for k, v in record.items():
            sums[k] += v * b
        total += b
        progress.set_postfix(G=f"{sums['g_loss']/total:.3f}",
                             D=f"{sums['d_loss']/total:.3f}")

    progress.close()
    if not total:
        raise RuntimeError("No training batches were processed.")
    return {k: v / total for k, v in sums.items()}


@torch.inference_mode()
def save_samples(g, fixed_noise, path):
    was_training = g.training
    g.eval()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    images = g(fixed_noise).cpu()
    save_image(images, path, nrow=5, normalize=True,
               value_range=(-1, 1), padding=2)
    g.train(was_training)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--device")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--data-dir")
    parser.add_argument("--output-dir")
    parser.add_argument("--resume")
    parser.add_argument("--max-train-batches", type=int)
    args = parser.parse_args()

    config = load_config(args.config)
    for cli_name, key in (("device", "device"), ("epochs", "epochs"),
                          ("batch_size", "batch_size"),
                          ("data_dir", "data_dir"),
                          ("output_dir", "output_dir")):
        value = getattr(args, cli_name)
        if value is not None:
            config[key] = value

    set_seed(config["seed"])
    device = get_device(config["device"])
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    out = Path(config["output_dir"])
    ckpt_dir = out / "checkpoints"
    fig_dir = out / "figures"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    save_config(config, out / "config_used.yaml")

    print("Device:", device, flush=True)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(device), flush=True)
    loaders = build_dataloaders(config, out, device)
    print("Dataset counts:", {k: len(v.dataset) for k, v in loaders.items()}, flush=True)
    g, d = build_models(config)
    g, d = g.to(device), d.to(device)
    criterion = nn.BCEWithLogitsLoss()
    betas = (config["adam_beta1"], config["adam_beta2"])
    opt_g = Adam(g.parameters(), lr=config["learning_rate"], betas=betas)
    opt_d = Adam(d.parameters(), lr=config["learning_rate"], betas=betas)
    fixed_noise = torch.randn(25, config["latent_dim"], 1, 1, device=device)
    start_epoch = 1

    if args.resume:
        checkpoint = load_checkpoint(args.resume, device)
        original = checkpoint.get("config", {})
        for key in ("latent_dim", "generator_features", "discriminator_features", "image_size"):
            if key in original and original[key] != config[key]:
                raise ValueError(f"Cannot resume with changed {key}: {original[key]} vs {config[key]}")
        g.load_state_dict(checkpoint["generator"])
        d.load_state_dict(checkpoint["discriminator"])
        opt_g.load_state_dict(checkpoint["optimizer_g"])
        opt_d.load_state_dict(checkpoint["optimizer_d"])
        fixed_noise = checkpoint["fixed_noise"].to(device)
        start_epoch = checkpoint["epoch"] + 1
        restore_rng_state(checkpoint.get("rng_state"))
        print("Resuming from completed epoch", checkpoint["epoch"], flush=True)

    history_path = out / "history.csv"
    if start_epoch == 1:
        with history_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
    elif not history_path.exists():
        raise FileNotFoundError(f"Missing history.csv for resume: {history_path}")

    if start_epoch == 1:
        save_samples(g, fixed_noise, fig_dir / "samples_epoch_000.png")

    for epoch in range(start_epoch, config["epochs"] + 1):
        started = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        stats = train_epoch(g, d, loaders["train"], opt_g, opt_d,
                            criterion, device, config["latent_dim"],
                            epoch, config["epochs"], args.max_train_batches)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            peak = torch.cuda.max_memory_reserved(device) / (1024 ** 3)
        else:
            peak = 0.0
        elapsed = time.perf_counter() - started
        row = {"epoch": epoch, **stats, "seconds": elapsed, "peak_gpu_gib": peak}
        with history_path.open("a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writerow(row)

        print(f"Epoch {epoch:03d}/{config['epochs']:03d} "
              f"G={stats['g_loss']:.4f} D={stats['d_loss']:.4f} "
              f"D(real)={stats['d_real_prob']:.3f} "
              f"D(fake)={stats['d_fake_prob']:.3f} "
              f"peak VRAM={peak:.2f} GiB time={elapsed:.1f}s", flush=True)

        # Save samples BEFORE checkpoint so checkpoint RNG state includes sampling side effects.
        if epoch % config["sample_every"] == 0 or epoch == config["epochs"]:
            save_samples(g, fixed_noise, fig_dir / f"samples_epoch_{epoch:03d}.png")

        state = {"epoch": epoch, "generator": g.state_dict(),
                 "discriminator": d.state_dict(),
                 "optimizer_g": opt_g.state_dict(),
                 "optimizer_d": opt_d.state_dict(),
                 "fixed_noise": fixed_noise.detach().cpu(),
                 "config": config, "rng_state": get_rng_state()}
        save_checkpoint(ckpt_dir / "last.pt", state)
        if epoch % config["save_every"] == 0:
            save_checkpoint(ckpt_dir / f"epoch_{epoch:03d}.pt", state)

    print("Training finished. Outputs:", out)


if __name__ == "__main__":
    main()
