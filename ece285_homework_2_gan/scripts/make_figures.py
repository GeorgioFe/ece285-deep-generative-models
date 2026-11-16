"""Create independent loss and generated-image figures for the NeurIPS report."""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torchvision.utils import save_image

from src.model import Generator
from src.utils import get_device, load_checkpoint, load_config


def plot_losses(history_path, output_path):
    with open(history_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError("history.csv contains no completed epochs")
    epochs = [int(r["epoch"]) for r in rows]
    g_loss = [float(r["g_loss"]) for r in rows]
    d_loss = [float(r["d_loss"]) for r in rows]
    d_real = [float(r["d_real_loss"]) for r in rows]
    d_fake = [float(r["d_fake_loss"]) for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.1))
    axes[0].plot(epochs, g_loss, label="Generator")
    axes[0].plot(epochs, d_loss, label="Discriminator")
    axes[0].set_title("Generator and Discriminator Loss")
    axes[1].plot(epochs, d_real, label="Real")
    axes[1].plot(epochs, d_fake, label="Fake")
    axes[1].set_title("Discriminator Loss Components")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.set_ylabel("BCE loss")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


@torch.inference_mode()
def generate_examples(config, ckpt, device, output_path):
    saved = ckpt.get("config", config)
    g = Generator(saved["latent_dim"], saved["generator_features"]).to(device)
    g.load_state_dict(ckpt["generator"])
    g.eval()
    rng = torch.Generator(device="cpu").manual_seed(123)
    parts = []
    for n in [10, 10, 5]:
        z = torch.randn(n, saved["latent_dim"], 1, 1, generator=rng).to(device)
        parts.append(g(z).cpu())
    save_image(torch.cat(parts), output_path, nrow=5,
               padding=2, normalize=True, value_range=(-1, 1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device")
    args = parser.parse_args()
    config = load_config(args.config)
    device = get_device(args.device or config["device"])
    path = Path(args.checkpoint)
    run_dir = path.parent.parent
    fig_dir = run_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_losses(run_dir / "history.csv", fig_dir / "loss_curves.png")
    generate_examples(config, load_checkpoint(path, device), device,
                      fig_dir / "generated_examples.png")
    print("Saved:", fig_dir / "loss_curves.png")
    print("Saved:", fig_dir / "generated_examples.png")


if __name__ == "__main__":
    main()
