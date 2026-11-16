"""Generate unconditional paintings from a trained generator checkpoint."""
import argparse
from pathlib import Path

import torch
from torchvision.utils import save_image

from src.model import Generator
from src.utils import get_device, load_checkpoint, load_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device")
    parser.add_argument("--num-samples", type=int, default=25)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--output")
    args = parser.parse_args()

    config = load_config(args.config)
    device = get_device(args.device or config["device"])
    ckpt = load_checkpoint(args.checkpoint, device)
    saved = ckpt.get("config", config)
    g = Generator(saved["latent_dim"], saved["generator_features"]).to(device)
    g.load_state_dict(ckpt["generator"])
    g.eval()

    rng = torch.Generator(device="cpu").manual_seed(args.seed)
    images = []
    with torch.inference_mode():
        for start in range(0, args.num_samples, 16):
            n = min(16, args.num_samples - start)
            z = torch.randn(n, saved["latent_dim"], 1, 1,
                            generator=rng).to(device)
            images.append(g(z).cpu())

    output = (Path(args.output) if args.output
              else Path(args.checkpoint).parent.parent / "figures" / "generated_grid.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    save_image(torch.cat(images), output, nrow=5, padding=2,
               normalize=True, value_range=(-1, 1))
    print(f"Saved {args.num_samples} generated images to {output}")


if __name__ == "__main__":
    main()
