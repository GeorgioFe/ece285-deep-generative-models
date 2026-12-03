"""Generate new histopathology patches from a trained EMA diffusion model."""
import argparse
from pathlib import Path

import torch
from torchvision.utils import save_image
from tqdm.auto import tqdm

from src.diffusion import build_diffusion
from src.model import build_model
from src.utils import get_device, load_checkpoint, load_config


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--num-samples", type=int, default=25)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--sampling-method", choices=["ddim", "ddpm"])
    p.add_argument("--sampling-steps", type=int)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--device")
    p.add_argument("--output")
    args = p.parse_args()
    config = load_config(args.config)
    device = get_device(args.device or config["device"])
    ckpt_path = Path(args.checkpoint)
    ckpt = load_checkpoint(ckpt_path, device)
    used = ckpt["config"]
    model = build_model(used).to(device).eval()
    model.load_state_dict(ckpt["ema"])
    diffusion = build_diffusion(used, device)
    run = ckpt_path.parent.parent
    dest = (Path(args.output) if args.output else run / "figures" / "generated_examples.png")
    dest.parent.mkdir(parents=True, exist_ok=True)
    rng = torch.Generator(device="cpu").manual_seed(args.seed)
    bs = args.batch_size or int(config["sample_batch_size"])
    method = args.sampling_method or config["sampling_method"]
    steps = args.sampling_steps or int(config["sampling_steps"])
    generated = []
    for start in tqdm(range(0, args.num_samples, bs), desc="Generating"):
        n = min(bs, args.num_samples - start)
        noise = torch.randn((n, 3, used["image_size"], used["image_size"]),
                            generator=rng).to(device)
        images = diffusion.sample(model, noise.shape, x_init=noise,
                                  method=method, sampling_steps=steps)
        generated.append(images.cpu())
    save_image(torch.cat(generated), dest, nrow=5, normalize=True,
               value_range=(-1, 1), padding=2)
    print("Saved", dest)


if __name__ == "__main__":
    main()
