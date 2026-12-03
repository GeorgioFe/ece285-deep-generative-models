"""Compare held-out histopathology patches and freshly generated DDIM samples."""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from ignite.metrics import FID, InceptionScore
from tqdm.auto import tqdm

from src.dataset import build_datasets
from src.diffusion import build_diffusion
from src.model import build_model
from src.utils import get_device, load_checkpoint, load_config


def inception_input(x):
    x = (x.float() + 1).clamp(0, 2) / 2
    return F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--num-images", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--device")
    args = parser.parse_args()
    config = load_config(args.config)
    device = get_device(args.device or config["device"])
    ckpt_path = Path(args.checkpoint)
    ckpt = load_checkpoint(ckpt_path, device)
    used = ckpt["config"]
    run_dir = ckpt_path.parent.parent
    test_set = build_datasets(used, run_dir)["test"]
    limit = args.num_images or int(config["eval_num_images"])
    n = min(limit, len(test_set))
    if n < 2:
        raise RuntimeError("FID needs at least two real test images")
    bs = args.batch_size or int(config["eval_batch_size"])
    model = build_model(used).to(device).eval()
    model.load_state_dict(ckpt["ema"])
    diffusion = build_diffusion(used, device)
    rng = torch.Generator(device="cpu").manual_seed(int(config["eval_seed"]))
    print(f"Evaluating {n} real and {n} synthetic images, epoch {ckpt['epoch']}")
    print("Ignite may download pretrained InceptionV3 weights on first run.")
    fid = FID(device=device)
    inception = InceptionScore(device=device)
    method = config["sampling_method"]
    steps = int(config["sampling_steps"])
    for start in tqdm(range(0, n, bs), desc="FID / IS"):
        stop = min(start + bs, n)
        real = torch.stack([test_set[j][0] for j in range(start, stop)]).to(device)
        noise = torch.randn((stop - start, 3, used["image_size"], used["image_size"]),
                            generator=rng).to(device)
        fake = diffusion.sample(model, noise.shape, method=method,
                                sampling_steps=steps, x_init=noise)
        fid.update((inception_input(fake), inception_input(real)))
        inception.update(inception_input(fake))
    result = {"fid": float(fid.compute()),
              "inception_score": float(inception.compute()),
              "num_real_images": n, "num_generated_images": n,
              "checkpoint_epoch": int(ckpt["epoch"]),
              "seed": int(config["eval_seed"]),
              "image_size": int(used["image_size"]),
              "sampling_method": method, "sampling_steps": steps,
              "diffusion_steps": int(used["diffusion_steps"]),
              "fid_feature_type": "Ignite default InceptionV3 logits",
              "fid_num_features": 1000,
              "torch_version": torch.__version__}
    dest = run_dir / "metrics.json"
    dest.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"FID={result['fid']:.4f}, IS={result['inception_score']:.4f}")
    print("Saved", dest)


if __name__ == "__main__":
    main()
