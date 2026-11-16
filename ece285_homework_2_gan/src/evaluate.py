"""PyTorch-Ignite FID/Inception Score on held-out WikiArt vs fresh GAN samples."""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from ignite.metrics import FID, InceptionScore
from tqdm.auto import tqdm

from src.dataset import build_datasets
from src.model import Generator
from src.utils import get_device, load_checkpoint, load_config


def to_inception(x):
    """[-1,1] RGB BCHW -> [0,1] RGB 299x299 BCHW."""
    x = (x + 1.0).clamp(0, 2) / 2.0
    return F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device")
    parser.add_argument("--num-images", type=int)
    args = parser.parse_args()

    config = load_config(args.config)
    device = get_device(args.device or config["device"])
    checkpoint_path = Path(args.checkpoint)
    run_dir = checkpoint_path.parent.parent
    ckpt = load_checkpoint(checkpoint_path, device)
    saved = ckpt.get("config", config)
    g = Generator(saved["latent_dim"], saved["generator_features"]).to(device)
    g.load_state_dict(ckpt["generator"])
    g.eval()

    # Use the exact split saved with this experiment.
    test_data = build_datasets(saved, run_dir)["test"]
    limit = args.num_images if args.num_images is not None else config["eval_num_images"]
    n = min(int(limit), len(test_data))
    if n < 2:
        raise RuntimeError("Evaluation needs at least two held-out real images.")
    batch_size = int(config["eval_batch_size"])
    rng = torch.Generator(device="cpu").manual_seed(config["eval_seed"])
    print(f"Evaluating {n} real + {n} generated images on {device}")
    print("Initializing Ignite FID and Inception Score (may download pretrained weights)...")
    fid_metric = FID(device=device)
    is_metric = InceptionScore(device=device)

    with torch.inference_mode():
        for start in tqdm(range(0, n, batch_size), desc="FID / IS"):
            end = min(start + batch_size, n)
            count = end - start
            real = torch.stack([test_data[i][0] for i in range(start, end)]).to(device)
            z = torch.randn(count, saved["latent_dim"], 1, 1,
                            generator=rng).to(device)
            fake = g(z)
            real_features_input = to_inception(real)
            fake_features_input = to_inception(fake)
            fid_metric.update((fake_features_input, real_features_input))
            is_metric.update(fake_features_input)

    metrics = {
        "fid": float(fid_metric.compute()),
        "inception_score": float(is_metric.compute()),
        "num_real_images": n,
        "num_generated_images": n,
        "checkpoint_epoch": int(ckpt["epoch"]),
        "seed": int(config["eval_seed"]),
        "image_size": int(saved["image_size"]),
        "inception_input_size": 299,
        "fid_feature_type": "Ignite default InceptionV3 logits",
        "fid_num_features": 1000,
        "torch_version": torch.__version__,
    }
    dest = run_dir / "metrics.json"
    with dest.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"FID={metrics['fid']:.4f}; IS={metrics['inception_score']:.4f}")
    print("Saved:", dest)


if __name__ == "__main__":
    main()
