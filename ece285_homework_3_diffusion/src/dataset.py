"""Histopathology-only image discovery and reproducible train/val/test splits."""
import json
import random
from pathlib import Path

from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


class HistopathologyDataset(Dataset):
    def __init__(self, root, paths, image_size):
        self.root = Path(root).resolve()
        self.paths = paths
        self.transform = transforms.Compose([
            transforms.Resize(image_size, interpolation=InterpolationMode.BICUBIC),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize((0.5,) * 3, (0.5,) * 3),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.root / self.paths[idx]
        with Image.open(path) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, 0  # Unconditional generation, no classification target.


def discover_images(root):
    root = Path(root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Missing dataset folder: {root}")
    result = []
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in EXTENSIONS:
            rel = p.relative_to(root)
            if not any(s.startswith(".") or s == "__MACOSX" for s in rel.parts):
                result.append(rel.as_posix())
    result.sort()
    if not result:
        raise RuntimeError(f"No histopathology images found under {root}")
    return result


def build_splits(config, output_dir):
    root = Path(config["data_dir"]).resolve()
    dest = Path(output_dir) / "split_manifest.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file():
        manifest = json.loads(dest.read_text(encoding="utf-8"))
        for name, paths in manifest["splits"].items():
            for p in paths:
                if not (root / p).is_file():
                    raise FileNotFoundError(f"Missing {name} image from manifest: {p}")
        return manifest["splits"]

    paths = discover_images(root)
    random.Random(int(config["seed"])).shuffle(paths)
    if config.get("max_images") is not None:
        paths = paths[:int(config["max_images"])]
    n = len(paths)
    if n < 20:
        raise RuntimeError(f"Found only {n} images; check data_dir.")
    nt = int(n * float(config["test_fraction"]))
    nv = int(n * float(config["val_fraction"]))
    if min(nt, nv, n - nt - nv) < 2:
        raise ValueError("Split fractions would produce a split with fewer than 2 images")
    splits = {"test": paths[:nt], "val": paths[nt:nt + nv],
              "train": paths[nt + nv:]}
    manifest = {"seed": int(config["seed"]), "data_dir": str(root),
                "total_images": n, "splits": splits}
    dest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return splits


def build_datasets(config, output_dir):
    splits = build_splits(config, output_dir)
    return {name: HistopathologyDataset(config["data_dir"], paths, config["image_size"])
            for name, paths in splits.items()}


def build_dataloaders(config, output_dir, device):
    sets = build_datasets(config, output_dir)
    out = {}
    for name, ds in sets.items():
        training = name == "train"
        out[name] = DataLoader(
            ds, batch_size=int(config["batch_size"] if training else config["val_batch_size"]),
            shuffle=training, num_workers=int(config["num_workers"]),
            drop_last=False, pin_memory=(device.type == "cuda"),
            persistent_workers=(int(config["num_workers"]) > 0),
        )
    return out
