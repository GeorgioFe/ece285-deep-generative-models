"""Recursively load WikiArt paintings and preserve a deterministic split manifest."""
import json
import random
from pathlib import Path

from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class WikiArtDataset(Dataset):
    def __init__(self, root, paths, image_size=128):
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

    def __getitem__(self, index):
        path = self.root / self.paths[index]
        with Image.open(path) as image:
            image = self.transform(image.convert("RGB"))
        return image, 0  # unconditional GAN; labels are not used


def discover_images(data_dir):
    root = Path(data_dir).resolve()
    if not root.exists():
        raise FileNotFoundError(f"WikiArt data directory not found: {root}")
    paths = []
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        rel = path.relative_to(root)
        if any(p.startswith(".") or p == "__MACOSX" for p in rel.parts):
            continue
        paths.append(rel.as_posix())
    paths.sort()
    if not paths:
        raise RuntimeError(f"No image files found recursively under: {root}")
    return paths


def build_splits(config, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "split_manifest.json"
    root = Path(config["data_dir"]).resolve()

    if manifest_path.exists():
        with manifest_path.open(encoding="utf-8") as handle:
            manifest = json.load(handle)
        for split, paths in manifest["splits"].items():
            missing = next((p for p in paths if not (root / p).is_file()), None)
            if missing:
                raise FileNotFoundError(f"Missing {split} image: {missing}")
        return manifest["splits"]

    paths = discover_images(root)
    random.Random(config["seed"]).shuffle(paths)
    limit = config.get("max_images")
    if limit is not None:
        paths = paths[:int(limit)]
    n = len(paths)
    if n < 20:
        raise RuntimeError(f"Only {n} paintings found; need >=20.")
    n_test = int(n * config["test_fraction"])
    n_val = int(n * config["val_fraction"])
    if n_test < 2 or n_val < 2 or n - n_val - n_test < 2:
        raise ValueError("Invalid split fractions for selected dataset size.")
    splits = {"test": paths[:n_test],
              "val": paths[n_test:n_test+n_val],
              "train": paths[n_test+n_val:]}
    manifest = {"seed": config["seed"], "data_dir": str(root),
                "max_images": limit, "total_images": n,
                "val_fraction": config["val_fraction"],
                "test_fraction": config["test_fraction"], "splits": splits}
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    return splits


def build_datasets(config, output_dir):
    splits = build_splits(config, output_dir)
    return {name: WikiArtDataset(config["data_dir"], paths,
                                image_size=config["image_size"])
            for name, paths in splits.items()}


def build_dataloaders(config, output_dir, device="cpu"):
    sets = build_datasets(config, output_dir)
    loaders = {}
    for name, data in sets.items():
        training = name == "train"
        loaders[name] = DataLoader(
            data,
            batch_size=config["batch_size"] if training else config["eval_batch_size"],
            shuffle=training,
            drop_last=training,
            num_workers=config.get("num_workers", 0),
            pin_memory=str(device).startswith("cuda"),
        )
    return loaders
