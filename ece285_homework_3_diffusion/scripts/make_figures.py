"""Plot train/validation epsilon MSE; copy final image grid for the report."""
import argparse
import csv
import shutil
from pathlib import Path

import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()
    ckpt_path = Path(args.checkpoint)
    run_dir = ckpt_path.parent.parent
    output = run_dir / "figures"
    output.mkdir(parents=True, exist_ok=True)
    with (run_dir / "history.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError("No completed epochs in history.csv")
    epochs = [int(row["epoch"]) for row in rows]
    train = [float(row["train_loss"]) for row in rows]
    valid = [float(row["val_loss"]) for row in rows]
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    ax.plot(epochs, train, label="Training")
    ax.plot(epochs, valid, label="Validation")
    ax.set(xlabel="Epoch", ylabel="Mean squared noise prediction error",
           title="DDPM Noise Prediction Loss")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "loss_curves.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # The image grid comes from a separate `python -m src.generate` call.
    images = output / "generated_examples.png"
    if not images.is_file():
        print("No generated_examples.png yet. Run src.generate first.")

    report_figures = Path("report") / "figures"
    report_figures.mkdir(parents=True, exist_ok=True)
    shutil.copy2(output / "loss_curves.png", report_figures / "loss_curves.png")
    if images.exists():
        shutil.copy2(images, report_figures / "generated_examples.png")
    print("Saved loss plot and copied available figures to", report_figures)


if __name__ == "__main__":
    main()
