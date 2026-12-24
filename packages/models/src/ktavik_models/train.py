"""Train the glyph classifier: a ResNet-18 that has seen ImageNet learns 22 letters.

    uv run python -m ktavik_models.train configs/classifier-balanced.toml

The network looks at a batch of crops, answers with 22 scores for each, is told how wrong it was
by one number, the loss, and moves its weights a little to make that number smaller. An epoch is
as many crops as the training split holds. After each one the network reads the validation crops,
and the epoch with the best macro F1 is kept. Only that one reads the test crops, once.

Every training is recorded in MLflow: its config, the commit it ran from, its scores and its
weights. To compare them in a browser:

    uv run mlflow ui --backend-store-uri sqlite:///data/mlflow/mlflow.db
"""

import argparse
import math
import os
import tempfile
import tomllib
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

import mlflow
import torch
from ktavik_synth.generate import RUNS_DIR, git
from ktavik_synth.glyphs import LETTERS, letter_name
from torch import Tensor, nn
from torch.nn.functional import cross_entropy
from torch.optim import AdamW, Optimizer
from torch.utils.data import DataLoader
from torchvision.models import ResNet18_Weights, resnet18

from ktavik_models.crops import GlyphCrops, train_loader
from ktavik_models.scores import accuracy, confusion_matrix, f1_per_letter, macro_f1, score_table

TRACKING_DIR = Path("data") / "mlflow"

Batches = Iterable[tuple[Tensor, Tensor]]  # pictures, and the class of each one's letter


@dataclass(frozen=True)
class TrainConfig:
    """What a training does. Two that differ in one line measure what that line is worth."""

    name: str
    run: str  # the run of ktavik_synth.glyphs it trains on
    balanced: bool  # draw every letter equally often, or as the text has them
    epochs: int
    batch_size: int
    learning_rate: float
    seed: int
    held_out_font: str | None = None  # train and validate without it, and test on nothing else
    bend: float = 0.0  # how strongly training letters are bent, as if by other hands; 0 is not


def load_config(path: Path) -> TrainConfig:
    with path.open("rb") as f:
        return TrainConfig(**tomllib.load(f)["train"])


def load_splits(config: TrainConfig, run: Path) -> tuple[GlyphCrops, GlyphCrops, GlyphCrops]:
    """The crops to train on, to choose the epoch by, and to test on.

    A held-out font is in the test alone. Validation must not see it either: choosing the epoch
    that reads it best would already be learning from it. Only training letters are bent: the
    other two splits stay as they were, so that scores can be compared whatever the bend.
    """
    hidden = config.held_out_font
    return (
        GlyphCrops(run, "train", config.seed, without=hidden, bend=config.bend),
        GlyphCrops(run, "validation", without=hidden),
        GlyphCrops(run, "test", only=hidden),
    )


def glyph_classifier(pretrained: bool = True) -> nn.Module:
    """A ResNet-18 whose last layer, ImageNet's 1,000 objects, is replaced by our 22 letters."""
    network: nn.Module = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    network.fc = nn.Linear(512, len(LETTERS))  # 512: what the layer before it gives
    return network


def train_epoch(
    network: nn.Module, batches: Batches, optimizer: Optimizer, device: torch.device
) -> list[float]:
    """Show the network every batch once, moving its weights after each; return the losses.

    The contract, which tests/test_train.py checks:

    - The network is put in training mode first.
    - Each batch goes to the device, the network scores it, and cross_entropy(scores, letters)
      is its loss.
    - The weights then move by one step of the optimizer, along the gradient of this batch's
      loss alone: PyTorch adds each gradient to the last one unless it is cleared.
    - The losses come back as plain numbers, one per batch, in order.
    """
    network.train()
    losses = []
    for pictures, letters in batches:
        scores = network(pictures.to(device))
        loss = cross_entropy(scores, letters.to(device))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses


@torch.no_grad()
def evaluate(network: nn.Module, batches: Batches, device: torch.device) -> tuple[float, Tensor]:
    """The mean loss over all crops, and the confusion matrix. No weight moves."""
    network.eval()
    total = 0.0
    confusion = torch.zeros(len(LETTERS), len(LETTERS), dtype=torch.long)
    for pictures, letters in batches:
        scores = network(pictures.to(device)).cpu()
        total += cross_entropy(scores, letters, reduction="sum").item()
        confusion += confusion_matrix(letters, scores.argmax(dim=1))
    return total / int(confusion.sum()), confusion


def train(
    config: TrainConfig,
    runs_dir: Path = RUNS_DIR,
    tracking_dir: Path = TRACKING_DIR,
    workers: int = 0,
    pretrained: bool = True,
) -> Tensor:
    """Train as the config says, record it in MLflow, and return the test confusion matrix."""
    torch.manual_seed(config.seed)  # the new last layer starts from random weights
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    network = glyph_classifier(pretrained).to(device)
    optimizer = AdamW(network.parameters(), lr=config.learning_rate)

    run = runs_dir / config.run
    crops, validation_crops, test_crops = load_splits(config, run)
    batches = train_loader(crops, config.batch_size, config.balanced, config.seed, workers)
    validation = DataLoader(validation_crops, config.batch_size, num_workers=workers)
    test = DataLoader(test_crops, config.batch_size, num_workers=workers)

    open_tracking(tracking_dir)
    with mlflow.start_run(run_name=config.name):
        mlflow.log_params(asdict(config) | {"device": device.type, "torch": torch.__version__})
        mlflow.set_tags({"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "-s"))})
        mlflow.log_artifact(str(run / "run.json"))  # where the crops came from

        best_f1 = -1.0
        best_weights: dict[str, Tensor] = {}
        for epoch in range(config.epochs):
            crops.set_epoch(epoch)
            losses = train_epoch(network, batches, optimizer, device)
            loss, confusion = evaluate(network, validation, device)
            f1 = macro_f1(confusion)
            if epoch == 0:
                guessing = math.log(len(LETTERS))
                print(f"First batch: loss {losses[0]:.2f}; pure guessing gives {guessing:.2f}")
            scores = {
                "train_loss": sum(losses) / len(losses),
                "validation_loss": loss,
                "validation_f1": f1,
                "validation_accuracy": accuracy(confusion),
            }
            mlflow.log_metrics(scores, step=epoch)
            print(f"Epoch {epoch}: " + ", ".join(f"{k} {v:.3f}" for k, v in scores.items()))
            if f1 > best_f1:
                best_f1 = f1
                best_weights = {k: v.cpu().clone() for k, v in network.state_dict().items()}

        network.load_state_dict(best_weights)
        _, confusion = evaluate(network, test, device)
        mlflow.log_metrics({"test_f1": macro_f1(confusion), "test_accuracy": accuracy(confusion)})
        for letter, score in zip(LETTERS, f1_per_letter(confusion).tolist(), strict=True):
            mlflow.log_metric(f"test_f1_{letter_name(letter)}", score)
        mlflow.log_text(score_table(confusion), "test-scores.txt")
        mlflow.log_dict({"rows are the truth": confusion.tolist()}, "test-confusion.json")
        with tempfile.TemporaryDirectory() as folder:
            torch.save(best_weights, Path(folder) / "weights.pt")
            mlflow.log_artifact(str(Path(folder) / "weights.pt"))
    return confusion


def open_tracking(tracking_dir: Path) -> None:
    """Point MLflow at a database and a folder of files in tracking_dir, made if missing."""
    tracking_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(tracking_dir / 'mlflow.db').as_posix()}")
    if mlflow.get_experiment_by_name("glyph-classifier") is None:
        files = (tracking_dir / "files").resolve().as_uri()
        mlflow.create_experiment("glyph-classifier", artifact_location=files)
    mlflow.set_experiment("glyph-classifier")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the glyph classifier.")
    parser.add_argument("config", type=Path, help="the training's TOML config")
    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, os.cpu_count() or 1),
        help="processes that photograph crops for the network; default: one per CPU, at most 8",
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="train even with uncommitted changes, which MLflow then records",
    )
    args = parser.parse_args()
    if not args.allow_dirty and git("status", "--porcelain"):
        raise SystemExit("Uncommitted changes: commit first, so MLflow can name the code.")
    print(score_table(train(load_config(args.config), workers=args.workers)))


if __name__ == "__main__":
    main()
