"""Test the classifier on hands it has never seen: hold out each font in turn.

    uv run python -m ktavik_models.held_out configs/classifier-balanced.toml

The test books are new to the network, but their eight fonts are the fonts it trained on. A real
inscription is a ninth hand. So the training is repeated once for each font: seven fonts to learn
from, the eighth to be tested on. Added together, the eight tests are exactly the test crops of a
plain training, each now read by a network that never saw its font, so the two scores can be set
side by side.
"""

import argparse
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import mlflow
import torch
from ktavik_synth.generate import RUNS_DIR, git
from torch import Tensor

from ktavik_models.crops import GlyphCrops
from ktavik_models.scores import accuracy, macro_f1, score_table
from ktavik_models.train import TrainConfig, load_config, train


def hold_out_each_font(
    config: TrainConfig, fonts: Sequence[str], train_one: Callable[[TrainConfig], Tensor]
) -> dict[str, Tensor]:
    """Train once for each font, that font held out; return each font's test confusion matrix.

    The contract, which tests/test_held_out.py checks:

    - train_one(config) runs one training and returns its confusion matrix. It is called once for
      each font, in order.
    - Each call gets a copy of config, made with replace(config, ...), that differs in two things:
      held_out_font is the font, and name is "<name>-without-<font>", so MLflow can tell the
      trainings apart.
    - The answer maps each font to the confusion matrix of the training that never saw it.
    """
    confusions = {}
    for font in fonts:
        name = f"{config.name}-without-{font}"
        confusions[font] = train_one(replace(config, name=name, held_out_font=font))
    return confusions


def font_table(confusions: Mapping[str, Tensor], title: str = "held-out font") -> str:
    """How well each font was read by the network that never saw it, the hardest font first."""
    lines = [f"{title:<24}{'crops':>8}{'accuracy':>10}{'macro F1':>10}"]
    for font, confusion in sorted(confusions.items(), key=lambda item: accuracy(item[1])):
        scores = f"{accuracy(confusion):>10.3f}{macro_f1(confusion):>10.3f}"
        lines.append(f"{font:<24}{int(confusion.sum()):>8}{scores}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Hold out each font of a run in turn.")
    parser.add_argument("config", type=Path, help="the TOML config of the training to repeat")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()
    if not args.allow_dirty and git("status", "--porcelain"):
        raise SystemExit("Uncommitted changes: commit first, so MLflow can name the code.")

    config = load_config(args.config)
    fonts = sorted({row["font"] for _, row in GlyphCrops(RUNS_DIR / config.run, "test").rows})

    def train_one(one: TrainConfig) -> Tensor:
        print(f"\n{one.name}")
        confusion = train(one, workers=args.workers)
        print(f"Test on {one.held_out_font}: accuracy {accuracy(confusion):.3f}")
        return confusion

    confusions = hold_out_each_font(config, fonts, train_one)
    together = torch.stack(list(confusions.values())).sum(dim=0)
    report = f"{font_table(confusions)}\n\n{score_table(together)}"
    with mlflow.start_run(run_name=f"{config.name}-each-font-held-out"):
        mlflow.log_metrics({"test_f1": macro_f1(together), "test_accuracy": accuracy(together)})
        mlflow.log_text(report, "held-out-fonts.txt")
    print(f"\n{report}")


if __name__ == "__main__":
    main()
