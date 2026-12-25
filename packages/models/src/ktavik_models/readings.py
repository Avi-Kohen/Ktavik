"""Draw what a trained network reads in letters that people wrote.

    uv run python -m ktavik_models.readings classifier-bend-1.5 data/runs/ostraca-001 \
        docs/assets/real-hands.png

A column for each letter, and under every picture the network's answer in the modern script: green
where it is right, red where it is not. The pictures are drawn at random, the same ones for the
same seed, and never picked by hand: a figure of the best readings would say nothing.
"""

import argparse
import random
from collections.abc import Sequence
from pathlib import Path

import matplotlib
import torch
from ktavik_synth.glyphs import LETTERS
from ktavik_synth.render import to_hebrew
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

from ktavik_models.crops import GlyphCrops
from ktavik_models.real_hands import find_training, load_network
from ktavik_models.train import TRACKING_DIR, open_tracking

matplotlib.use("Agg")  # draw to files only; no window, on any machine

import matplotlib.pyplot as plt

RIGHT, WRONG = "#1a7f37", "#cf222e"
FONT = "DejaVu Sans"  # comes with matplotlib, so the picture is the same on every machine
CREDIT = (
    "Letters of the Arad and Samaria ostraca, traced by Shaus et al. and Faigenbaum-Golovin et al. "
    "(PLOS ONE, 2020, CC BY 4.0), written here in synthetic ink on synthetic clay."
)


def read(network: nn.Module, crops: Dataset[tuple[Tensor, int]]) -> list[int]:
    """The network's answer for every crop, in order: the class it gives the highest score.

    The contract, which tests/test_readings.py checks:

    - The network is put in evaluation mode first, so that a crop's answer does not depend on
      the crops read together with it.
    - The crops are read in batches of 128, DataLoader(crops, 128), which come in order. Each is
      a pair: the pictures, and their true letters, which reading must not use.
    - The network gives each picture 22 scores. Its answer is the place of the highest one.
    - The answers come back as one list of plain numbers.
    """
    network.eval()
    answers: list[int] = []
    for pictures, _ in DataLoader(crops, 128):
        answers += network(pictures).argmax(dim=1).tolist()
    return answers


def pick(targets: Sequence[int], each: int, seed: int) -> dict[int, list[int]]:
    """For every letter that has crops, `each` of them drawn at random, or all if it has fewer."""
    rng = random.Random(seed)
    picked = {}
    for target in sorted(set(targets)):
        indices = [index for index, other in enumerate(targets) if other == target]
        picked[target] = rng.sample(indices, min(each, len(indices)))
    return picked


def draw(
    crops: GlyphCrops, answers: Sequence[int], out: Path, each: int = 6, seed: int = 0
) -> None:
    """One column for each letter, alef on the right, and the answer under each picture."""
    columns = pick(crops.targets, each, seed)
    size = (0.9 * len(columns), 1.2 * each + 0.8)
    fig, axes = plt.subplots(each, len(columns), figsize=size, squeeze=False)
    for ax in axes.flat:
        ax.set_axis_off()
    for column, (target, indices) in zip(axes.T[::-1], columns.items(), strict=True):
        column[0].set_title(to_hebrew(LETTERS[target]), fontsize=20, pad=8, family=FONT)
        for ax, index in zip(column, indices, strict=False):
            ax.imshow(crops.picture(index))
            answer = to_hebrew(LETTERS[answers[index]])
            colour = RIGHT if answers[index] == target else WRONG
            style = {"color": colour, "fontsize": 13, "weight": "bold", "family": FONT}
            ax.text(0.5, -0.02, answer, transform=ax.transAxes, ha="center", va="top", **style)
    fig.supxlabel(CREDIT, fontsize=6, family=FONT)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.08, wspace=0.06, hspace=0.4)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)  # under the 1 MB pre-commit limit
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw what a network reads in real letters.")
    parser.add_argument("training", help="the name of a finished training in MLflow")
    parser.add_argument("run", type=Path, help="a run of ktavik_synth.ostraca")
    parser.add_argument("out", type=Path, help="the picture to draw")
    args = parser.parse_args()
    open_tracking(TRACKING_DIR)
    network = load_network(find_training(args.training))
    crops = GlyphCrops(args.run, "test")
    with torch.no_grad():
        answers = read(network, crops)
    draw(crops, answers, args.out)
    right = sum(a == b for a, b in zip(answers, crops.targets, strict=True))
    print(f"{right} of {len(answers)} letters read right. Wrote {args.out}")


if __name__ == "__main__":
    main()
