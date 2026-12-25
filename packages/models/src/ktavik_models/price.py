"""Read the same letters clean and photographed, and say what the photograph cost.

    uv run python -m ktavik_synth.photographs data/runs/arad-16-001
    uv run python -m ktavik_models.price classifier-bend-1.5 data/runs/arad-16-001

A run of ktavik_synth.photographs holds every letter several times: from the researchers' drawing,
and from each photograph. Two scores side by side would hide what happened in between, since one
letter lost and another gained leave the score as it was. So the letters are compared one by one:
how many the network read in the drawing and lost in the photograph, and how many the other way.

As with ktavik_models.real_hands, these letters judge the work and never steer it.

The same question can be asked about the surface alone, of a run of ktavik_synth.sherds, whose views
are our clay and real sherds. Those are there to steer by (ADR-0015).

    uv run python -m ktavik_synth.sherds data/runs/sherds-001
    uv run python -m ktavik_models.price classifier-bend-1.5 data/runs/sherds-001
"""

import argparse
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import mlflow
import torch
from ktavik_synth.generate import git
from torch import nn

from ktavik_models.crops import GlyphCrops
from ktavik_models.held_out import font_table
from ktavik_models.readings import read
from ktavik_models.real_hands import find_training, load_network
from ktavik_models.scores import accuracy, confusion_matrix, macro_f1, score_table
from ktavik_models.train import TRACKING_DIR, open_tracking


@dataclass(frozen=True)
class Price:
    """What became of the same letters between two views, the clean one first."""

    both: int  # read right in both
    lost: int  # right in the clean view, wrong in the photograph
    gained: int  # wrong in the clean view, right in the photograph
    neither: int  # wrong in both

    @property
    def change(self) -> float:
        """The photograph's accuracy less the clean view's."""
        return (self.gained - self.lost) / (self.both + self.lost + self.gained + self.neither)

    @property
    def margin(self) -> float:
        """How far the change could be off, either way, in 95 of 100 such sets of letters.

        Only the letters whose reading changed add to it, which is what pairing buys.
        """
        letters = self.both + self.lost + self.gained + self.neither
        spread = self.lost + self.gained - (self.gained - self.lost) ** 2 / letters
        return 1.96 * math.sqrt(spread) / letters


def compare(clean: Sequence[bool], photo: Sequence[bool]) -> Price:
    """Follow each letter from the clean view to the photograph, and count what became of it.

    The contract, which tests/test_price.py checks:

    - Place i of clean and place i of photo are the same letter: True where the network read it
      right in that view. The two are walked together with zip(..., strict=True), so that lists of
      different lengths are an error and not a silent mistake.
    - both, lost, gained and neither count the four things that can happen to a letter, as Price
      describes them. Every letter is counted once.
    """
    pairs = list(zip(clean, photo, strict=True))
    both = sum(before and after for before, after in pairs)
    lost = sum(before and not after for before, after in pairs)
    gained = sum(after and not before for before, after in pairs)
    return Price(both, lost, gained, len(pairs) - both - lost - gained)


def price_table(right: dict[str, list[bool]]) -> str:
    """What each view cost, letter against letter, beside the first one, which is the clean one."""
    clean, *photos = right
    lines = [f"{f'{clean} to':<12}{'both':>8}{'lost':>8}{'gained':>8}{'neither':>9}  change"]
    for view in photos:
        price = compare(right[clean], right[view])
        counts = f"{price.both:>8}{price.lost:>8}{price.gained:>8}{price.neither:>9}"
        change = f"{100 * price.change:+.0f} points, give or take {100 * price.margin:.0f}"
        lines.append(f"{view:<12}{counts}  {change}")
    return "\n".join(lines)


def score_photographs(
    network: nn.Module, run: Path
) -> tuple[dict[str, torch.Tensor], dict[str, list[bool]]]:
    """For each view of the run, its confusion matrix, and which of its letters were read right."""
    confusions, right, letters = {}, {}, None
    # The views in the order the run was written in, the clean one first.
    views = dict.fromkeys(row["font"] for _, row in GlyphCrops(run, "test").rows)
    for view in views:
        crops = GlyphCrops(run, "test", only=view)
        numbers = [(row["text"], row["number"], row["letter"]) for _, row in crops.rows]
        if letters not in (None, numbers):
            raise ValueError(f"{run}: the {view} does not hold the letters of the other views")
        letters = numbers
        with torch.no_grad():
            answers = read(network, crops)
        confusions[view] = confusion_matrix(torch.tensor(crops.targets), torch.tensor(answers))
        right[view] = [a == b for a, b in zip(answers, crops.targets, strict=True)]
    return confusions, right


def score_and_record(training: str, run: Path, tracking_dir: Path = TRACKING_DIR) -> str:
    """Read every view with a training's network, record the scores in MLflow, and report them."""
    open_tracking(tracking_dir)
    training_id = find_training(training)
    confusions, right = score_photographs(load_network(training_id), run)
    tables = [font_table(confusions, "view"), price_table(right)]
    tables += [f"{view}\n{score_table(confusion)}" for view, confusion in confusions.items()]
    report = "\n\n".join(tables)
    with mlflow.start_run(run_name=f"{training}-on-{run.name}"):
        mlflow.log_params({"training": training, "training_id": training_id, "run": run.name})
        mlflow.set_tags({"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "-s"))})
        mlflow.log_artifact(str(run / "run.json"))  # where the letters came from
        for view, confusion in confusions.items():
            mlflow.log_metric(f"test_accuracy_{view}", accuracy(confusion))
            mlflow.log_metric(f"test_f1_{view}", macro_f1(confusion))
        mlflow.log_text(report, "photographs.txt")
        mlflow.log_dict(right, "right.json")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Say what a photograph costs a network.")
    parser.add_argument("training", help="the name of a finished training in MLflow")
    parser.add_argument("run", type=Path, help="a run of ktavik_synth.photographs or .sherds")
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()
    if not args.allow_dirty and git("status", "--porcelain"):
        raise SystemExit("Uncommitted changes: commit first, so MLflow can name the code.")
    print(score_and_record(args.training, args.run))


if __name__ == "__main__":
    main()
