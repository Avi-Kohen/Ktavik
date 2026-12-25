"""Test a trained network on letters that people wrote.

    uv run python -m ktavik_synth.ostraca data/runs/ostraca-001
    uv run python -m ktavik_models.real_hands classifier-bend-1.5 data/runs/ostraca-001

Nothing is trained here. The weights that a training left in MLflow are loaded, the network reads
every letter once, and its scores are recorded beside those of the training. These letters judge
the work; they never steer it. Choosing a setting because it does well on them would make them one
more validation set, and leave nothing to say how the network reads a hand it was not tuned to.
"""

import argparse
import os
from pathlib import Path

import mlflow
import torch
from ktavik_synth.generate import git
from torch import Tensor, nn
from torch.utils.data import DataLoader

from ktavik_models.crops import GlyphCrops
from ktavik_models.held_out import font_table
from ktavik_models.scores import accuracy, macro_f1, score_table
from ktavik_models.train import TRACKING_DIR, evaluate, glyph_classifier, open_tracking


def find_training(name: str) -> str:
    """The MLflow id of the latest finished training of that name."""
    found = mlflow.search_runs(
        filter_string=f"attributes.run_name = '{name}' and attributes.status = 'FINISHED'",
        order_by=["attributes.start_time DESC"],
        output_format="list",
    )
    if not found:
        raise ValueError(f"MLflow has no finished training called {name}")
    training_id: str = found[0].info.run_id
    return training_id


def load_network(training_id: str) -> nn.Module:
    """The network as that training left it."""
    weights = mlflow.artifacts.download_artifacts(run_id=training_id, artifact_path="weights.pt")
    network = glyph_classifier(pretrained=False)
    network.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return network


def read_hands(network: nn.Module, run: Path, workers: int = 0) -> dict[str, Tensor]:
    """The confusion matrix of each set of letters in the run."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    network = network.to(device)
    confusions = {}
    for hand in sorted({row["font"] for _, row in GlyphCrops(run, "test").rows}):
        letters = DataLoader(GlyphCrops(run, "test", only=hand), 128, num_workers=workers)
        _, confusions[hand] = evaluate(network, letters, device)
    return confusions


def score_real_hands(
    training: str, run: Path, tracking_dir: Path = TRACKING_DIR, workers: int = 0
) -> str:
    """Read the run with a training's network, record the scores in MLflow, and report them."""
    open_tracking(tracking_dir)
    training_id = find_training(training)
    confusions = read_hands(load_network(training_id), run, workers)
    together = torch.stack(list(confusions.values())).sum(dim=0)
    report = f"{font_table(confusions, 'real hands')}\n\n{score_table(together)}"
    with mlflow.start_run(run_name=f"{training}-on-{run.name}"):
        mlflow.log_params({"training": training, "training_id": training_id, "run": run.name})
        mlflow.set_tags({"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "-s"))})
        mlflow.log_artifact(str(run / "run.json"))  # where the letters came from
        mlflow.log_metrics({"test_f1": macro_f1(together), "test_accuracy": accuracy(together)})
        for hand, confusion in confusions.items():
            mlflow.log_metric(f"test_accuracy_{hand}", accuracy(confusion))
        mlflow.log_text(report, "real-hands.txt")
        rows = {hand: confusion.tolist() for hand, confusion in confusions.items()}
        mlflow.log_dict(rows, "test-confusion.json")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Test a trained network on real letters.")
    parser.add_argument("training", help="the name of a finished training in MLflow")
    parser.add_argument("run", type=Path, help="a run of ktavik_synth.ostraca")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()
    if not args.allow_dirty and git("status", "--porcelain"):
        raise SystemExit("Uncommitted changes: commit first, so MLflow can name the code.")
    print(score_real_hands(args.training, args.run, workers=args.workers))


if __name__ == "__main__":
    main()
