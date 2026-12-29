import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from ktavik_models.train import (
    TrainConfig,
    evaluate,
    glyph_classifier,
    load_config,
    load_splits,
    train,
    train_epoch,
)
from ktavik_synth.glyphs import CROP_SIZE, LETTERS
from mlflow import MlflowClient, artifacts, search_runs
from PIL import Image
from torch import Tensor, nn
from torch.nn.functional import cross_entropy
from torch.optim import SGD

CPU = torch.device("cpu")
Batches = list[tuple[Tensor, Tensor]]
FONTS = ("gezer", "siloam")
CONFIGS = Path(__file__).parents[3] / "configs"


@pytest.fixture
def small() -> Callable[[], nn.Module]:
    """Makes the same tiny network each time: 4 numbers in, 3 letters out."""

    def make() -> nn.Module:
        torch.manual_seed(0)
        return nn.Sequential(nn.Linear(4, 3), nn.Dropout(0.0))

    return make


@pytest.fixture
def batches() -> Batches:
    """Three batches of 8, each number showing which of the 3 letters it is."""
    letters = torch.arange(24) % 3
    pictures = torch.eye(4)[letters] + 0.1
    return list(zip(pictures.split(8), letters.split(8), strict=True))


# --- one epoch of training -------------------------------------------------------------------


def test_an_epoch_is_one_step_per_batch_along_that_batchs_gradient(
    small: Callable[[], nn.Module], batches: Batches
) -> None:
    network, by_hand = small(), small()
    losses = train_epoch(network, batches, SGD(network.parameters(), lr=0.5), CPU)

    expected = []
    for pictures, letters in batches:
        loss = cross_entropy(by_hand(pictures), letters)
        gradients = torch.autograd.grad(loss, list(by_hand.parameters()))
        with torch.no_grad():
            for weight, gradient in zip(by_hand.parameters(), gradients, strict=True):
                weight.sub_(0.5 * gradient)
        expected.append(loss.item())

    assert losses == pytest.approx(expected)
    for weight, wanted in zip(network.parameters(), by_hand.parameters(), strict=True):
        assert torch.allclose(weight, wanted)


def test_the_losses_are_plain_numbers_and_fall(
    small: Callable[[], nn.Module], batches: Batches
) -> None:
    network = small()
    optimizer = SGD(network.parameters(), lr=0.5)
    epochs = [train_epoch(network, batches, optimizer, CPU) for _ in range(20)]
    assert all(type(loss) is float for loss in epochs[0])
    assert sum(epochs[-1]) < sum(epochs[0]) / 2


def test_an_epoch_trains_in_training_mode(small: Callable[[], nn.Module], batches: Batches) -> None:
    network = small()
    network.eval()
    train_epoch(network, batches, SGD(network.parameters(), lr=0.5), CPU)
    assert network.training


# --- evaluation ------------------------------------------------------------------------------


def test_evaluation_reads_every_crop_and_moves_nothing(
    small: Callable[[], nn.Module], batches: Batches
) -> None:
    network = small()
    before = [weight.clone() for weight in network.parameters()]
    loss, confusion = evaluate(network, batches, CPU)
    pictures, letters = (torch.cat(part) for part in zip(*batches, strict=True))
    assert confusion.sum(dim=1).tolist() == [8, 8, 8] + [0] * 19
    assert loss == pytest.approx(cross_entropy(network(pictures), letters).item())
    assert not network.training
    assert all(torch.equal(a, b) for a, b in zip(before, network.parameters(), strict=True))


# --- the network and its config --------------------------------------------------------------


def test_the_network_gives_each_crop_a_score_for_each_letter() -> None:
    network = glyph_classifier(pretrained=False)
    assert network(torch.zeros(2, 3, CROP_SIZE, CROP_SIZE)).shape == (2, 22)


def test_the_two_trainings_differ_only_in_balancing() -> None:
    on = load_config(CONFIGS / "classifier-balanced.toml")
    off = load_config(CONFIGS / "classifier-unbalanced.toml")
    assert (on.balanced, off.balanced) == (True, False)
    same = {"name": "", "balanced": True}
    assert TrainConfig(**vars(on) | same) == TrainConfig(**vars(off) | same)


@pytest.mark.parametrize("bend", [0.5, 1, 1.5, 2])
def test_the_bent_trainings_differ_from_the_balanced_one_only_in_bending(bend: float) -> None:
    straight = load_config(CONFIGS / "classifier-balanced.toml")
    bent = load_config(CONFIGS / f"classifier-bend-{bend}.toml")
    assert bent == replace(straight, name=f"classifier-bend-{bend}", bend=bend)


def test_the_rough_training_differs_from_the_bent_one_only_in_its_clay() -> None:
    smooth = load_config(CONFIGS / "classifier-bend-1.5.toml")
    rough = load_config(CONFIGS / "classifier-rough-0.3.toml")
    assert rough == replace(smooth, name="classifier-rough-0.3", run="glyphs-003")


@pytest.mark.parametrize("seed", [2, 3])
@pytest.mark.parametrize("name", ["classifier-rough-0.3", "classifier-bend-1.5"])
def test_a_repeated_training_differs_only_in_its_seed(name: str, seed: int) -> None:
    first = load_config(CONFIGS / f"{name}.toml")
    again = load_config(CONFIGS / f"{name}-seed-{seed}.toml")
    assert again == replace(first, name=f"{name}-seed-{seed}", seed=seed)


# --- a whole training ------------------------------------------------------------------------


@pytest.fixture
def runs(tmp_path: Path) -> Path:
    """A runs folder holding one run: each letter twice to train on, once in the other splits."""
    run = tmp_path / "runs" / "tiny"
    (run / "images").mkdir(parents=True)
    rng = np.random.default_rng(0)
    rows = []
    for i, split in enumerate(["train", "train", "validation", "test"]):
        for j, letter in enumerate(LETTERS):
            file = f"images/{i:03d}-{j:02d}.png"
            pixels = rng.integers(90, 200, (CROP_SIZE, CROP_SIZE, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(run / file)
            row = {"file": file, "letter": letter, "split": split, "font": FONTS[j % 2]}
            rows.append(json.dumps(row))
    (run / "labels.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (run / "run.json").write_text("{}", encoding="utf-8")
    return tmp_path / "runs"


def test_a_training_is_recorded_with_its_config_scores_and_weights(
    runs: Path, tmp_path: Path
) -> None:
    config = TrainConfig("tiny-training", "tiny", True, 2, 16, 1e-4, seed=1)
    confusion = train(config, runs, tmp_path / "mlflow", pretrained=False)
    assert confusion.sum() == 22

    [run] = search_runs(experiment_names=["glyph-classifier"], output_format="list")
    assert run.info.run_name == "tiny-training"
    assert run.data.params["balanced"] == "True"
    assert {"validation_f1", "test_f1", "test_f1_tet"} <= run.data.metrics.keys()
    history = MlflowClient().get_metric_history(run.info.run_id, "train_loss")
    assert [point.step for point in history] == [0, 1]

    weights = artifacts.download_artifacts(run_id=run.info.run_id, artifact_path="weights.pt")
    glyph_classifier(pretrained=False).load_state_dict(torch.load(weights))


def test_a_held_out_font_is_in_the_test_and_nowhere_else(runs: Path) -> None:
    def fonts(held_out_font: str | None) -> list[set[str]]:
        config = TrainConfig("tiny", "tiny", True, 1, 16, 1e-4, 1, held_out_font)
        return [{row["font"] for _, row in c.rows} for c in load_splits(config, runs / "tiny")]

    assert fonts("siloam") == [{"gezer"}, {"gezer"}, {"siloam"}]
    assert fonts(None) == [{"gezer", "siloam"}] * 3


def test_only_training_letters_are_bent(runs: Path) -> None:
    config = TrainConfig("tiny", "tiny", True, 1, 16, 1e-4, 1, bend=0.5)
    assert [crops.bend for crops in load_splits(config, runs / "tiny")] == [0.5, 0, 0]
