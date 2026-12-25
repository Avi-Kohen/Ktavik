import json
from pathlib import Path

import numpy as np
import pytest
import torch
from ktavik_models.crops import CLASSES
from ktavik_models.real_hands import find_training, score_real_hands
from ktavik_models.train import glyph_classifier, open_tracking
from ktavik_synth.glyphs import CROP_SIZE, LETTERS
from mlflow import MlflowClient, log_artifact, search_runs, start_run
from PIL import Image

LAMED, YOD = LETTERS[11], LETTERS[9]


@pytest.fixture
def tracking(tmp_path: Path) -> Path:
    """An MLflow with two trainings of one name; the network of the later always answers yod."""
    tracking_dir = tmp_path / "mlflow"
    open_tracking(tracking_dir)
    weights = tmp_path / "weights.pt"
    for answer in (LAMED, YOD):
        network = glyph_classifier(pretrained=False)
        torch.nn.init.zeros_(network.get_submodule("fc").get_parameter("weight"))
        bias = network.get_submodule("fc").get_parameter("bias")
        bias.data = torch.eye(len(LETTERS))[CLASSES[answer]]
        torch.save(network.state_dict(), weights)
        with start_run(run_name="a-training"):
            log_artifact(str(weights))
    return tracking_dir


@pytest.fixture
def letters(tmp_path: Path) -> Path:
    """A run of real letters: arad has three yods and a lamed, samaria a yod and a lamed."""
    run = tmp_path / "letters-001"
    (run / "images").mkdir(parents=True)
    rng = np.random.default_rng(0)
    rows = []
    hands = [("arad", YOD)] * 3 + [("arad", LAMED), ("samaria", YOD), ("samaria", LAMED)]
    for i, (hand, letter) in enumerate(hands):
        file = f"images/{i}.png"
        pixels = rng.integers(90, 200, (CROP_SIZE, CROP_SIZE, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(run / file)
        rows.append(json.dumps({"file": file, "letter": letter, "split": "test", "font": hand}))
    (run / "labels.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (run / "run.json").write_text("{}", encoding="utf-8")
    return run


def test_each_hand_is_scored_with_the_latest_training_and_recorded(
    tracking: Path, letters: Path
) -> None:
    report = score_real_hands("a-training", letters, tracking)
    assert report.splitlines()[1].split()[:3] == ["samaria", "2", "0.500"]
    assert report.splitlines()[2].split()[:3] == ["arad", "4", "0.750"]

    [run] = search_runs(
        filter_string="attributes.run_name = 'a-training-on-letters-001'", output_format="list"
    )
    assert run.data.params["training_id"] == find_training("a-training")
    assert run.data.metrics["test_accuracy"] == pytest.approx(4 / 6)
    assert run.data.metrics["test_accuracy_samaria"] == 0.5
    files = {file.path for file in MlflowClient().list_artifacts(run.info.run_id)}
    assert files == {"run.json", "real-hands.txt", "test-confusion.json"}


def test_a_training_that_never_ran_is_named(tracking: Path) -> None:
    with pytest.raises(ValueError, match="no finished training called another"):
        find_training("another")
