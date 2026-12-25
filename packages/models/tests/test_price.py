import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from ktavik_models.crops import CLASSES, GlyphCrops
from ktavik_models.price import Price, compare, price_table, score_and_record
from ktavik_models.train import glyph_classifier, open_tracking
from ktavik_synth.glyphs import CROP_SIZE, LETTERS
from ktavik_synth.photographs import VIEWS
from mlflow import log_artifact, search_runs, start_run
from PIL import Image

LAMED, YOD = LETTERS[11], LETTERS[9]


# --- letter against letter -------------------------------------------------------------------


def test_every_letter_is_counted_once_by_what_became_of_it() -> None:
    clean = [True] * 5 + [True] * 3 + [False] * 2 + [False] * 1
    photo = [True] * 5 + [False] * 3 + [True] * 2 + [False] * 1
    assert compare(clean, photo) == Price(both=5, lost=3, gained=2, neither=1)


def test_lost_and_gained_are_not_the_same_thing() -> None:
    assert compare([True], [False]) == Price(both=0, lost=1, gained=0, neither=0)
    assert compare([False], [True]) == Price(both=0, lost=0, gained=1, neither=0)


def test_views_of_different_lengths_are_refused() -> None:
    with pytest.raises(ValueError, match="shorter"):
        compare([True, True, False], [True, True])


def test_the_change_is_gained_less_lost() -> None:
    price = Price(both=50, lost=30, gained=10, neither=10)
    assert price.change == pytest.approx(-0.20)
    # The variance of a mean of 100 numbers that are -1, 0 or +1.
    changes = np.array([-1] * 30 + [1] * 10 + [0] * 60)
    assert price.margin == pytest.approx(1.96 * changes.std() / math.sqrt(100))


def test_letters_that_did_not_change_leave_no_doubt() -> None:
    assert Price(both=80, lost=0, gained=0, neither=20).margin == 0


def test_every_photograph_is_set_beside_the_drawing() -> None:
    right = {
        "drawing": [True, True, True, False],
        "infrared": [True, True, False, False],
        "colour": [False, False, False, True],
    }
    _, infrared, colour = price_table(right).splitlines()
    assert infrared.split()[:7] == ["infrared", "2", "1", "0", "1", "-25", "points,"]
    assert colour.split()[:7] == ["colour", "0", "3", "1", "0", "-50", "points,"]


# --- a run, from its crops to MLflow -----------------------------------------------------------


def _run(folder: Path, letters: dict[str, list[str]]) -> Path:
    (folder / "images").mkdir(parents=True)
    rng = np.random.default_rng(0)
    rows = []
    for view, members in letters.items():
        for number, letter in enumerate(members):
            file = f"images/{view}-{number}.png"
            pixels = rng.integers(90, 200, (CROP_SIZE, CROP_SIZE, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(folder / file)
            row = {"file": file, "letter": letter, "text": "arad-16", "number": number}
            row |= {"split": "test", "font": view, "photographed": view != "drawing"}
            rows.append(json.dumps(row))
    (folder / "labels.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (folder / "run.json").write_text("{}", encoding="utf-8")
    return folder


@pytest.fixture
def tracking(tmp_path: Path) -> Path:
    """An MLflow with one training, whose network always answers yod."""
    tracking_dir = tmp_path / "mlflow"
    open_tracking(tracking_dir)
    network = glyph_classifier(pretrained=False)
    torch.nn.init.zeros_(network.get_submodule("fc").get_parameter("weight"))
    network.get_submodule("fc").get_parameter("bias").data = torch.eye(22)[CLASSES[YOD]]
    torch.save(network.state_dict(), tmp_path / "weights.pt")
    with start_run(run_name="a-training"):
        log_artifact(str(tmp_path / "weights.pt"))
    return tracking_dir


def test_every_view_is_scored_and_recorded(tracking: Path, tmp_path: Path) -> None:
    run = _run(tmp_path / "arad-16-001", {view: [YOD, LAMED, YOD, YOD] for view in VIEWS})
    report = score_and_record("a-training", run, tracking)
    assert "infrared           3       0       0        1  +0 points" in report

    [recorded] = search_runs(
        filter_string="attributes.run_name = 'a-training-on-arad-16-001'", output_format="list"
    )
    for view in VIEWS:
        assert recorded.data.metrics[f"test_accuracy_{view}"] == 0.75


def test_the_views_are_those_of_the_run_and_the_first_is_the_clean_one(
    tracking: Path, tmp_path: Path
) -> None:
    run = _run(tmp_path / "sherds-001", {"clay": [YOD, YOD], "arad-40": [YOD, YOD]})
    lines = score_and_record("a-training", run, tracking).splitlines()
    assert "clay to         both    lost  gained  neither  change" in lines


def test_views_that_hold_other_letters_are_refused(tracking: Path, tmp_path: Path) -> None:
    letters = {view: [YOD, LAMED] for view in VIEWS} | {"colour": [LAMED, YOD]}
    with pytest.raises(ValueError, match="the colour does not hold the letters"):
        score_and_record("a-training", _run(tmp_path / "run", letters), tracking)


def test_only_the_drawing_goes_through_our_camera(tmp_path: Path) -> None:
    run = _run(tmp_path / "run", {view: [YOD] for view in VIEWS})
    for view in VIEWS:
        with Image.open(run / f"images/{view}-0.png") as crop:
            untouched = GlyphCrops(run, "test", only=view).picture(0).tobytes() == crop.tobytes()
        assert untouched == (view != "drawing")
