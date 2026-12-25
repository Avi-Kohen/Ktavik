import json
from pathlib import Path

import numpy as np
import pytest
import torch
from ktavik_models.crops import GlyphCrops
from ktavik_models.readings import draw, pick, read
from ktavik_synth.glyphs import CROP_SIZE, LETTERS
from PIL import Image
from torch import Tensor, nn
from torch.utils.data import Dataset


class Pictures(Dataset[tuple[Tensor, int]]):
    """300 pictures of 22 numbers, the highest one at the letter; every true letter is given as 0.

    A network that passes them on unchanged gives each letter its score.
    """

    def __init__(self) -> None:
        self.letters = torch.randint(22, (300,), generator=torch.Generator().manual_seed(0))
        self.pictures = torch.eye(22)[self.letters] + 0.5

    def __len__(self) -> int:
        return len(self.letters)

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        if index >= len(self):
            raise IndexError(index)
        return self.pictures[index], 0


def test_the_answer_is_the_letter_with_the_highest_score_in_order() -> None:
    pictures = Pictures()
    answers = read(nn.Identity(), pictures)
    assert answers == pictures.letters.tolist()
    assert all(type(answer) is int for answer in answers)


def test_reading_is_done_in_evaluation_mode() -> None:
    # In training mode, dropout wipes out nine scores in ten; in evaluation mode it does nothing.
    pictures = Pictures()
    network = nn.Dropout(0.9)
    assert network.training
    assert read(network, pictures) == pictures.letters.tolist()


def test_the_same_seed_picks_the_same_letters() -> None:
    targets = [3] * 10 + [7] * 2 + [3] * 10
    picked = pick(targets, 4, seed=1)
    assert picked == pick(targets, 4, seed=1) != pick(targets, 4, seed=2)
    assert len(set(picked[3])) == 4
    assert sorted(picked[7]) == [10, 11]  # it has only two
    assert all(targets[index] == target for target, some in picked.items() for index in some)


@pytest.fixture
def crops(tmp_path: Path) -> GlyphCrops:
    """Three alefs and a tav."""
    (tmp_path / "images").mkdir()
    rng = np.random.default_rng(0)
    rows = []
    for i, letter in enumerate([LETTERS[0]] * 3 + [LETTERS[21]]):
        pixels = rng.integers(90, 200, (CROP_SIZE, CROP_SIZE, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(tmp_path / f"images/{i}.png")
        row = {"file": f"images/{i}.png", "letter": letter, "split": "test", "font": "arad"}
        rows.append(json.dumps(row))
    (tmp_path / "labels.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return GlyphCrops(tmp_path, "test")


def test_the_picture_is_drawn_the_same_each_time(crops: GlyphCrops, tmp_path: Path) -> None:
    first, second = tmp_path / "new" / "first.png", tmp_path / "second.png"
    draw(crops, [0, 0, 5, 21], first, each=2)
    draw(crops, [0, 0, 5, 21], second, each=2)
    assert first.read_bytes() == second.read_bytes()
    with Image.open(first) as picture:
        assert picture.width > 100
