import torch
from ktavik_models.held_out import font_table, hold_out_each_font
from ktavik_models.train import TrainConfig
from torch import Tensor

CONFIG = TrainConfig("plain", "a-run", True, 5, 128, 1e-4, seed=1)
FONTS = ["gezer", "mesha", "siloam"]


def test_each_font_is_held_out_once_and_nothing_else_changes() -> None:
    seen: list[TrainConfig] = []

    def train_one(config: TrainConfig) -> Tensor:
        seen.append(config)
        return torch.full((22, 22), len(seen))

    confusions = hold_out_each_font(CONFIG, FONTS, train_one)

    assert [config.held_out_font for config in seen] == FONTS
    assert [config.name for config in seen] == [f"plain-without-{font}" for font in FONTS]
    for config in seen:
        assert TrainConfig(**vars(config) | {"name": "plain", "held_out_font": None}) == CONFIG
    # The first training's matrix belongs to the first font, and so on.
    assert {font: int(matrix[0, 0]) for font, matrix in confusions.items()} == {
        "gezer": 1,
        "mesha": 2,
        "siloam": 3,
    }


def test_the_hardest_font_comes_first() -> None:
    perfect = torch.eye(22, dtype=torch.long)
    one_mistake = perfect.clone()
    one_mistake[8, 8], one_mistake[8, 9] = 0, 1
    lines = font_table({"easy": perfect, "hard": one_mistake}).splitlines()
    assert [line.split()[0] for line in lines[1:]] == ["hard", "easy"]
    assert lines[1].split()[1:3] == ["22", "0.955"]
