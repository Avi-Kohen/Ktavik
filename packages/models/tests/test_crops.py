import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch
from ktavik_models.crops import (
    CLASSES,
    IMAGENET_MEAN,
    IMAGENET_STD,
    GlyphCrops,
    epoch_table,
    sampling_weights,
    to_tensor,
    train_loader,
)
from ktavik_synth.camera import NO_CAMERA
from ktavik_synth.glyphs import CROP_SIZE, LETTERS
from PIL import Image
from torchvision.models import ResNet18_Weights

YOD, TET = LETTERS[9], LETTERS[8]


@pytest.fixture
def run(tmp_path: Path) -> Path:
    """A run as unequal as the real one: 90 yods and 10 tets to train on, 3 yods to validate."""
    (tmp_path / "images").mkdir()
    rng = np.random.default_rng(0)
    rows = []
    for i, (letter, split) in enumerate(
        [(YOD, "validation")] * 3 + [(YOD, "train")] * 90 + [(TET, "train")] * 10
    ):
        file = f"images/{i:06d}-00.png"
        pixels = rng.integers(90, 200, (CROP_SIZE, CROP_SIZE, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(tmp_path / file)
        font = "gezer" if i % 2 else "siloam"
        rows.append({"file": file, "letter": letter, "split": split, "font": font})
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    (tmp_path / "labels.jsonl").write_text(text, encoding="utf-8")
    return tmp_path


# --- reading a run ---------------------------------------------------------------------------


def test_there_is_one_class_for_each_letter() -> None:
    assert list(CLASSES.values()) == list(range(22))


def test_a_split_holds_its_own_crops_and_their_classes(run: Path) -> None:
    assert GlyphCrops(run, "train").targets == [CLASSES[YOD]] * 90 + [CLASSES[TET]] * 10
    assert GlyphCrops(run, "validation").targets == [CLASSES[YOD]] * 3


def test_a_held_out_font_is_in_no_training_crop_and_in_every_test_crop(run: Path) -> None:
    everything = GlyphCrops(run, "train")
    others = GlyphCrops(run, "train", without="siloam")
    hidden = GlyphCrops(run, "train", only="siloam")
    assert {row["font"] for _, row in others.rows} == {"gezer"}
    assert {row["font"] for _, row in hidden.rows} == {"siloam"}
    assert sorted(others.rows + hidden.rows, key=lambda crop: crop[0]) == everything.rows


def test_a_split_with_no_crops_is_refused(run: Path) -> None:
    with pytest.raises(ValueError, match="no test crops"):
        GlyphCrops(run, "test")


def test_an_item_is_the_crop_in_its_own_row(run: Path) -> None:
    # With the camera off, the picture is the file, pixel for pixel. The first training crop is
    # the fourth of the run, after the three of validation.
    crops = GlyphCrops(run, "train", camera=NO_CAMERA)
    with Image.open(run / "images/000003-00.png") as file:
        assert crops.picture(0).tobytes() == file.tobytes()


# --- the camera ------------------------------------------------------------------------------


def test_a_training_crop_is_photographed_anew_in_every_epoch(run: Path) -> None:
    crops = GlyphCrops(run, "train")
    first = crops.picture(0).tobytes()
    assert crops.picture(0).tobytes() == first  # the same epoch draws it again exactly
    crops.set_epoch(1)
    assert crops.picture(0).tobytes() != first


def test_a_validation_crop_is_photographed_the_same_way_in_every_epoch(run: Path) -> None:
    crops = GlyphCrops(run, "validation")
    first = crops.picture(0).tobytes()
    crops.set_epoch(1)
    assert crops.picture(0).tobytes() == first


def test_the_camera_leaves_the_letter_its_size(run: Path) -> None:
    # A black square on grey keeps its area, give or take the tilt: were the camera's margin
    # squeezed into the picture instead of cut off, it would shrink by a third.
    pixels = np.full((CROP_SIZE, CROP_SIZE, 3), 170, dtype=np.uint8)
    pixels[16:48, 16:48] = 0
    Image.fromarray(pixels).save(run / "images/000003-00.png")
    crops = GlyphCrops(run, "train")
    areas = []
    for epoch in range(20):
        crops.set_epoch(epoch)
        picture = crops.picture(0)
        assert picture.size == (CROP_SIZE, CROP_SIZE)
        areas.append(int((np.asarray(picture.convert("L")) < 85).sum()))
    assert np.mean(areas) == pytest.approx(32 * 32, rel=0.1)


def test_a_bent_crop_is_bent_anew_in_every_epoch(run: Path) -> None:
    crops = GlyphCrops(run, "train", camera=NO_CAMERA, bend=1.0)
    first = crops.picture(0).tobytes()
    assert first != GlyphCrops(run, "train", camera=NO_CAMERA).picture(0).tobytes()
    assert crops.picture(0).tobytes() == first
    crops.set_epoch(1)
    assert crops.picture(0).tobytes() != first


# --- the tensor ------------------------------------------------------------------------------


def test_the_scale_is_the_one_the_pretrained_network_was_trained_on() -> None:
    preset = ResNet18_Weights.IMAGENET1K_V1.transforms()
    assert tuple(preset.mean) == IMAGENET_MEAN
    assert tuple(preset.std) == IMAGENET_STD


def test_a_tensor_has_its_channels_first_and_imagenets_scale() -> None:
    tensor = to_tensor(Image.new("RGB", (5, 3), (255, 0, 0)))
    assert tensor.shape == (3, 3, 5)  # channels, height, width
    assert tensor.dtype == torch.float32
    assert tensor[0, 0, 0].item() == pytest.approx((1 - IMAGENET_MEAN[0]) / IMAGENET_STD[0])
    assert tensor[1, 0, 0].item() == pytest.approx(-IMAGENET_MEAN[1] / IMAGENET_STD[1])


# --- Avi's piece: sampling_weights -----------------------------------------------------------


def test_each_crop_weighs_one_over_the_crops_of_its_letter() -> None:
    # Class 7 has four crops and class 2 has one.
    assert sampling_weights([7, 7, 2, 7, 7]) == pytest.approx([0.25, 0.25, 1.0, 0.25, 0.25])


def test_the_weights_of_every_letter_add_up_to_one() -> None:
    targets = [9] * 220 + [8] * 10 + [0] * 3
    totals: Counter[int] = Counter()
    for target, weight in zip(targets, sampling_weights(targets), strict=True):
        totals[target] += weight  # type: ignore[assignment]
    assert dict(totals) == pytest.approx({9: 1.0, 8: 1.0, 0: 1.0})


# --- the switch ------------------------------------------------------------------------------


def _drawn(run: Path, balanced: bool, seed: int = 0) -> list[int]:
    return list(train_loader(GlyphCrops(run, "train"), 16, balanced, seed).sampler)


def test_without_balancing_every_crop_comes_up_once(run: Path) -> None:
    drawn = _drawn(run, balanced=False)
    assert sorted(drawn) == list(range(100))
    assert drawn != sorted(drawn)


def test_with_balancing_the_letters_come_up_about_equally(run: Path) -> None:
    drawn = [i for seed in range(20) for i in _drawn(run, balanced=True, seed=seed)]
    assert len(drawn) == 20 * 100  # an epoch is as long as without balancing
    tets = sum(i >= 90 for i in drawn)  # a tenth of the crops
    assert tets / len(drawn) == pytest.approx(0.5, abs=0.05)


def test_the_same_seed_draws_the_same_epoch(run: Path) -> None:
    assert _drawn(run, balanced=True, seed=3) == _drawn(run, balanced=True, seed=3)
    assert _drawn(run, balanced=True, seed=3) != _drawn(run, balanced=True, seed=4)


def test_a_batch_is_what_the_network_takes(run: Path) -> None:
    images, targets = next(iter(train_loader(GlyphCrops(run, "train"), 16, balanced=True)))
    assert images.shape == (16, 3, CROP_SIZE, CROP_SIZE)
    assert targets.shape == (16,)


def test_the_table_counts_every_letter_of_an_epoch_both_ways(run: Path) -> None:
    rows = [line.split() for line in epoch_table(GlyphCrops(run, "train")).splitlines()[1:]]
    assert len(rows) == 22
    assert sum(int(row[1]) for row in rows) == sum(int(row[2]) for row in rows) == 100
    assert next(row[1] for row in rows if row[0] == "tet") == "10"
