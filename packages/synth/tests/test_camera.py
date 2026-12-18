import random

import numpy as np
from ktavik_synth.camera import (
    DEFAULT_CAMERA,
    NO_CAMERA,
    Camera,
    epoch_seed,
    photograph,
)
from PIL import Image


def _frame() -> Image.Image:
    """The worst case for a tilt: dark ink touching all four edges of the image."""
    image = Image.new("RGB", (240, 60), (200, 170, 130))
    image.paste((20, 20, 20), (0, 0, 240, 60))
    image.paste((200, 170, 130), (6, 6, 234, 54))
    return image


def test_no_camera_changes_nothing() -> None:
    image = _frame()
    assert photograph(image, random.Random(0), NO_CAMERA).tobytes() == image.tobytes()


def test_tilt_never_pushes_ink_out_of_the_frame() -> None:
    tilt_only = Camera(tilt=0.08, blur=0, exposure=0, contrast=0, white_balance=0, noise=0,
                       quality=None)  # fmt: skip
    for seed in range(30):
        picture = np.asarray(photograph(_frame(), random.Random(seed), tilt_only))
        dark = picture.mean(axis=2) < 100
        border = np.concatenate([dark[0], dark[-1], dark[:, 0], dark[:, -1]])
        assert not border.any(), f"seed {seed}"
        assert dark.sum() > 0.5 * 2 * 6 * (240 + 60 - 12)  # the frame is still there


def test_a_photograph_comes_from_its_seed() -> None:
    image = _frame()
    first = photograph(image, random.Random(epoch_seed(0, 3, 17)), DEFAULT_CAMERA)
    again = photograph(image, random.Random(epoch_seed(0, 3, 17)), DEFAULT_CAMERA)
    other = photograph(image, random.Random(epoch_seed(0, 4, 17)), DEFAULT_CAMERA)
    assert first.tobytes() == again.tobytes()
    assert first.tobytes() != other.tobytes()


def test_epoch_seeds_differ_by_epoch_and_by_image() -> None:
    seeds = {epoch_seed(0, epoch, index) for epoch in range(10) for index in range(10)}
    assert len(seeds) == 100
