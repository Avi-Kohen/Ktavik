import random

import numpy as np
import pytest
import torch
from ktavik_models import hands
from ktavik_models.hands import bend_letter, read_from
from PIL import Image


class Furthest(random.Random):
    """Draws the largest number each time, so that a test knows how a letter was bent."""

    def uniform(self, a: float, b: float) -> float:
        return b


@pytest.fixture
def bar() -> Image.Image:
    """An upright black bar in the middle of a grey 64x64 picture."""
    pixels = np.full((64, 64, 3), 170, dtype=np.uint8)
    pixels[12:52, 28:36] = 0
    return Image.fromarray(pixels)


def _dark(picture: Image.Image) -> np.ndarray:
    return np.asarray(picture.convert("L")) < 85


# --- Avi's piece: read_from ------------------------------------------------------------------


def _point(
    x: float,
    y: float,
    slant: float = 0,
    width: float = 1,
    height: float = 1,
    wobble_x: float = 0,
    wobble_y: float = 0,
) -> tuple[float, float]:
    wobble = torch.tensor(wobble_x), torch.tensor(wobble_y)
    from_x, from_y = read_from(torch.tensor(x), torch.tensor(y), slant, width, height, *wobble)
    return round(from_x.item(), 4), round(from_y.item(), 4)


def test_an_unbent_letter_is_read_from_where_it_is() -> None:
    assert _point(0.8, -0.4) == (0.8, -0.4)


def test_a_letter_twice_as_wide_shows_at_08_what_was_at_04() -> None:
    assert _point(0.8, 0.6, width=2) == (0.4, 0.6)


def test_a_letter_half_as_tall_shows_at_03_what_was_at_06() -> None:
    assert _point(0.8, 0.3, height=0.5) == (0.8, 0.6)


def test_leaning_moves_the_top_and_the_bottom_opposite_ways_and_not_the_middle() -> None:
    assert _point(0.0, -1.0, slant=0.3) == (-0.3, -1.0)
    assert _point(0.0, 0.0, slant=0.3) == (0.0, 0.0)
    assert _point(0.0, 1.0, slant=0.3) == (0.3, 1.0)


def test_a_letter_is_stretched_then_leaned_then_wobbled() -> None:
    # Across: 0.8 / 2 = 0.4, then 0.3 * -1 makes it 0.1, then 0.05 makes it 0.15.
    bent = _point(0.8, -1.0, slant=0.3, width=2, height=2, wobble_x=0.05, wobble_y=0.1)
    assert bent == (0.15, -0.4)


# --- the bent letter -------------------------------------------------------------------------


def test_at_strength_0_nothing_changes_and_nothing_is_drawn(bar: Image.Image) -> None:
    # The camera draws from the same rng next, so a training without bending is photographed
    # exactly as it was before bending existed.
    rng = random.Random(1)
    before = rng.getstate()
    assert bend_letter(bar, rng, 0).tobytes() == bar.tobytes()
    assert rng.getstate() == before


def test_a_letter_is_bent_the_same_way_by_the_same_seed_alone(bar: Image.Image) -> None:
    bent = bend_letter(bar, random.Random(1))
    assert (bent.size, bent.mode) == (bar.size, "RGB")
    assert bent.tobytes() == bend_letter(bar, random.Random(1)).tobytes()
    assert bent.tobytes() != bend_letter(bar, random.Random(2)).tobytes()
    assert bent.tobytes() != bar.tobytes()


def test_a_positive_slant_leans_to_the_right(
    bar: Image.Image, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(hands, "STRETCH", 0)
    monkeypatch.setattr(hands, "WOBBLE", 0)
    dark = _dark(bend_letter(bar, Furthest()))
    top, middle, bottom = (np.flatnonzero(dark[row]).mean() for row in (14, 31, 49))
    assert top > middle + 3 > bottom + 6


def test_a_stretched_letter_is_wider_and_taller(
    bar: Image.Image, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(hands, "SLANT", 0)
    monkeypatch.setattr(hands, "WOBBLE", 0)
    dark = _dark(bend_letter(bar, Furthest()))
    assert dark.any(axis=0).sum() == pytest.approx(8 * 1.25, abs=1)
    assert dark.any(axis=1).sum() == pytest.approx(40 * 1.25, abs=1)


def test_the_surface_goes_on_where_the_letter_was_pulled_away(bar: Image.Image) -> None:
    # Every pixel stays between the ink and the surface: no black or white corners.
    bent = np.asarray(bend_letter(bar, random.Random(1), 2))
    assert (bent[[0, 0, -1, -1], [0, -1, 0, -1]] == 170).all()
