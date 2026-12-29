import math
import random

import numpy as np
from ktavik_synth.degrade import carve, clay, degrade, fractal_noise, grain, stone
from ktavik_synth.fonts import fonts_in_use
from ktavik_synth.render import DEFAULT_JITTER, Line, render_line
from PIL import Image

SIZE = (300, 60)  # width, height


def _clean() -> Image.Image:
    spec = next(spec for spec in fonts_in_use() if spec.id == "culmus-siloam")
    line = Line("test", ("יברככ", "יהוה"))
    return render_line(line, spec, "dot", DEFAULT_JITTER, random.Random(0))


def test_fractal_noise_fills_zero_to_one() -> None:
    noise = fractal_noise(SIZE, np.random.default_rng(0))
    assert noise.shape == (60, 300)
    assert noise.dtype == np.float32
    assert np.isclose(noise.min(), 0) and np.isclose(noise.max(), 1)


def test_fractal_noise_is_smooth() -> None:
    # Neighbouring pixels of white noise differ by a third on average; these barely differ.
    noise = fractal_noise(SIZE, np.random.default_rng(0))
    assert float(np.abs(np.diff(noise, axis=1)).mean()) < 0.05


def test_fractal_noise_comes_from_its_seed() -> None:
    first = fractal_noise(SIZE, np.random.default_rng(1))
    assert np.array_equal(first, fractal_noise(SIZE, np.random.default_rng(1)))
    assert not np.array_equal(first, fractal_noise(SIZE, np.random.default_rng(2)))


def test_clay_is_a_warm_colour() -> None:
    surface = clay(SIZE, np.random.default_rng(0))
    assert surface.shape == (60, 300, 3)
    red, green, blue = (float(surface[:, :, channel].mean()) for channel in range(3))
    assert red > green > blue


def test_grain_strays_from_one_by_its_strength() -> None:
    for strength in (0.1, 0.3):
        rough = grain(SIZE, np.random.default_rng(0), strength)
        assert rough.shape == (60, 300)
        assert rough.dtype == np.float32
        assert np.isclose(rough.mean(), 1, atol=1e-4)  # as bright on average as it was
        assert np.isclose(rough.std(), strength, atol=1e-4)


def test_grain_without_strength_changes_nothing() -> None:
    assert np.array_equal(grain(SIZE, np.random.default_rng(0), 0), np.ones((60, 300)))


def test_grain_has_lumps_of_several_sizes() -> None:
    rough = grain(SIZE, np.random.default_rng(0), 0.2) - 1
    # Averaging squares of four by four pixels takes white noise down to a quarter of its strength,
    # and leaves smooth noise as it was. Grain is both, so it lands between.
    squares = rough.reshape(15, 4, 75, 4).mean(axis=(1, 3))
    assert 0.4 < squares.std() / rough.std() < 0.8


def test_grain_comes_from_its_seed() -> None:
    first = grain(SIZE, np.random.default_rng(1), 0.2)
    assert np.array_equal(first, grain(SIZE, np.random.default_rng(1), 0.2))
    assert not np.array_equal(first, grain(SIZE, np.random.default_rng(2), 0.2))


def _roughness(seed: int, roughest: float) -> float:
    """The strength of the grain that clay drew, read back by dividing the smooth clay out."""
    smooth = clay(SIZE, np.random.default_rng(seed))
    return float((clay(SIZE, np.random.default_rng(seed), roughest) / smooth).std())


def test_each_clay_draws_its_own_roughness_up_to_the_roughest() -> None:
    drawn = [_roughness(seed, 0.3) for seed in range(40)]
    assert max(drawn) < 0.3
    assert min(drawn) < 0.05 and max(drawn) > 0.25  # smooth and rough alike


def test_rough_clay_leaves_the_rng_where_smooth_clay_does() -> None:
    # So the ink that is drawn next is the same on both.
    smooth, rough = np.random.default_rng(5), np.random.default_rng(5)
    clay(SIZE, smooth)
    clay(SIZE, rough, 0.3)
    assert smooth.random() == rough.random()


def test_degraded_line_keeps_its_size_in_colour() -> None:
    clean = _clean()
    degraded = degrade(clean, random.Random(3))
    assert degraded.size == clean.size
    assert degraded.mode == "RGB"


def test_same_rng_state_degrades_the_same_way() -> None:
    clean = _clean()
    first = degrade(clean, random.Random(3))
    assert first.tobytes() == degrade(clean, random.Random(3)).tobytes()
    assert first.tobytes() != degrade(clean, random.Random(4)).tobytes()


def test_ink_stays_darker_than_the_clay() -> None:
    # Faint ink is realistic, so the margin is modest: 40 of 255 grey levels. Over these seeds
    # the smallest gap measured was 52.
    clean = _clean()
    ink = np.asarray(clean) < 64  # where the clean line is solid ink
    paper = np.asarray(clean) > 250  # where it has none
    for seed in range(20):
        grey = np.asarray(degrade(clean, random.Random(seed)).convert("L"), dtype=np.float32)
        assert grey[ink].mean() < grey[paper].mean() - 40, f"seed {seed}"


def test_stone_is_close_to_grey() -> None:
    surface = stone(SIZE, np.random.default_rng(0))
    means = [float(surface[:, :, channel].mean()) for channel in range(3)]
    assert max(means) - min(means) < 0.06


def _groove() -> Image.Image:
    """A clean image with one vertical stroke, columns 25 to 34, on a flat 60-pixel square."""
    clean = Image.new("L", (60, 60), 255)
    clean.paste(0, (25, 10, 35, 50))
    return clean


def _walls(light: tuple[float, float]) -> tuple[float, float]:
    """The brightness of the groove's left and right walls, relative to the flat stone."""
    flat = np.full((60, 60, 3), 0.5, dtype=np.float32)
    carved = carve(flat, _groove(), np.random.default_rng(0), light)[20:40, :, 0] / 0.5
    return float(carved[:, 23:27].mean()), float(carved[:, 33:37].mean())


def test_wall_facing_the_light_is_bright_and_the_other_dark() -> None:
    from_left = (math.pi, math.radians(30))
    left, right = _walls(from_left)
    assert left < 1 < right  # the right wall faces left, towards the light
    from_right = (0.0, math.radians(30))
    left, right = _walls(from_right)
    assert right < 1 < left


def test_flat_stone_keeps_its_colour() -> None:
    flat = np.full((60, 60, 3), 0.5, dtype=np.float32)
    carved = carve(flat, _groove(), np.random.default_rng(0), (1.0, math.radians(40)))
    assert np.allclose(carved[:, :10], 0.5, atol=1e-4)


def test_carved_line_keeps_its_size_and_comes_from_its_seed() -> None:
    clean = _clean()
    first = degrade(clean, random.Random(3), "carving")
    assert first.size == clean.size
    assert first.mode == "RGB"
    assert first.tobytes() == degrade(clean, random.Random(3), "carving").tobytes()
