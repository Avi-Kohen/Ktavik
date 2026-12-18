"""Turn a clean rendered line into something closer to a photograph of an inscription.

Part 1 of the pipeline: ink on a clay surface, the way the ostraca of Lachish, Arad and
Samaria were written. The surface is procedural, generated from the image's own seed, so it
needs no licence and is drawn again exactly from that seed. Photographed surfaces can join
later as further Surface functions, once their licences are checked.

Every random number comes from the caller's RNG. It hands numpy one 64-bit seed, drawn after
everything the renderer drew, so the image keeps depending on its own seed and nothing else.

Run from the repository root to draw the sample image in the README:

    uv run python -m ktavik_synth.degrade docs/assets/ostracon-sample.png
"""

import argparse
import random
from collections.abc import Callable
from pathlib import Path

import numpy as np
import numpy.typing as npt
from PIL import Image, ImageFilter

from ktavik_synth.corpus import verses
from ktavik_synth.fonts import fonts_in_use
from ktavik_synth.render import DEFAULT_JITTER, Line, render_line

# Images in this module are float32 arrays in [0, 1]: (height, width) for a single channel,
# (height, width, 3) for colour. Values outside [0, 1] are clipped only at the very end.
Grey = npt.NDArray[np.float32]
Colour = npt.NDArray[np.float32]

# A surface takes an image size (width, height) and an RNG, and returns a colour image.
Surface = Callable[[tuple[int, int], np.random.Generator], Colour]


def fractal_noise(
    size: tuple[int, int], rng: np.random.Generator, octaves: int = 4, cells: int = 4
) -> Grey:
    """Smooth noise in [0, 1] with detail at several scales, from coarse to fine.

    Each octave is a grid of random values, twice as fine as the one before and half as
    strong, stretched over the image. Their sum has the blotchy look of fired clay or stone.
    cells is the number of grid rows in the coarsest octave.
    """
    width, height = size
    total = np.zeros((height, width), dtype=np.float32)
    amplitude, weight = 1.0, 0.0
    for octave in range(octaves):
        rows = cells * 2**octave
        columns = max(1, round(rows * width / height))  # square cells on a wide image
        grid = rng.random((rows, columns), dtype=np.float32)
        layer = Image.fromarray(grid).resize((width, height), Image.Resampling.BICUBIC)
        total += amplitude * np.asarray(layer, dtype=np.float32)
        weight += amplitude
        amplitude /= 2
    total /= weight
    spread = float(total.max() - total.min()) or 1.0
    return (total - total.min()) / spread


def clay(size: tuple[int, int], rng: np.random.Generator) -> Colour:
    """A fired-clay surface: a warm base colour, uneven firing, fine grain and grit."""
    width, height = size
    base = np.array(
        [rng.uniform(0.62, 0.78), rng.uniform(0.42, 0.56), rng.uniform(0.28, 0.40)],
        dtype=np.float32,
    )
    firing = fractal_noise(size, rng, octaves=3, cells=2)  # broad lighter and darker patches
    grain = fractal_noise(size, rng, octaves=2, cells=24)  # the texture of the surface
    shade = 0.85 + 0.25 * firing + 0.08 * (grain - 0.5)
    surface = base[np.newaxis, np.newaxis, :] * shade[:, :, np.newaxis]

    # Grit: a few light and dark specks, one pixel each, as temper shows on a broken sherd.
    specks = rng.random((height, width), dtype=np.float32)
    surface[specks > 0.997] *= 1.25
    surface[specks < 0.003] *= 0.6
    return surface.astype(np.float32)


def ink_on(surface: Colour, clean: Image.Image, rng: np.random.Generator) -> Colour:
    """Lay the clean line on the surface as carbon ink that soaked into a porous sherd.

    The ink is not even: it bleeds a little at its edges, and its density varies in broad
    patches, as a reed pen ran dry and was dipped again.
    """
    bleed = rng.uniform(0.3, 1.0)
    softened = clean.filter(ImageFilter.GaussianBlur(radius=bleed))
    coverage = 1 - np.asarray(softened, dtype=np.float32) / 255  # 1 where the ink is

    density = rng.uniform(0.75, 1.0) * (0.65 + 0.35 * fractal_noise(clean.size, rng, 3, 3))
    alpha = (coverage * density)[:, :, np.newaxis]

    darkness = rng.uniform(0.06, 0.16)
    ink = np.array([darkness, darkness * 0.92, darkness * 0.85], dtype=np.float32)  # warm black
    inked: Colour = (surface * (1 - alpha) + ink * alpha).astype(np.float32)
    return inked


def degrade(clean: Image.Image, rng: random.Random, surface: Surface = clay) -> Image.Image:
    """The clean greyscale line as ink on a surface, as an 8-bit RGB image of the same size."""
    np_rng = np.random.default_rng(rng.getrandbits(64))
    background = surface(clean.size, np_rng)
    inked = ink_on(background, clean, np_rng)
    return Image.fromarray(np.round(np.clip(inked, 0, 1) * 255).astype(np.uint8))


SAMPLE_VERSE = "numbers 6:24"  # the priestly blessing, as in the line sample
SAMPLE_FONTS = ("culmus-siloam", "culmus-lachish", "culmus-mesha", "noto-sans-phoenician")


def render_ostraca(seed: int = 0) -> Image.Image:
    """The sample verse on clay in four fonts, one row each, every row from its own seed."""
    verse = next(v for v in verses() if v.id == SAMPLE_VERSE)
    line = Line(verse_id=verse.id, words=tuple(verse.text.split(" ")))
    specs = {spec.id: spec for spec in fonts_in_use()}
    rows = []
    for index, font_id in enumerate(SAMPLE_FONTS):
        rng = random.Random(seed * 100 + index)
        clean = render_line(line, specs[font_id], "dot", DEFAULT_JITTER, rng)
        rows.append(degrade(clean, rng))
    width, height = max(row.width for row in rows), sum(row.height for row in rows)
    sheet = Image.new("RGB", (width, height), "white")
    top = 0
    for row in rows:
        sheet.paste(row, (sheet.width - row.width, top))
        top += row.height
    return sheet


def main() -> None:
    parser = argparse.ArgumentParser(description="Render the sample of lines inked on clay.")
    parser.add_argument("output", type=Path, help="where to write the PNG")
    args = parser.parse_args()
    render_ostraca().save(args.output)


if __name__ == "__main__":
    main()
