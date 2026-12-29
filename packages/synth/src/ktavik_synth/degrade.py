"""Turn a clean rendered line into something closer to a photograph of an inscription.

Two writing techniques, each on its own surface:

- ink on clay, the way the ostraca of Lachish, Arad and Samaria were written;
- letters carved into stone, as in the Siloam inscription and the Gezer calendar, seen only
  through the light and shadow in their grooves.

Surfaces are procedural, generated from the image's own seed, so they need no licence and are
drawn again exactly from that seed. Photographed surfaces can join later as further Surface
functions, once their licences are checked.

Damage comes on top: pieces of the surface lost, ink or grooves faded in patches, and cracks.
A letter that damage has left with too little of itself is written "?" in the label, the way
an epigrapher brackets a lost letter, so that the model learns to mark a gap rather than to
fill it in from the only text it knows, which is the Bible.

Every random number comes from the caller's RNG. It hands numpy one 64-bit seed, drawn after
everything the renderer drew, so the image keeps depending on its own seed and nothing else.

Run from the repository root to draw the sample images in the README:

    uv run python -m ktavik_synth.degrade docs/assets/ostracon-sample.png
    uv run python -m ktavik_synth.degrade --technique carving docs/assets/carved-sample.png
"""

import argparse
import math
import random
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt
from PIL import Image, ImageDraw, ImageFilter

from ktavik_synth.corpus import verses
from ktavik_synth.fonts import FontSpec, fonts_in_use
from ktavik_synth.render import (
    DEFAULT_JITTER,
    Divider,
    Jitter,
    Line,
    PlacedGlyph,
    render_glyphs,
    render_line,
)

# Images in this module are float32 arrays in [0, 1]: (height, width) for a single channel,
# (height, width, 3) for colour. Values outside [0, 1] are clipped only at the very end.
Grey = npt.NDArray[np.float32]
Colour = npt.NDArray[np.float32]

# A surface takes an image size (width, height) and an RNG, and returns a colour image.
Surface = Callable[[tuple[int, int], np.random.Generator], Colour]

Technique = Literal["ink", "carving"]
TECHNIQUES: tuple[Technique, ...] = ("ink", "carving")

# The label's mark for a letter that damage has made unreadable.
UNREADABLE = "?"
# The share of a glyph's ink that must survive for it to count as readable. Set by looking at
# letters cut down from one side: at 30% none could be told apart, at 50% about half could, at
# 70% nearly all. Phase 2's real images can move it.
READABLE = 0.5

# The grain of a real sherd has lumps of several sizes. These are their widths, in pixels, all
# equally strong: that comes out between the three sherds of sherds.toml (ADR-0016).
LUMPS = (1, 2, 4, 8)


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


def to_picture(colour: Colour) -> Image.Image:
    """Colours from 0 to 1 as an 8-bit RGB image."""
    return Image.fromarray(np.round(np.clip(colour, 0, 1) * 255).astype(np.uint8))


def grain(size: tuple[int, int], rng: np.random.Generator, strength: float) -> Grey:
    """A rough surface, as a number for each pixel to multiply its brightness by.

    The contract, which tests/test_degrade.py checks:

    - The result is a float32 array of (height, width). size is (width, height).
    - It is a sum of layers, one for each width in LUMPS. A layer starts as a small grid of random
      numbers from rng.standard_normal, one for each lump-by-lump square of the image, rounded up.
      The grid is then stretched to the image's size with Image.Resampling.BICUBIC, as in
      fractal_noise.
    - The sum is then set to a mean of 0 and a standard deviation of 1, whatever the layers gave.
    - What comes back is 1 plus strength times that. So a surface keeps its average brightness, and
      strength is how far a pixel typically strays from it: 0.3 is 30%.
    """
    width, height = size
    total = np.zeros((height, width), dtype=np.float32)
    for lump in LUMPS:
        rows, columns = math.ceil(height / lump), math.ceil(width / lump)
        grid = rng.standard_normal((rows, columns), dtype=np.float32)
        layer = Image.fromarray(grid).resize((width, height), Image.Resampling.BICUBIC)
        total += np.asarray(layer, dtype=np.float32)
    total = (total - total.mean()) / total.std()
    return (1 + strength * total).astype(np.float32)


def clay(size: tuple[int, int], rng: np.random.Generator, roughest: float = 0.0) -> Colour:
    """A fired-clay surface: a warm base colour, uneven firing, a faint texture and grit.

    Each surface is as rough as chance makes it, from smooth up to roughest: the strength of its
    grain is drawn once, evenly between 0 and roughest. At 0 the clay is the smooth one that every
    run before glyphs-003 was drawn on, and that our letters are measured on.
    """
    width, height = size
    base = np.array(
        [rng.uniform(0.62, 0.78), rng.uniform(0.42, 0.56), rng.uniform(0.28, 0.40)],
        dtype=np.float32,
    )
    firing = fractal_noise(size, rng, octaves=3, cells=2)  # broad lighter and darker patches
    texture = fractal_noise(size, rng, octaves=2, cells=24)  # faint and soft
    shade = 0.85 + 0.25 * firing + 0.08 * (texture - 0.5)
    surface = base[np.newaxis, np.newaxis, :] * shade[:, :, np.newaxis]

    # Grit: a few light and dark specks, one pixel each, as temper shows on a broken sherd.
    specks = rng.random((height, width), dtype=np.float32)
    surface[specks > 0.997] *= 1.25
    surface[specks < 0.003] *= 0.6

    if roughest > 0:
        # The grain has an RNG of its own, which leaves the caller's where it was. So the colour,
        # the ink and the damage are those of the same image on smooth clay: only the grain is new.
        own = rng.spawn(1)[0]
        strength = own.uniform(0, roughest)
        surface *= grain(size, own, strength)[:, :, np.newaxis]
    return surface.astype(np.float32)


def ink_on(
    surface: Colour, clean: Image.Image, rng: np.random.Generator, keep: Grey | None = None
) -> Colour:
    """Lay the clean line on the surface as carbon ink that soaked into a porous sherd.

    The ink is not even: it bleeds a little at its edges, and its density varies in broad
    patches, as a reed pen ran dry and was dipped again.
    """
    bleed = rng.uniform(0.3, 1.0)
    softened = clean.filter(ImageFilter.GaussianBlur(radius=bleed))
    coverage = 1 - np.asarray(softened, dtype=np.float32) / 255  # 1 where the ink is

    density = rng.uniform(0.75, 1.0) * (0.65 + 0.35 * fractal_noise(clean.size, rng, 3, 3))
    if keep is not None:  # what damage left of the ink
        density = density * keep
    alpha = (coverage * density)[:, :, np.newaxis]

    darkness = rng.uniform(0.06, 0.16)
    ink = np.array([darkness, darkness * 0.92, darkness * 0.85], dtype=np.float32)  # warm black
    inked: Colour = (surface * (1 - alpha) + ink * alpha).astype(np.float32)
    return inked


def stone(size: tuple[int, int], rng: np.random.Generator) -> Colour:
    """A limestone surface: a pale grey with a faint tint, broad weathering, and pitting."""
    width, height = size
    grey = rng.uniform(0.55, 0.75)
    tint = rng.uniform(-0.03, 0.03)  # a little warmer or cooler than neutral
    base = np.array([grey + tint, grey, grey - tint], dtype=np.float32)
    weathering = fractal_noise(size, rng, octaves=3, cells=3)
    grain = fractal_noise(size, rng, octaves=2, cells=40)  # finer than clay
    shade = 0.88 + 0.18 * weathering + 0.12 * (grain - 0.5)
    surface = base[np.newaxis, np.newaxis, :] * shade[:, :, np.newaxis]

    pits = rng.random((height, width), dtype=np.float32)
    surface[pits < 0.004] *= 0.7
    return surface.astype(np.float32)


def carve(
    surface: Colour,
    clean: Image.Image,
    rng: np.random.Generator,
    light: tuple[float, float] | None = None,
    keep: Grey | None = None,
) -> Colour:
    """Cut the clean line into the surface as grooves, and light them from one direction.

    The letters become a height map: a groove wherever there is ink, with sloping walls. Each
    pixel is then lit by Lambert's law, its brightness following the angle between the way it
    faces and the way the light comes from. The wall that faces the light brightens, the one
    opposite falls into shadow, and the flat stone keeps its own colour.

    light is (azimuth, elevation) in radians; when None it is drawn from rng. An azimuth of 0
    lights from the right, pi/2 from below, pi from the left and -pi/2 from above. Elevation
    runs from 20 degrees, a raking light that picks out every groove, to 60 degrees, where
    shallow grooves nearly vanish.
    """
    if light is None:
        light = (rng.uniform(-math.pi, math.pi), math.radians(rng.uniform(20, 60)))
    azimuth, elevation = light

    walls = rng.uniform(1.0, 2.0)  # how far a wall slopes, in pixels
    depth = rng.uniform(2.5, 5.0)  # how deep a groove is, in pixels
    grooves = clean.filter(ImageFilter.GaussianBlur(radius=walls))
    cut = 1 - np.asarray(grooves, dtype=np.float32) / 255  # 1 at the bottom of a groove
    if keep is not None:  # worn grooves are shallower; where stone broke away, they are gone
        cut = cut * keep
    height = -depth * cut

    slope_y, slope_x = np.gradient(height)
    to_light = np.array(
        [
            math.cos(elevation) * math.cos(azimuth),
            math.cos(elevation) * math.sin(azimuth),
            math.sin(elevation),
        ],
        dtype=np.float32,
    )
    facing = -slope_x * to_light[0] - slope_y * to_light[1] + to_light[2]
    lit = facing / np.sqrt(slope_x**2 + slope_y**2 + 1)
    relative = np.clip(lit / to_light[2], 0, None)  # flat stone keeps its colour: 1.0

    # Dust and shade settle at the bottom of a groove, whatever the light.
    occlusion = 1 - rng.uniform(0.1, 0.3) * cut
    carved: Colour = (surface * (relative * occlusion)[:, :, np.newaxis]).astype(np.float32)
    return carved


def degrade(clean: Image.Image, rng: random.Random, technique: Technique = "ink") -> Image.Image:
    """The clean greyscale line written with one technique, as an 8-bit RGB image of its size."""
    np_rng = np.random.default_rng(rng.getrandbits(64))
    if technique == "ink":
        finished = ink_on(clay(clean.size, np_rng), clean, np_rng)
    else:
        finished = carve(stone(clean.size, np_rng), clean, np_rng)
    return to_picture(finished)


@dataclass(frozen=True)
class Damage:
    """How much harm an image may come to. Every amount is drawn uniformly up to its limit."""

    loss: float = 0.5  # the chance that pieces of the surface are missing at all
    max_lost: float = 0.15  # the largest share of the image they may cover
    fading: float = 0.6  # ink or grooves may thin by up to this share, in broad patches
    cracks: int = 3  # up to this many cracks across the surface


NO_DAMAGE = Damage(loss=0, max_lost=0, fading=0, cracks=0)
DEFAULT_DAMAGE = Damage()


@dataclass(frozen=True)
class Harm:
    """The damage drawn for one image, as maps the size of the image."""

    lost: Grey  # 1 where the surface broke away, with soft edges
    keep: Grey  # what remains of ink or groove at each pixel: 0 lost, 1 intact
    cracks: Grey  # 1 on a crack


def harm(size: tuple[int, int], rng: np.random.Generator, damage: Damage) -> Harm:
    """Draw the losses, the fading and the cracks of one image."""
    width, height = size
    lost = np.zeros((height, width), dtype=np.float32)
    if rng.random() < damage.loss:
        share = rng.uniform(0.02, max(0.02, damage.max_lost))
        noise = fractal_noise(size, rng, octaves=3, cells=2)
        edge = float(np.quantile(noise, 1 - share))
        lost = np.clip((noise - edge) / 0.03, 0, 1).astype(np.float32)

    thinning = rng.uniform(0, damage.fading)
    fade = 1 - thinning * fractal_noise(size, rng, octaves=3, cells=3)
    keep = ((1 - lost) * fade).astype(np.float32)

    sketch = Image.new("L", size, 0)
    draw = ImageDraw.Draw(sketch)
    for _ in range(int(rng.integers(0, damage.cracks + 1))):
        x, y = float(rng.uniform(0, width)), float(rng.choice([0, height]))
        heading = math.atan2(height / 2 - y, rng.uniform(-width, width) / 4)
        points = [(x, y)]
        for _ in range(int(rng.integers(8, 30))):
            heading += rng.uniform(-0.5, 0.5)  # a crack wanders, but keeps its course
            x, y = x + 4 * math.cos(heading), y + 4 * math.sin(heading)
            points.append((x, y))
        draw.line(points, fill=255, width=int(rng.integers(1, 3)))
    blurred = sketch.filter(ImageFilter.GaussianBlur(0.6))
    cracks = (np.asarray(blurred, dtype=np.float32) / 255).astype(np.float32)
    return Harm(lost=lost, keep=keep, cracks=cracks)


def survival(glyph: PlacedGlyph, keep: Grey) -> float:
    """The share of a glyph's ink that damage left, weighed by how dark each pixel was."""
    left, top = glyph.corner
    ink = np.asarray(glyph.mask, dtype=np.float32) / 255
    height, width = keep.shape
    # A glyph mask can reach past the image edge by its padding; only what is inside counts.
    x0, y0 = max(0, -left), max(0, -top)
    x1, y1 = min(ink.shape[1], width - left), min(ink.shape[0], height - top)
    inside = ink[y0:y1, x0:x1]
    region = keep[top + y0 : top + y1, left + x0 : left + x1]
    total = float(inside.sum())
    return float((inside * region).sum()) / total if total else 1.0


def readable_label(
    line: Line, glyphs: tuple[PlacedGlyph, ...], keep: Grey, threshold: float = READABLE
) -> str:
    """The line's label, with UNREADABLE for every letter that kept less than threshold."""
    return mark_unreadable(line.label, tuple(survival(glyph, keep) for glyph in glyphs), threshold)


def mark_unreadable(label: str, survivals: tuple[float, ...], threshold: float = READABLE) -> str:
    """The label with UNREADABLE for every letter whose survival is below threshold.

    survivals holds one share per letter, in label order; spaces have none.
    """
    left = iter(survivals)
    return "".join(ch if ch == " " or next(left) >= threshold else UNREADABLE for ch in label)


@dataclass(frozen=True)
class Written:
    """A line written with one technique and damaged, with the label that describes it.

    glyphs and survivals hold one entry per letter of the clean label, in label order, spaces
    having none: where each glyph landed, and the share of its ink that damage left. They are
    what a glyph can be cut out of the line with.
    """

    image: Image.Image
    label: str
    glyphs: tuple[PlacedGlyph, ...] = ()
    survivals: tuple[float, ...] = ()


def write_line(
    line: Line,
    spec: FontSpec,
    divider: Divider,
    technique: Technique,
    rng: random.Random,
    jitter: Jitter = DEFAULT_JITTER,
    damage: Damage = DEFAULT_DAMAGE,
    roughest: float = 0.0,
) -> Written:
    """Render, write and damage one line, and label what can still be read of it.

    The random draws go in a fixed order: the renderer's, then one seed for numpy, from which
    come the damage, then the surface, then the writing. roughest is how rough clay may be; see
    clay(). Stone has no such setting.
    """
    rendered = render_glyphs(line, spec, divider, jitter, rng)
    np_rng = np.random.default_rng(rng.getrandbits(64))
    size = rendered.image.size
    hurt = harm(size, np_rng, damage)

    background = clay(size, np_rng, roughest) if technique == "ink" else stone(size, np_rng)
    # A fresh break is a little paler than the weathered face around it; a crack is dark.
    background = background * (1 + 0.12 * hurt.lost)[:, :, np.newaxis]
    background = background * (1 - 0.45 * hurt.cracks)[:, :, np.newaxis]

    if technique == "ink":
        finished = ink_on(background, rendered.image, np_rng, hurt.keep)
    else:
        finished = carve(background, rendered.image, np_rng, keep=hurt.keep)
    image = to_picture(finished)
    # Measured after every random draw, and drawing nothing: the image is the same as before.
    survivals = tuple(survival(glyph, hurt.keep) for glyph in rendered.glyphs)
    label = mark_unreadable(line.label, survivals)
    return Written(image, label, rendered.glyphs, survivals)


SAMPLE_VERSE = "numbers 6:24"  # the priestly blessing, as in the line sample
SAMPLE_FONTS = ("culmus-siloam", "culmus-lachish", "culmus-mesha", "noto-sans-phoenician")


def render_degradation_sample(technique: Technique, seed: int = 0) -> Image.Image:
    """The sample verse in four fonts with one technique, one row each, each from its own seed."""
    verse = next(v for v in verses() if v.id == SAMPLE_VERSE)
    line = Line(verse_id=verse.id, words=tuple(verse.text.split(" ")))
    specs = {spec.id: spec for spec in fonts_in_use()}
    rows = []
    for index, font_id in enumerate(SAMPLE_FONTS):
        rng = random.Random(seed * 100 + index)
        clean = render_line(line, specs[font_id], "dot", DEFAULT_JITTER, rng)
        rows.append(degrade(clean, rng, technique))
    width, height = max(row.width for row in rows), sum(row.height for row in rows)
    sheet = Image.new("RGB", (width, height), "white")
    top = 0
    for row in rows:
        sheet.paste(row, (sheet.width - row.width, top))
        top += row.height
    return sheet


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a sample of degraded lines.")
    parser.add_argument("output", type=Path, help="where to write the PNG")
    parser.add_argument("--technique", choices=TECHNIQUES, default="ink")
    args = parser.parse_args()
    render_degradation_sample(args.technique).save(args.output)


if __name__ == "__main__":
    main()
