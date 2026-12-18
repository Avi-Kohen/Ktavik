"""Render lines of corpus text as images, each with the label that describes it.

A line is a run of consecutive words cut from one verse. It is drawn right to left, one glyph
at a time, so that each glyph can be turned, scaled, thickened and moved on its own. Its label
is written in the Phoenician block of Unicode (U+10900 to U+10915), with a space wherever the
image shows a boundary between words.

Run from the repository root to draw the sample image in the README:

    uv run python -m ktavik_synth.render docs/assets/line-sample.png
"""

import argparse
import hashlib
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from PIL import Image, ImageDraw, ImageFont

from ktavik_synth.corpus import Verse, verses
from ktavik_synth.fonts import HEBREW, PHOENICIAN, FontSpec, fonts_in_use

# How many words a line holds, drawn uniformly. One word is a seal or a bulla; eight words are
# about 31 letters, a long line on a monumental inscription. A guess until Phase 2 measures
# real lines, and then a change of two numbers.
MIN_WORDS = 1
MAX_WORDS = 8

# What marks the boundary between two words. One style is drawn per line, uniformly, because a
# scribe keeps one convention through an inscription; the real frequencies are not measured yet.
# Every style leaves the boundary visible, so every label puts a space there.
Divider = Literal["dot", "stroke", "space"]
DIVIDERS: tuple[Divider, ...] = ("dot", "stroke", "space")

# Spacing, as fractions of the font size.
_TRACKING = 0.06  # between two letters of a word
_WORD_GAP = 0.45  # between two words, with the divider in its middle

_HEBREW_TO_INDEX = {chr(cp): index for index, cp in enumerate(HEBREW)}
_TO_PHOENICIAN = {chr(h): chr(p) for h, p in zip(HEBREW, PHOENICIAN, strict=True)}
_TO_HEBREW = {p: h for h, p in _TO_PHOENICIAN.items()}


@dataclass(frozen=True)
class Line:
    """A run of consecutive words from one verse, in the 22 letters of the Hebrew block."""

    verse_id: str
    words: tuple[str, ...]

    def __post_init__(self) -> None:
        # A final form or a vowel point would fail later, deep in the drawing, as a KeyError.
        for word in self.words:
            if not word or any(ch not in _HEBREW_TO_INDEX for ch in word):
                raise ValueError(f"{self.verse_id}: {word!r} is not a word in the 22 letters")

    @property
    def label(self) -> str:
        """What the image shows, in Phoenician letters, a space between words."""
        return " ".join("".join(_TO_PHOENICIAN[ch] for ch in word) for word in self.words)


def to_hebrew(label: str) -> str:
    """A label in square Hebrew letters, for people to read. Most editors show U+109xx as boxes."""
    return "".join(_TO_HEBREW.get(ch, ch) for ch in label)


def sample_line(
    verse: Verse, rng: random.Random, min_words: int = MIN_WORDS, max_words: int = MAX_WORDS
) -> Line:
    """Cut a run of consecutive words from the verse; its length is drawn from the range.

    A verse shorter than max_words caps the range at its own length.
    """
    words = verse.text.split(" ")
    count = rng.randint(min(min_words, len(words)), min(max_words, len(words)))
    start = rng.randint(0, len(words) - count)
    return Line(verse_id=verse.id, words=tuple(words[start : start + count]))


@dataclass(frozen=True)
class Jitter:
    """How far each glyph may stray from a clean line. Every amount is drawn uniformly.

    Sizes are fractions of the font size. The defaults are a guess, like the line lengths,
    until Phase 2 measures real inscriptions.
    """

    rotation: float = 4.0  # degrees, either way
    scale: float = 0.10  # a glyph is drawn at 90% to 110% of the size
    # Extra stroke width, drawn once per line: one tool cuts or writes a whole inscription.
    stroke: float = 0.04
    # The baseline wanders like a hand: a random walk along the line that stays within
    # baseline_drift, plus a small independent offset for each glyph.
    baseline_drift: float = 0.04
    baseline_noise: float = 0.01


NO_JITTER = Jitter(rotation=0, scale=0, stroke=0, baseline_drift=0, baseline_noise=0)
DEFAULT_JITTER = Jitter()


@dataclass(frozen=True)
class PlacedGlyph:
    """Where one glyph landed: its own mask, 255 where it has ink, and the mask's top-left."""

    corner: tuple[int, int]
    mask: Image.Image


@dataclass(frozen=True)
class RenderedLine:
    """A drawn line, and each of its glyphs in label order (spaces have none)."""

    image: Image.Image
    glyphs: tuple[PlacedGlyph, ...]


def render_line(
    line: Line,
    spec: FontSpec,
    divider: Divider,
    jitter: Jitter = NO_JITTER,
    rng: random.Random | None = None,
    size: int = 48,
) -> Image.Image:
    """Draw the line right to left in one font, black on white, in 8-bit greyscale.

    Each glyph is drawn on its own, at a position computed here, so that it can be turned,
    scaled, thickened and moved off the baseline without touching its neighbours. Any jitter
    needs the caller's RNG: the same RNG state always draws the same image.
    """
    return render_glyphs(line, spec, divider, jitter, rng, size).image


def render_glyphs(
    line: Line,
    spec: FontSpec,
    divider: Divider,
    jitter: Jitter = NO_JITTER,
    rng: random.Random | None = None,
    size: int = 48,
) -> RenderedLine:
    """render_line(), keeping where each glyph landed, so that damage can be measured per glyph."""
    if jitter != NO_JITTER and rng is None:
        raise ValueError("jitter needs an rng, so that the image can be drawn again")
    rng = rng or random.Random(0)  # draws nothing when there is no jitter

    words = [[chr(spec.codepoints[_HEBREW_TO_INDEX[ch]]) for ch in word] for word in line.words]
    count = sum(len(word) for word in words)
    scales = [1 + rng.uniform(-jitter.scale, jitter.scale) for _ in range(count)]
    angles = [rng.uniform(-jitter.rotation, jitter.rotation) for _ in range(count)]
    stroke = round(rng.uniform(0, jitter.stroke) * size)
    shifts = _baseline_offsets(count, jitter, rng)
    fonts = _FontCache(spec)

    tracking = size * _TRACKING
    gap = size * _WORD_GAP
    margin = size / 2
    advances = []
    glyph_index = 0
    for word in words:
        for glyph in word:
            advances.append(fonts.get(round(size * scales[glyph_index])).getlength(glyph))
            glyph_index += 1
    width = math.ceil(
        sum(advances) + tracking * (count - len(words)) + gap * (len(words) - 1) + 2 * margin
    )
    # Room above and below for the largest drift, offset and scale-up the jitter allows.
    headroom = size * (jitter.baseline_drift + jitter.baseline_noise + jitter.scale)
    height = round(size * 1.6 + 2 * headroom)
    baseline = round(size * 1.15 + headroom)

    image = Image.new("L", (width, height), 255)
    draw = ImageDraw.Draw(image)
    placed: list[PlacedGlyph] = []
    x = width - margin  # the pen starts at the right edge and moves left
    glyph_index = 0
    for index, word in enumerate(words):
        if index > 0:
            x -= gap / 2
            # The divider follows the baseline where the previous glyph left it.
            divider_baseline = baseline + shifts[glyph_index - 1] * size
            _draw_divider(draw, divider, x, divider_baseline, size, stroke)
            x -= gap / 2
        for position, glyph in enumerate(word):
            if position > 0:
                x -= tracking
            x -= advances[glyph_index]
            font = fonts.get(round(size * scales[glyph_index]))
            origin = (x, baseline + shifts[glyph_index] * size)
            placed.append(_draw_glyph(image, font, glyph, origin, angles[glyph_index], stroke))
            glyph_index += 1
    return RenderedLine(image, tuple(placed))


def _baseline_offsets(count: int, jitter: Jitter, rng: random.Random) -> list[float]:
    """One baseline offset per glyph, as a fraction of the size: a bounded walk plus noise."""
    step = jitter.baseline_drift / 4
    drift = 0.0
    offsets = []
    for _ in range(count):
        drift += rng.uniform(-step, step)
        drift = max(-jitter.baseline_drift, min(jitter.baseline_drift, drift))
        offsets.append(drift + rng.uniform(-jitter.baseline_noise, jitter.baseline_noise))
    return offsets


class _FontCache:
    """Opening a font file for every glyph is slow; the sizes in one line repeat."""

    def __init__(self, spec: FontSpec) -> None:
        self._spec = spec
        self._fonts: dict[int, ImageFont.FreeTypeFont] = {}

    def get(self, size: int) -> ImageFont.FreeTypeFont:
        if size not in self._fonts:
            self._fonts[size] = self._spec.open(size)
        return self._fonts[size]


def _draw_glyph(
    image: Image.Image,
    font: ImageFont.FreeTypeFont,
    glyph: str,
    origin: tuple[float, float],
    angle: float,
    stroke: int,
) -> PlacedGlyph:
    """Draw one glyph with its left end on the baseline at origin, turned about its centre."""
    left, top, right, bottom = font.getbbox(glyph, anchor="ls", stroke_width=stroke)
    pad = 2
    box = (math.ceil(right - left) + 2 * pad, math.ceil(bottom - top) + 2 * pad)
    mask = Image.new("L", box, 0)
    ImageDraw.Draw(mask).text(
        (pad - left, pad - top), glyph, font=font, fill=255, anchor="ls", stroke_width=stroke
    )
    if angle:
        mask = mask.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)
    # Where the centre of the glyph's box falls on the line; rotation keeps the centre in place.
    centre_x = origin[0] + (left + right) / 2
    centre_y = origin[1] + (top + bottom) / 2
    corner = (round(centre_x - mask.width / 2), round(centre_y - mask.height / 2))
    image.paste(0, (*corner, corner[0] + mask.width, corner[1] + mask.height), mask)
    return PlacedGlyph(corner, mask)


def _draw_divider(
    draw: ImageDraw.ImageDraw, divider: Divider, x: float, baseline: float, size: int, stroke: int
) -> None:
    """Draw the mark between two words, as thick as the line's own strokes."""
    if divider == "dot":
        r = max(1.5, size * 0.05) + stroke / 2
        y = baseline - size * 0.35
        draw.ellipse((x - r, y - r, x + r, y + r), fill=0)
    elif divider == "stroke":
        top, bottom = baseline - size * 0.55, baseline - size * 0.1
        draw.line((x, top, x, bottom), fill=0, width=max(1, round(size * 0.06)) + stroke)
    # "space": the gap itself is the mark.


def image_seed(run_seed: int, index: int) -> int:
    """The seed of one image, from the run's seed and the image's index and nothing else.

    Hashed rather than added: with run_seed + index, image 1 of run 0 and image 0 of run 1
    would be the same image.
    """
    digest = hashlib.sha256(f"{run_seed}:{index}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


@dataclass(frozen=True)
class Sample:
    """One training example: the image, its label, and everything needed to draw it again."""

    image: Image.Image
    label: str
    verse_id: str
    font_id: str
    divider: Divider
    seed: int


def make_sample(
    run_seed: int,
    index: int,
    texts: Sequence[Verse],
    specs: Sequence[FontSpec],
    jitter: Jitter = DEFAULT_JITTER,
) -> Sample:
    """Draw image number index of a run. It depends on no other image of the run.

    Every random choice comes from one RNG seeded for this image, in a fixed order: the verse,
    the font, the divider, the words, then the jitter. Changing that order changes every image.
    """
    seed = image_seed(run_seed, index)
    rng = random.Random(seed)
    verse = texts[rng.randrange(len(texts))]
    spec = specs[rng.randrange(len(specs))]
    divider = rng.choice(DIVIDERS)
    line = sample_line(verse, rng)
    image = render_line(line, spec, divider, jitter, rng)
    return Sample(image, line.label, verse.id, spec.id, divider, seed)


SAMPLE_VERSE = "numbers 6:24"  # The priestly blessing, the text of the Ketef Hinnom amulets
SAMPLE_LABEL_WIDTH = 220


def render_sample(specs: list[FontSpec], verse: Verse) -> Image.Image:
    """The whole verse in every font, one row each, the divider styles in turn."""
    line = Line(verse_id=verse.id, words=tuple(verse.text.split(" ")))
    rows = [
        (spec, render_line(line, spec, DIVIDERS[index % len(DIVIDERS)]))
        for index, spec in enumerate(specs)
    ]
    width = SAMPLE_LABEL_WIDTH + max(row.width for _, row in rows)
    height = sum(row.height for _, row in rows)
    sheet = Image.new("L", (width, height), 255)
    draw = ImageDraw.Draw(sheet)
    name_font = ImageFont.load_default(size=16)

    top = 0
    for index, (spec, row) in enumerate(rows):
        sheet.paste(row, (width - row.width, top))
        divider = DIVIDERS[index % len(DIVIDERS)]
        label = f"{spec.id} · {divider}"
        draw.text((12, top + row.height / 2), label, font=name_font, fill=0, anchor="lm")
        top += row.height
        draw.line([(0, top - 1), (width, top - 1)], fill=220)
    return sheet


def main() -> None:
    parser = argparse.ArgumentParser(description="Render the sample of corpus lines.")
    parser.add_argument("output", type=Path, help="where to write the PNG")
    args = parser.parse_args()
    verse = next(v for v in verses() if v.id == SAMPLE_VERSE)
    core = [spec for spec in fonts_in_use() if spec.group == "core"]
    render_sample(core, verse).save(args.output)


if __name__ == "__main__":
    main()
