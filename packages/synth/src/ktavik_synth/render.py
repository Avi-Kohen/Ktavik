"""Render lines of corpus text as images, each with the label that describes it.

A line is a run of consecutive words cut from one verse. It is drawn right to left, one glyph
at a time, so that each glyph can later be moved on its own. Its label is written in the
Phoenician block of Unicode (U+10900 to U+10915), with a space wherever the image shows a
boundary between words.

Run from the repository root to draw the sample image in the README:

    uv run python -m ktavik_synth.render docs/assets/line-sample.png
"""

import argparse
import math
import random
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


def render_line(line: Line, spec: FontSpec, divider: Divider, size: int = 48) -> Image.Image:
    """Draw the line right to left in one font, black on white, in 8-bit greyscale.

    Each glyph is drawn on its own, at a position computed here, on a shared baseline. Leaving
    the order to the text layout engine would leave out the per-glyph jitter that comes next.
    """
    font = ImageFont.truetype(spec.path, size)
    glyphs = [[chr(spec.codepoints[_HEBREW_TO_INDEX[ch]]) for ch in word] for word in line.words]

    tracking = size * _TRACKING
    gap = size * _WORD_GAP
    margin = size / 2
    words_width = sum(
        sum(font.getlength(glyph) for glyph in word) + tracking * (len(word) - 1) for word in glyphs
    )
    width = math.ceil(words_width + gap * (len(glyphs) - 1) + 2 * margin)
    height = round(size * 1.6)
    baseline = round(size * 1.15)

    image = Image.new("L", (width, height), 255)
    draw = ImageDraw.Draw(image)
    x = width - margin  # the pen starts at the right edge and moves left
    for index, word in enumerate(glyphs):
        if index > 0:
            x -= gap / 2
            _draw_divider(draw, divider, x, baseline, size)
            x -= gap / 2
        for position, glyph in enumerate(word):
            if position > 0:
                x -= tracking
            x -= font.getlength(glyph)
            draw.text((x, baseline), glyph, font=font, fill=0, anchor="ls")
    return image


def _draw_divider(
    draw: ImageDraw.ImageDraw, divider: Divider, x: float, baseline: int, size: int
) -> None:
    if divider == "dot":
        r = max(1.5, size * 0.05)
        y = baseline - size * 0.35
        draw.ellipse((x - r, y - r, x + r, y + r), fill=0)
    elif divider == "stroke":
        top, bottom = baseline - size * 0.55, baseline - size * 0.1
        draw.line((x, top, x, bottom), fill=0, width=max(1, round(size * 0.06)))
    # "space": the gap itself is the mark.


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
