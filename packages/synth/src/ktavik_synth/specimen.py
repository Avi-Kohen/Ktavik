"""Render a specimen sheet of the fonts in use: one row per font, alef to tav, right to left.

Run from the repository root:

    uv run python -m ktavik_synth.specimen docs/assets/font-specimen.png
"""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from ktavik_synth.fonts import FontSpec, fonts_in_use

LETTER_NAMES = (
    "alef", "bet", "gimel", "dalet", "he", "vav", "zayin", "het", "tet", "yod", "kaf",
    "lamed", "mem", "nun", "samekh", "ayin", "pe", "tsadi", "qof", "resh", "shin", "tav",
)  # fmt: skip

CELL = 64
GLYPH_SIZE = 44
LABEL_WIDTH = 320
HEADER = 28


def _column_centre(width: int, index: int) -> float:
    """Paleo-Hebrew runs right to left, so alef takes the rightmost column."""
    return width - CELL * index - CELL / 2


def render_specimen(specs: list[FontSpec]) -> Image.Image:
    """Draw every font in specs as one row of 22 letters, each in its own cell."""
    width = LABEL_WIDTH + CELL * len(LETTER_NAMES)
    height = HEADER + CELL * len(specs)
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    name_font = ImageFont.load_default(size=16)
    small_font = ImageFont.load_default(size=12)

    for index, name in enumerate(LETTER_NAMES):
        centre = (_column_centre(width, index), HEADER / 2)
        draw.text(centre, name, font=small_font, fill="gray", anchor="mm")

    for row, spec in enumerate(specs):
        top = HEADER + row * CELL
        draw.line([(0, top), (width, top)], fill="lightgray")
        draw.text((12, top + 22), spec.id, font=name_font, fill="black", anchor="lm")
        detail = f"{spec.group}: {spec.derived_from or 'not modelled on one inscription'}"
        draw.text((12, top + 44), detail, font=small_font, fill="gray", anchor="lm")

        # Each letter is drawn on its own, at a position we choose. Drawing the row as one
        # string would leave the order to the text layout engine.
        glyph_font = ImageFont.truetype(spec.path, GLYPH_SIZE)
        for index, codepoint in enumerate(spec.codepoints):
            centre = (_column_centre(width, index), top + CELL / 2)
            draw.text(centre, chr(codepoint), font=glyph_font, fill="black", anchor="mm")

    return image


def main() -> None:
    parser = argparse.ArgumentParser(description="Render the font specimen sheet.")
    parser.add_argument("output", type=Path, help="where to write the PNG")
    args = parser.parse_args()
    render_specimen(fonts_in_use()).save(args.output)


if __name__ == "__main__":
    main()
