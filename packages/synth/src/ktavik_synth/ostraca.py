"""Real letters, written with our ink on our clay: a test of the hand alone.

    uv run python -m ktavik_synth.ostraca data/runs/ostraca-001

The classifier has only ever seen letters that a font drew. The sets in ostraca.toml hold letters
that people wrote on ostraca some 2,600 years ago, traced by researchers in black on white, each
with its name. Shown like that they would test two new things at once, the hand and the white page.
So each letter is first written the way the generator writes a font's: in ink, on clay, cropped the
same. The hand that shaped it is then the only thing the network has not seen.

The crops become a run like those of ktavik_synth.glyphs, all of it in the test split, with the name
of the set where the font would be. No damage is added: a letter with a piece missing would test the
damage, not the hand.
"""

import argparse
import hashlib
import io
import json
import re
import tomllib
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image, ImageOps

from ktavik_synth.degrade import clay, ink_on, to_picture
from ktavik_synth.figure import download
from ktavik_synth.generate import code_version, new_run_dir, write_jsonl
from ktavik_synth.glyphs import (
    CROP_PAD,
    CROP_SIZE,
    LETTERS,
    Box,
    count_crops,
    crop_glyph,
    crop_table,
)

MANIFEST = Path(__file__).resolve().parent / "ostraca.toml"
LETTER_LENGTH = 36  # the longer side of a letter: the median in the lines of glyphs-002
CANVAS = 92  # the height of those lines, so that the clay's grain is as coarse


class OstracaError(Exception):
    """A set of letters, or its manifest entry, is not what the test can trust."""


@dataclass(frozen=True)
class LetterSet:
    """One [[set]] entry of the manifest."""

    id: str
    file_url: str
    sha256: str
    letters: int


@dataclass(frozen=True)
class Shape:
    """One real letter: its class, the text it stands in, and its strokes, black on white."""

    letter: str
    text: str
    picture: Image.Image


def load_manifest(path: Path = MANIFEST) -> list[LetterSet]:
    with path.open("rb") as f:
        entries = tomllib.load(f)["set"]
    return [LetterSet(e["id"], e["file_url"], e["sha256"], e["letters"]) for e in entries]


def read_shapes(letters: LetterSet, fetch: Callable[[str], bytes] = download) -> list[Shape]:
    """Download a set, check that it is the one the manifest names, and read its letters."""
    data = fetch(letters.file_url)
    digest = hashlib.sha256(data).hexdigest()
    if digest != letters.sha256:
        raise OstracaError(f"{letters.id}: checksum {digest} does not match the manifest")

    shapes = []
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for name in sorted(archive.namelist()):
            path = PurePosixPath(name)
            if path.suffix != ".bmp":
                continue
            # .../Text_24/Alphabet/6_Waw/3.bmp: the folder's number is the letter's place in the
            # alphabet, 1 to 22, and so needs no table of spellings.
            number = re.match(r"\d+(?=_)", path.parts[-2])
            if number is None or not 1 <= int(number[0]) <= len(LETTERS):
                raise OstracaError(f"{letters.id}: {name} names no letter")
            with Image.open(io.BytesIO(archive.read(name))) as picture:
                shape = Shape(LETTERS[int(number[0]) - 1], path.parts[-4], picture.convert("L"))
            shapes.append(shape)
    if len(shapes) != letters.letters:
        raise OstracaError(f"{letters.id}: {len(shapes)} letters, not {letters.letters}")
    return shapes


def on_canvas(picture: Image.Image) -> tuple[Image.Image, Box]:
    """The letter at the size of the generator's, in the middle of a white canvas, and its box."""
    ink = ImageOps.invert(picture).getbbox()
    if ink is None:
        raise ValueError("the picture has no ink")
    letter = picture.crop(ink)
    scale = LETTER_LENGTH / max(letter.size)
    width, height = (max(1, round(side * scale)) for side in letter.size)
    left, top = (CANVAS - width) // 2, (CANVAS - height) // 2
    canvas = Image.new("L", (CANVAS, CANVAS), 255)
    canvas.paste(letter.resize((width, height), Image.Resampling.LANCZOS), (left, top))
    return canvas, (left, top, left + width, top + height)


def write_letter(picture: Image.Image, rng: np.random.Generator) -> Image.Image:
    """A real letter as the generator would have written it: a 64x64 crop, ink on clay.

    The contract, which tests/test_ostraca.py checks:

    - on_canvas(picture) gives the canvas, the letter in black on white, and the letter's box.
    - The surface is clay of the canvas's size, drawn with rng.
    - The canvas is written on it with ink_on(surface, canvas, rng), using the same rng after it.
    - to_picture() turns the result into an image, and crop_glyph(image, box) cuts the letter out,
      exactly as a font's letter is cut out of its line.
    """
    canvas, box = on_canvas(picture)
    surface = clay(canvas.size, rng)
    written = ink_on(surface, canvas, rng)
    return crop_glyph(to_picture(written), box)


def cut_ostraca(out: Path, seed: int = 0, fetch: Callable[[str], bytes] = download) -> Path:
    """Write every letter of every set as a crop into its own new run folder."""
    sets = load_manifest()
    shapes = {letters.id: read_shapes(letters, fetch) for letters in sets}
    new_run_dir(out.parent, out.name)
    rows = []
    for set_id, members in shapes.items():
        for index, shape in enumerate(members):
            file = f"images/{set_id}-{index:03d}.png"
            # A seed for each letter, not one stream for all: adding a set changes no other crop.
            digest = hashlib.sha256(f"{seed}:{set_id}:{index}".encode()).digest()
            rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
            write_letter(shape.picture, rng).save(out / file)
            row = {"file": file, "letter": shape.letter, "text": shape.text}
            rows.append(row | {"split": "test", "font": set_id, "technique": "ink"})
    write_jsonl(out / "labels.jsonl", rows)

    record = {
        "config": {"name": out.name, "seed": seed},
        **code_version(),
        "manifests": {"ostraca.toml": hashlib.sha256(MANIFEST.read_bytes()).hexdigest()},
        "crop": {"size": CROP_SIZE, "pad": CROP_PAD, "letter_length": LETTER_LENGTH},
        "crops": count_crops(rows),
    }
    (out / "run.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Write real letters in our ink, on our clay.")
    parser.add_argument("out", type=Path, help="the run folder to make")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    out = cut_ostraca(args.out, args.seed)
    print(crop_table(json.loads((out / "run.json").read_text(encoding="utf-8"))["crops"]))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
