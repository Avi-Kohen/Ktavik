"""Letters cut from photographs of a real inscription, each beside a clean copy of itself.

    uv run python -m ktavik_synth.photographs data/runs/arad-16-001

A low score on a photograph could mean the hand, the damage or the light. photographs.toml lists
inscriptions whose researchers published a drawing at the scale of their photographs, so every
letter can be cut out more than once: from the drawing, where it is whole and clean, and from each
photograph. The hand is the same, so whatever a photograph costs beyond the drawing is damage and
light.

The drawing's letters are written in our ink on our clay, as in ktavik_synth.ostraca. A photograph's
are cut out as they are. The crops become a run like those of ktavik_synth.glyphs, all of it in the
test split, with the name of the view where the font would be. A letter keeps its number in every
view, so its readings can be set side by side.
"""

import argparse
import hashlib
import json
import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from ktavik_synth.degrade import clay, ink_on, to_picture
from ktavik_synth.figure import publishable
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
from ktavik_synth.ostraca import CANVAS

MANIFEST = Path(__file__).resolve().parent / "photographs.toml"
VIEWS = ("drawing", "infrared", "colour")  # from the cleanest to the hardest


class PhotographError(Exception):
    """An inscription, or its manifest entry, is not what the test can trust."""


@dataclass(frozen=True)
class Letter:
    """One letter of an inscription: its class, its line, and its box in each view."""

    letter: str
    line: int
    boxes: dict[str, Box]


@dataclass(frozen=True)
class Inscription:
    """One [[inscription]] entry of the manifest, with its pictures and its letters."""

    id: str
    views: dict[str, Image.Image]
    letters: list[Letter]


def load_inscriptions(path: Path = MANIFEST) -> list[Inscription]:
    """Read every inscription, refusing files that are not the ones the manifest names."""
    with path.open("rb") as f:
        entries = tomllib.load(f)["inscription"]
    inscriptions = []
    for entry in entries:
        name, folder = entry["id"], path.parent / "photographs" / entry["id"]
        if not publishable(entry["license"]):
            raise PhotographError(f"{name}: {entry['license']!r} is not a publishable licence")
        contents = {"letters": (folder / "letters.jsonl").read_bytes()}
        views = {}
        for view in VIEWS:
            with Image.open(folder / f"{view}.png") as picture:
                views[view] = picture.convert("RGB")
            contents[view] = views[view].tobytes()  # what the picture shows, not how it is packed
        for part, content in contents.items():
            if hashlib.sha256(content).hexdigest() != entry["sha256"][part]:
                raise PhotographError(f"{name}: the {part} does not match the manifest")
        letters = read_letters(folder / "letters.jsonl")
        if len(letters) != entry["letters"]:
            raise PhotographError(f"{name}: {len(letters)} letters, not {entry['letters']}")
        inscriptions.append(Inscription(name, views, letters))
    return inscriptions


def read_letters(path: Path) -> list[Letter]:
    letters = []
    for text in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(text)
        if row["letter"] not in LETTERS:
            raise PhotographError(f"{path}: {row['letter']!r} is not a letter")
        # The drawing lies exactly on the infrared photograph, so one box serves both.
        left, top, right, bottom = row["box"]
        box = (left, top, right, bottom)
        left, top, right, bottom = row["colour_box"]
        boxes = {"drawing": box, "infrared": box, "colour": (left, top, right, bottom)}
        letters.append(Letter(row["letter"], row["line"], boxes))
    return letters


def write_drawn(drawing: Image.Image, box: Box, rng: np.random.Generator) -> Image.Image:
    """A letter of the drawing in our ink on our clay, neighbours and all, as a 64x64 crop.

    What stands around the letter in the photograph stands around it here too: were the
    neighbours left out, the photograph would be charged for them.
    """
    left, top, right, bottom = box
    side = max(CANVAS, round(max(right - left, bottom - top) * (1 + 2 * CROP_PAD)))
    x0, y0 = (left + right - side) // 2, (top + bottom - side) // 2
    # Red marks what these researchers read anew and black what was read before: all of it is ink.
    strokes = Image.fromarray(np.asarray(drawing).min(axis=2))
    canvas = Image.new("L", (side, side), 255)
    canvas.paste(strokes, (-x0, -y0))
    written = ink_on(clay(canvas.size, rng), canvas, rng)
    return crop_glyph(to_picture(written), (left - x0, top - y0, right - x0, bottom - y0))


def cut_photographs(out: Path, seed: int = 0, manifest: Path = MANIFEST) -> Path:
    """Write every letter of every inscription, in every view, into its own new run folder."""
    inscriptions = load_inscriptions(manifest)
    new_run_dir(out.parent, out.name)
    rows = []
    for inscription in inscriptions:
        for view in VIEWS:
            for number, letter in enumerate(inscription.letters):
                picture, box = inscription.views[view], letter.boxes[view]
                if view == "drawing":
                    digest = hashlib.sha256(f"{seed}:{inscription.id}:{number}".encode()).digest()
                    rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
                    crop = write_drawn(picture, box, rng)
                else:
                    crop = crop_glyph(picture, box)
                file = f"images/{inscription.id}-{view}-{number:03d}.png"
                crop.save(out / file)
                row = {"file": file, "letter": letter.letter, "text": inscription.id}
                place = {"line": letter.line, "number": number, "photographed": view != "drawing"}
                rows.append(row | place | {"split": "test", "font": view, "technique": "ink"})
    write_jsonl(out / "labels.jsonl", rows)

    record = {
        "config": {"name": out.name, "seed": seed},
        **code_version(),
        "manifests": {"photographs.toml": hashlib.sha256(manifest.read_bytes()).hexdigest()},
        "crop": {"size": CROP_SIZE, "pad": CROP_PAD},
        "crops": count_crops(rows),
    }
    (out / "run.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Cut letters out of photographs and drawings.")
    parser.add_argument("out", type=Path, help="the run folder to make")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    out = cut_photographs(args.out, args.seed)
    print(crop_table(json.loads((out / "run.json").read_text(encoding="utf-8"))["crops"]))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
