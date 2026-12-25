"""Letters the classifier knows, on the bare parts of real sherds: a test of the surface alone.

    uv run python -m ktavik_synth.sherds data/runs/sherds-001

On the first real photographs the classifier read almost nothing, and most of the fault in infrared
was the sherd's: a real surface is several times rougher than the clay it was trained on (ADR-0014).
Before the generator learns to draw rough clay, this is how we will know that it helped.

Every letter of every font that the network trains on is written on several surfaces: our clay
first, and then each real sherd of sherds.toml, on a patch that nobody wrote on. The letters are the
same and so is the ink. The surface is then the only thing that changes, and whatever a sherd costs
beyond our clay is the price of its roughness.

The crops become a run like those of ktavik_synth.photographs, with the name of the surface where
the font would be, and ktavik_models.price reads it the same way. Unlike those, these sherds are
there to steer the work: a development set, not a test (ADR-0015).
"""

import argparse
import hashlib
import json
import tomllib
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from ktavik_synth.degrade import clay, to_picture
from ktavik_synth.figure import publishable
from ktavik_synth.fonts import fonts_in_use
from ktavik_synth.generate import code_version, new_run_dir, write_jsonl
from ktavik_synth.glyphs import (
    CROP_PAD,
    CROP_SIZE,
    LETTERS,
    count_crops,
    crop_table,
)
from ktavik_synth.ostraca import CANVAS, LETTER_LENGTH, on_canvas
from ktavik_synth.render import Line, render_line, to_hebrew

MANIFEST = Path(__file__).resolve().parent / "sherds.toml"
OURS = "clay"  # the surface that the network trains on, and that the sherds are set beside

PATCH = round(LETTER_LENGTH * (1 + 2 * CROP_PAD))  # the side of a letter's crop, as in crop_glyph
DARKER = 0.5  # how much darker than the surface the ink is; the generator's is 0.47 (ADR-0014)
BLEED = 0.6  # how far the ink's edge soaks into the clay, in pixels; the generator's is 0.3 to 1


class SherdError(Exception):
    """A sherd, or its manifest entry, is not what the measure can trust."""


def load_sherds(path: Path = MANIFEST) -> dict[str, Image.Image]:
    """Read every sherd's bare part, refusing files that are not the ones the manifest names."""
    with path.open("rb") as f:
        entries = tomllib.load(f)["sherd"]
    sherds = {}
    for entry in entries:
        name = entry["id"]
        if not publishable(entry["license"]):
            raise SherdError(f"{name}: {entry['license']!r} is not a publishable licence")
        with Image.open(path.parent / "sherds" / f"{name}.png") as picture:
            sherds[name] = picture.convert("RGB")
        if hashlib.sha256(sherds[name].tobytes()).hexdigest() != entry["sha256"]:
            raise SherdError(f"{name}: the picture does not match the manifest")
        if min(sherds[name].size) < PATCH:
            raise SherdError(f"{name}: no room for a patch of {PATCH} pixels")
    return sherds


def known_letters() -> list[tuple[str, str, Image.Image]]:
    """Every letter of every core font: its class, its font, and its strokes, black on white.

    The strokes are PATCH pixels square, with the letter in the middle at the generator's size.
    """
    margin = (CANVAS - PATCH) // 2
    window = (margin, margin, margin + PATCH, margin + PATCH)
    letters = []
    for spec in fonts_in_use():
        if spec.group != "core":  # the experiment fonts are not in the network's training
            continue
        for letter in LETTERS:
            line = Line(f"{spec.id}:{letter}", (to_hebrew(letter),))
            canvas, _ = on_canvas(render_line(line, spec, "space", size=CANVAS))
            letters.append((letter, spec.id, canvas.crop(window)))
    return letters


def bare_patch(sherd: Image.Image | None, rng: np.random.Generator) -> Image.Image:
    """A PATCH-pixel square from anywhere on the sherd, or of our clay where sherd is None."""
    if sherd is None:
        # Drawn at the height of a line and cut from it, so that its grain is as coarse as there.
        sherd = to_picture(clay((CANVAS, CANVAS), rng))
    left = int(rng.integers(0, sherd.width - PATCH + 1))
    top = int(rng.integers(0, sherd.height - PATCH + 1))
    return sherd.crop((left, top, left + PATCH, top + PATCH))


def ink_into(patch: Image.Image, strokes: Image.Image) -> Image.Image:
    """The letter as ink that soaked into the patch, with the patch showing through it.

    The contract, which tests/test_sherds.py checks:

    - patch is an RGB picture of a surface. strokes is a greyscale picture of the same size, black
      where the letter is and white elsewhere. The result is an RGB picture of that size.
    - The ink's edge is soft: strokes is blurred by BLEED pixels before anything else, with
      ImageFilter.GaussianBlur.
    - Where there is no ink, the patch is left as it was.
    - In the middle of a stroke, every pixel is the patch's own, DARKER darker: with DARKER at 0.5
      it keeps half its brightness. So the grain of the sherd goes on under the letter, as it does
      in a photograph, and is not covered by one flat colour.
    - In between, at the edges, it is darkened in proportion to the ink there.
    """
    soft = strokes.filter(ImageFilter.GaussianBlur(radius=BLEED))
    page = np.asarray(soft, dtype=np.float32) / 255  # 1 on white paper, 0 on a black stroke
    surface = np.asarray(patch, dtype=np.float32) / 255
    ink = 1 - page  # the mask: 1 where the ink is, 0 where there is none
    written = surface * (1 - DARKER * ink[:, :, np.newaxis])
    return to_picture(written.astype(np.float32))


def write_on_sherds(out: Path, seed: int = 0, manifest: Path = MANIFEST) -> Path:
    """Write every known letter on every surface, into its own new run folder."""
    surfaces: dict[str, Image.Image | None] = {OURS: None, **load_sherds(manifest)}
    letters = known_letters()
    new_run_dir(out.parent, out.name)
    rows = []
    for surface, sherd in surfaces.items():
        for number, (letter, font, strokes) in enumerate(letters):
            # A seed for each crop, not one stream for all: adding a sherd changes no other crop.
            digest = hashlib.sha256(f"{seed}:{surface}:{number}".encode()).digest()
            rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
            written = ink_into(bare_patch(sherd, rng), strokes)
            file = f"images/{surface}-{number:03d}.png"
            written.resize((CROP_SIZE, CROP_SIZE), Image.Resampling.BILINEAR).save(out / file)
            row = {"file": file, "letter": letter, "text": font, "number": number}
            place = {"photographed": sherd is not None, "split": "test", "font": surface}
            rows.append(row | place | {"technique": "ink"})
    write_jsonl(out / "labels.jsonl", rows)

    record = {
        "config": {"name": out.name, "seed": seed},
        **code_version(),
        "manifests": {"sherds.toml": hashlib.sha256(manifest.read_bytes()).hexdigest()},
        "crop": {"size": CROP_SIZE, "pad": CROP_PAD, "letter_length": LETTER_LENGTH},
        "ink": {"darker": DARKER, "bleed": BLEED},
        "crops": count_crops(rows),
    }
    (out / "run.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Write known letters on real sherds.")
    parser.add_argument("out", type=Path, help="the run folder to make")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    out = write_on_sherds(args.out, args.seed)
    print(crop_table(json.loads((out / "run.json").read_text(encoding="utf-8"))["crops"]))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
