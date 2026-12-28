"""Cut single glyphs out of synthetic lines, to train a classifier of one letter at a time.

The classifier is Phase 2's first model, in the set-up of Deep Aramaic: a crop of one letter in,
one of 22 classes out. Its crops come from the same degraded lines that Phase 1 draws, rather
than from each letter rendered on its own, so that a letter is seen as it is in a line: on the
same surface, under the same damage, and with pieces of its neighbours at the edges of its crop,
as a letter cut from a photograph will have.

A letter that damage made unreadable, a "?" in the line's label, is skipped: it has no class to
learn. Skipped letters are counted, not hidden.

    uv run python -m ktavik_synth.glyphs configs/glyphs-001.toml

writes, under data/runs/<name>/,

- images/<line:06d>-<glyph:02d>.png, one per readable letter;
- labels.jsonl, one JSON object per crop: its file, letter, line, glyph, verse, split, font,
  technique, survival and the line's seed;
- run.json, the provenance of generate.py, plus the crop settings, the crops of each letter in
  each split, and the number of letters skipped.

The split of a crop is the split of its verse (ADR-0006), so no verse gives crops to both sides.
Classes are not balanced here, only counted: balancing belongs to the training sampler.
"""

import argparse
import json
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ktavik_synth.degrade import READABLE
from ktavik_synth.fonts import PHOENICIAN
from ktavik_synth.generate import (
    RUNS_DIR,
    RunConfig,
    draw_in_parallel,
    git,
    inputs,
    load_config,
    new_run_dir,
    provenance,
    write_jsonl,
)
from ktavik_synth.render import PlacedGlyph
from ktavik_synth.sample import Sample, make_sample
from ktavik_synth.split import SPLITS

# (left, top, right, bottom) in pixels of the line image; right and bottom are exclusive, as in
# Pillow's Image.crop.
Box = tuple[int, int, int, int]

CROP_SIZE = 64  # the side of every crop, in pixels; the classifier's input
CROP_PAD = 0.15  # the margin on each side, as a share of the glyph's longest side

LETTERS = tuple(chr(cp) for cp in PHOENICIAN)  # the 22 classes, in alphabetical order


def glyph_box(glyph: PlacedGlyph, image_size: tuple[int, int]) -> Box:
    """The tight box around the glyph's ink, in the line image, clipped to the image."""
    ink = glyph.mask.getbbox()
    if ink is None:
        raise ValueError("the glyph has no ink to box")
    left, top = glyph.corner
    width, height = image_size
    box = (
        max(0, left + ink[0]),
        max(0, top + ink[1]),
        min(width, left + ink[2]),
        min(height, top + ink[3]),
    )
    if box[0] >= box[2] or box[1] >= box[3]:
        raise ValueError(f"the glyph at {glyph.corner} lies outside the image")
    return box


def crop_glyph(
    image: Image.Image, box: Box, size: int = CROP_SIZE, pad: float = CROP_PAD
) -> Image.Image:
    """A square crop of size x size pixels around the glyph in box, in the image's own mode.

    The contract, which tests/test_glyphs.py checks:

    - The window is a square. Its side is round(longest * (1 + 2 * pad)), where longest is the
      longer side of box, so the glyph keeps its proportions and has a margin of pad times its
      longest side on each side of it.
    - The window is centred on the centre of box: its left edge is round(cx - side / 2) and its
      top edge round(cy - side / 2), where (cx, cy) = ((left + right) / 2, (top + bottom) / 2).
    - Nothing in the window is masked out. Pieces of neighbouring glyphs in the margin stay, as
      they will in a crop from a photograph.
    - Where the window reaches past the edge of the image, it is filled by repeating the nearest
      edge pixel (as numpy.pad does with mode="edge"), so that the margin looks like the
      surface, not like a black bar that tells the classifier where the line ended.
    - The window is then resized to size x size. A window that is already that size is returned
      pixel for pixel.
    """
    left, top, right, bottom = box
    # 1. The window: a square around the glyph, its side set by the glyph's longer side.
    side = max(1, round(max(right - left, bottom - top) * (1 + 2 * pad)))
    x0 = round((left + right) / 2 - side / 2)
    y0 = round((top + bottom) / 2 - side / 2)

    # 2. Cut the part of the window that lies inside the image...
    pixels = np.asarray(image)
    height, width = pixels.shape[:2]
    inside_x0, inside_y0 = max(0, x0), max(0, y0)
    inside_x1, inside_y1 = min(width, x0 + side), min(height, y0 + side)
    inside = pixels[inside_y0:inside_y1, inside_x0:inside_x1]
    # ...and grow it back to the whole window by repeating its edge pixels. Each pair is how
    # many pixels the window reaches past the image on that side; colour channels get none.
    widths = [
        (inside_y0 - y0, y0 + side - inside_y1),
        (inside_x0 - x0, x0 + side - inside_x1),
    ] + [(0, 0)] * (pixels.ndim - 2)
    window = Image.fromarray(np.pad(inside, widths, mode="edge"))

    # 3. Every crop the same size: the classifier takes one input shape.
    if side == size:
        return window
    return window.resize((size, size), Image.Resampling.BILINEAR)


@dataclass(frozen=True)
class GlyphCut:
    """Where one readable letter of a sample is, before it is cut out."""

    letter: str  # a Phoenician letter
    index: int  # the glyph's position among the line's glyphs, from the right
    box: Box
    survival: float


@dataclass(frozen=True)
class Located:
    """The readable letters of a sample, and how many were skipped as unreadable."""

    cuts: tuple[GlyphCut, ...]
    skipped: int


def locate_glyphs(sample: Sample, threshold: float = READABLE) -> Located:
    """Each letter of the sample's label paired with its glyph, the unreadable ones skipped.

    The label's letters and the sample's glyphs are both in reading order, spaces having no
    glyph, so they pair one to one. A letter whose survival is below threshold is the "?" of
    the label: it is skipped, never given the class "?".
    """
    letters = sample.label.replace(" ", "")
    if not len(letters) == len(sample.glyphs) == len(sample.survivals):
        raise ValueError("the sample carries no glyph for each letter of its label")
    cuts = []
    skipped = 0
    for index, (letter, glyph, kept) in enumerate(
        zip(letters, sample.glyphs, sample.survivals, strict=True)
    ):
        if kept < threshold:
            skipped += 1
            continue
        cuts.append(GlyphCut(letter, index, glyph_box(glyph, sample.image.size), kept))
    return Located(tuple(cuts), skipped)


def cut_glyphs(sample: Sample) -> list[tuple[GlyphCut, Image.Image]]:
    """One crop for each readable letter of the sample, paired with where it came from."""
    return [(cut, crop_glyph(sample.image, cut.box)) for cut in locate_glyphs(sample).cuts]


def cut_run(config: RunConfig, runs_dir: Path = RUNS_DIR, workers: int | None = None) -> Path:
    """Cut every line of the run into glyph crops in its own folder, and return that folder."""
    out = new_run_dir(runs_dir, config.name)
    lines = draw_in_parallel(config, out, _cut, workers)
    rows = [row for line in lines for row in line.rows]
    write_jsonl(out / "labels.jsonl", rows)

    # "samples" counts lines, as in a run of lines; the crops are counted by letter below.
    record = provenance(config, Counter(line.split for line in lines))
    record["crop"] = {"size": CROP_SIZE, "pad": CROP_PAD, "readable": READABLE}
    record["crops"] = count_crops(rows)
    record["skipped"] = sum(line.skipped for line in lines)
    (out / "run.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return out


def count_crops(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Crops of each of the 22 letters in each split, zeros included."""
    counts = Counter((row["split"], row["letter"]) for row in rows)
    return {split: {letter: counts[split, letter] for letter in LETTERS} for split in SPLITS}


@dataclass(frozen=True)
class _CutLine:
    """What one worker reports for one line: its crops' rows, its split, and what it skipped."""

    rows: list[dict[str, Any]]
    split: str
    skipped: int


def _cut(job: tuple[RunConfig, int, str]) -> _CutLine:
    config, line, out = job
    texts, specs, splits = inputs()
    sample = make_sample(config.seed, line, texts, specs, roughest=config.roughest)
    located = locate_glyphs(sample)
    rows = []
    for cut in located.cuts:
        file = f"images/{line:06d}-{cut.index:02d}.png"
        crop_glyph(sample.image, cut.box).save(Path(out) / file)
        rows.append(
            {
                "file": file,
                "letter": cut.letter,
                "line": line,
                "glyph": cut.index,
                "verse": sample.verse_id,
                "split": splits[sample.verse_id],
                "font": sample.font_id,
                "technique": sample.technique,
                "survival": round(cut.survival, 4),
                "seed": sample.seed,
            }
        )
    return _CutLine(rows, splits[sample.verse_id], located.skipped)


def letter_name(letter: str) -> str:
    """A letter's short Unicode name, "alf" to "tau": plain ASCII, for any console."""
    return unicodedata.name(letter).split()[-1].lower()


def crop_table(crops: dict[str, dict[str, int]]) -> str:
    """The crops of each letter in each split, as a plain-text table with a total row."""
    header = f"{'letter':<8}" + "".join(f"{split:>12}" for split in SPLITS) + f"{'total':>12}"
    lines = [header]
    for letter in LETTERS:
        counts = [crops[split][letter] for split in SPLITS]
        cells = "".join(f"{n:>12}" for n in [*counts, sum(counts)])
        lines.append(f"{letter_name(letter):<8}{cells}")
    totals = [sum(crops[split].values()) for split in SPLITS]
    lines.append(f"{'total':<8}" + "".join(f"{n:>12}" for n in [*totals, sum(totals)]))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Cut synthetic lines into single-glyph crops.")
    parser.add_argument("config", type=Path, help="the run's TOML config")
    parser.add_argument("--workers", type=int, default=None, help="default: one per CPU")
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="generate even with uncommitted changes, which run.json then records",
    )
    args = parser.parse_args()
    if not args.allow_dirty and git("status", "--porcelain"):
        raise SystemExit("Uncommitted changes: commit first, so run.json can name the code.")
    out = cut_run(load_config(args.config), workers=args.workers)
    record = json.loads((out / "run.json").read_text(encoding="utf-8"))
    print(crop_table(record["crops"]))
    print(f"Skipped {record['skipped']} unreadable letters.")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
