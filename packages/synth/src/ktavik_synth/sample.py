"""Draw training examples: one image and its label for each index of a run.

This is the top of the generator. It picks the text, the font, the divider and the writing
technique, then hands the line to the renderer and to the degradation pipeline. Modules depend
downwards only: sample uses degrade, degrade uses render, render uses fonts and corpus.

The camera is not applied here. It belongs to the training dataloader, which photographs each
image again in every epoch; see camera.py.
"""

import hashlib
import random
from collections.abc import Sequence
from dataclasses import dataclass

from PIL import Image

from ktavik_synth.corpus import Verse
from ktavik_synth.degrade import (
    DEFAULT_DAMAGE,
    TECHNIQUES,
    Damage,
    Technique,
    write_line,
)
from ktavik_synth.fonts import FontSpec
from ktavik_synth.render import (
    DEFAULT_JITTER,
    DIVIDERS,
    Divider,
    Jitter,
    PlacedGlyph,
    sample_line,
)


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
    label: str  # Phoenician letters, spaces, and "?" for a letter damage made unreadable
    verse_id: str
    font_id: str
    divider: Divider
    technique: Technique
    seed: int
    # One entry per letter of the clean label, spaces having none; see degrade.Written.
    glyphs: tuple[PlacedGlyph, ...] = ()
    survivals: tuple[float, ...] = ()


def make_sample(
    run_seed: int,
    index: int,
    texts: Sequence[Verse],
    specs: Sequence[FontSpec],
    jitter: Jitter = DEFAULT_JITTER,
    damage: Damage = DEFAULT_DAMAGE,
    roughest: float = 0.0,
) -> Sample:
    """Draw image number index of a run. It depends on no other image of the run.

    Every random choice comes from one RNG seeded for this image, in a fixed order: the verse,
    the font, the divider, the technique, the words, then everything write_line() draws.
    Changing that order changes every image. roughest is how rough clay may be, and changes nothing
    else in the image; see degrade.clay.
    """
    seed = image_seed(run_seed, index)
    rng = random.Random(seed)
    verse = texts[rng.randrange(len(texts))]
    spec = specs[rng.randrange(len(specs))]
    divider = rng.choice(DIVIDERS)
    technique = rng.choice(TECHNIQUES)
    line = sample_line(verse, rng)
    written = write_line(line, spec, divider, technique, rng, jitter, damage, roughest)
    return Sample(
        written.image,
        written.label,
        verse.id,
        spec.id,
        divider,
        technique,
        seed,
        written.glyphs,
        written.survivals,
    )
