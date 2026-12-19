"""Assign every verse of the corpus to train, validation or test, the same way in every run.

Three sets answer three questions:

- validation, a share of verses from the same books as train, watches training: when to stop
  and which model to keep;
- test, whole books the model never sees, asks whether it reads or recites the Bible;
- the real claim of accuracy comes from neither: it comes from the truth set of photographed
  inscriptions built in Phase 2.

Verses with identical text always share a set, or the same line would sit on both sides. The
assignment hashes the text, not a run's seed, so a verse stays in its set across every run: a
model trained on one run is never validated on verses that another run trained on.
"""

import hashlib
from collections.abc import Iterable, Sequence
from typing import Literal

from ktavik_synth.corpus import Verse

Split = Literal["train", "validation", "test"]
SPLITS: tuple[Split, ...] = ("train", "validation", "test")

# Four books with no verse found anywhere else in the Bible, and only 3 of their 5,485
# six-word sequences shared with the other 35 books. Narrative, two kinds of poetry, wisdom.
TEST_BOOKS = ("esther", "song-of-songs", "lamentations", "ecclesiastes")


def assign_splits(
    texts: Sequence[Verse], test_books: Iterable[str] = TEST_BOOKS, validation: float = 0.05
) -> dict[str, Split]:
    """Each verse id mapped to its set: the test books, then a hashed share for validation."""
    if not 0 <= validation < 1:
        raise ValueError(f"validation must be a share between 0 and 1, not {validation}")
    held_out = set(test_books)
    unknown = held_out - {verse.book for verse in texts}
    if unknown:
        raise ValueError(f"no such book in the corpus: {', '.join(sorted(unknown))}")

    # A text found in a test book is test wherever it appears.
    test_texts = {verse.text for verse in texts if verse.book in held_out}
    splits: dict[str, Split] = {}
    for verse in texts:
        if verse.text in test_texts:
            splits[verse.id] = "test"
        elif _share(verse.text) < validation:
            splits[verse.id] = "validation"
        else:
            splits[verse.id] = "train"
    return splits


def _share(text: str) -> float:
    """A stable number in [0, 1) for a text: identical texts get identical numbers."""
    digest = hashlib.sha256(text.encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64
