import os
import re
from pathlib import Path

from ktavik_synth.corpus import Verse
from ktavik_synth.degrade import TECHNIQUES, UNREADABLE
from ktavik_synth.fonts import FontSpec, fonts_in_use
from ktavik_synth.render import to_hebrew
from ktavik_synth.sample import image_seed, make_sample
from PIL import Image

# A run small enough to read: two verses, two fonts. The snapshot below is drawn from it.
GENESIS_1_1 = Verse(
    book="genesis",
    chapter=1,
    verse=1,
    words=("בראשית", "ברא", "אלהימ", "את", "השמימ", "ואת", "הארצ"),
)
RUTH_1_1 = Verse(
    book="ruth",
    chapter=1,
    verse=1,
    words=("ויהי", "בימי", "שפט", "השפטימ", "ויהי", "רעב", "בארצ", "וילכ", "איש", "מבית"),
)
TEXTS = (GENESIS_1_1, RUTH_1_1)


def _specs() -> list[FontSpec]:
    wanted = ("culmus-siloam", "noto-sans-phoenician")
    return [spec for spec in fonts_in_use() if spec.id in wanted]


def test_image_seeds_of_different_runs_do_not_collide() -> None:
    # With run_seed + index, these two would be the same seed.
    assert image_seed(0, 1) != image_seed(1, 0)
    assert len({image_seed(run, index) for run in range(20) for index in range(20)}) == 400


def test_a_sample_is_drawn_again_from_its_index_alone() -> None:
    first = make_sample(7, 4812, TEXTS, _specs())
    second = make_sample(7, 4812, TEXTS, _specs())
    assert first.label == second.label
    assert (first.verse_id, first.font_id, first.technique) == (
        second.verse_id,
        second.font_id,
        second.technique,
    )
    assert first.image.tobytes() == second.image.tobytes()


def test_samples_do_not_depend_on_the_order_they_are_drawn_in() -> None:
    # The same as two workers splitting the run differently: each image depends on its index.
    forward = {i: make_sample(3, i, TEXTS, _specs()) for i in range(10)}
    backward = {i: make_sample(3, i, TEXTS, _specs()) for i in reversed(range(10))}
    for i in range(10):
        assert forward[i].image.tobytes() == backward[i].image.tobytes()


def test_sample_label_is_a_run_of_words_from_its_verse() -> None:
    # A "?" stands for any one letter that damage made unreadable.
    techniques = set()
    for index in range(40):
        sample = make_sample(11, index, TEXTS, _specs())
        verse = next(v for v in TEXTS if v.id == sample.verse_id)
        hebrew = to_hebrew(sample.label)
        pattern = "".join("." if ch == UNREADABLE else re.escape(ch) for ch in hebrew)
        assert re.search(pattern, verse.text), (sample.seed, hebrew)
        techniques.add(sample.technique)
    assert techniques == set(TECHNIQUES)


def test_rough_clay_changes_the_surface_and_nothing_else() -> None:
    changed = {"ink": 0, "carving": 0}
    for index in range(20):
        smooth = make_sample(11, index, TEXTS, _specs())
        rough = make_sample(11, index, TEXTS, _specs(), roughest=0.3)
        assert (smooth.label, smooth.survivals) == (rough.label, rough.survivals)
        assert smooth.glyphs == rough.glyphs
        changed[smooth.technique] += smooth.image.tobytes() != rough.image.tobytes()
        if smooth.technique == "carving":  # stone is not clay
            assert smooth.image.tobytes() == rough.image.tobytes()
    assert changed["ink"] > 0


# A finished image, pinned pixel for pixel. Any change to the fonts, the corpus reduction, the
# order of the random draws, the drawing, the surfaces or the damage shows up here as a failure.
# When a change is intended, redraw it from the repository root and commit the new file:
#     $env:KTAVIK_UPDATE_SNAPSHOTS = "1"; uv run pytest packages/synth -k snapshot
SNAPSHOT = Path(__file__).parent / "snapshots" / "sample-run0-index0.png"


def test_sample_matches_its_snapshot() -> None:
    sample = make_sample(0, 0, TEXTS, _specs())
    if os.environ.get("KTAVIK_UPDATE_SNAPSHOTS"):
        SNAPSHOT.parent.mkdir(exist_ok=True)
        sample.image.save(SNAPSHOT)
    # Pixels are compared, not file bytes: two zlib builds can compress the same PNG differently.
    with Image.open(SNAPSHOT) as expected:
        assert sample.image.size == expected.size
        assert sample.image.tobytes() == expected.convert("RGB").tobytes()
