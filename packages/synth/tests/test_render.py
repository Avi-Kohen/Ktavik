import os
import random
from itertools import pairwise
from pathlib import Path

import pytest
from ktavik_synth.corpus import Verse
from ktavik_synth.fonts import FontSpec, fonts_in_use
from ktavik_synth.render import (
    DIVIDERS,
    MAX_WORDS,
    MIN_WORDS,
    Divider,
    Jitter,
    Line,
    _baseline_offsets,
    image_seed,
    make_sample,
    render_line,
    render_sample,
    sample_line,
    to_hebrew,
)
from PIL import Image, ImageFont

# Genesis 1:1, seven words, unpointed: the renderer only ever sees Verse.text.
GENESIS_1_1 = Verse(
    book="genesis",
    chapter=1,
    verse=1,
    words=("בראשית", "ברא", "אלהים", "את", "השמים", "ואת", "הארץ"),
)


def _font(font_id: str) -> FontSpec:
    return next(spec for spec in fonts_in_use() if spec.id == font_id)


def _ink(image_bytes: bytes) -> int:
    return sum(1 for value in image_bytes if value < 128)


def test_label_is_phoenician_with_a_space_between_words() -> None:
    line = Line(verse_id="test", words=("יהוה", "אב"))
    assert line.label == "\U00010909\U00010904\U00010905\U00010904 \U00010900\U00010901"


def test_line_refuses_letters_outside_the_22() -> None:
    with pytest.raises(ValueError, match="22 letters"):
        Line("test", ("אלהים",))  # a final mem: corpus.py would have made it a regular one


def test_label_reads_back_as_the_hebrew_words() -> None:
    line = Line(verse_id="test", words=("ויהי", "בימי", "שפט"))
    assert to_hebrew(line.label) == "ויהי בימי שפט"


def test_sampled_lines_are_consecutive_words_within_the_range() -> None:
    words = GENESIS_1_1.text.split(" ")
    rng = random.Random(0)
    lengths = set()
    for _ in range(500):
        line = sample_line(GENESIS_1_1, rng)
        count = len(line.words)
        assert MIN_WORDS <= count <= len(words)
        assert any(tuple(words[i : i + count]) == line.words for i in range(len(words)))
        assert line.verse_id == "genesis 1:1"
        lengths.add(count)
    # A seven-word verse caps the range at seven, and every length up to it shows up.
    assert lengths == set(range(MIN_WORDS, min(MAX_WORDS, len(words)) + 1))


def test_same_seed_cuts_the_same_line() -> None:
    assert sample_line(GENESIS_1_1, random.Random(7)) == sample_line(GENESIS_1_1, random.Random(7))


def test_first_word_stays_on_the_right() -> None:
    # Drawn right to left from a fixed margin, the first word lands in the same place whatever
    # follows it.
    spec = _font("culmus-siloam")
    alone = render_line(Line("test", ("בראשית",)), spec, "space")
    longer = render_line(Line("test", ("בראשית", "ברא")), spec, "space")
    right_part = alone.width - 24  # everything but the left margin of a 48-pixel font
    assert alone.crop((alone.width - right_part, 0, alone.width, alone.height)).tobytes() == (
        longer.crop((longer.width - right_part, 0, longer.width, longer.height)).tobytes()
    )


@pytest.mark.parametrize("divider", ["dot", "stroke"])
def test_visible_dividers_add_ink_between_words(divider: Divider) -> None:
    spec = _font("culmus-siloam")
    line = Line("test", ("בראשית", "ברא"))
    plain = _ink(render_line(line, spec, "space").tobytes())
    marked = _ink(render_line(line, spec, divider).tobytes())
    assert marked > plain


def test_one_word_line_has_no_divider() -> None:
    spec = _font("culmus-siloam")
    line = Line("test", ("בראשית",))
    images = {render_line(line, spec, divider).tobytes() for divider in DIVIDERS}
    assert len(images) == 1


def test_every_font_in_use_draws_a_line() -> None:
    line = Line("test", ("יברככ", "יהוה", "וישמרכ"))
    for spec in fonts_in_use():
        image = render_line(line, spec, "dot")
        assert image.mode == "L"
        assert _ink(image.tobytes()) > 0, spec.id


def test_sample_has_a_row_per_font() -> None:
    core = [spec for spec in fonts_in_use() if spec.group == "core"]
    sheet = render_sample(core, GENESIS_1_1)
    row_height = render_line(Line("t", ("א",)), core[0], "dot").height
    assert sheet.height == row_height * len(core)


# Eight words, the longest line the sampler cuts, so that jitter has the most room to go wrong.
LONG_LINE = Line("test", ("בראשית", "ברא", "אלהימ", "את", "השמימ", "ואת", "הארצ", "והארצ"))


def test_jitter_without_an_rng_is_refused() -> None:
    with pytest.raises(ValueError, match="rng"):
        render_line(LONG_LINE, _font("culmus-siloam"), "dot", Jitter())


def test_same_seed_draws_the_same_image() -> None:
    spec = _font("culmus-lachish")
    first = render_line(LONG_LINE, spec, "dot", Jitter(), random.Random(5))
    second = render_line(LONG_LINE, spec, "dot", Jitter(), random.Random(5))
    assert first.size == second.size
    assert first.tobytes() == second.tobytes()


def test_different_seeds_draw_different_images() -> None:
    spec = _font("culmus-lachish")
    first = render_line(LONG_LINE, spec, "dot", Jitter(), random.Random(5))
    second = render_line(LONG_LINE, spec, "dot", Jitter(), random.Random(6))
    assert first.tobytes() != second.tobytes()


def test_jitter_never_pushes_ink_off_the_image() -> None:
    # Ink on the outermost row or column would mean a glyph was cut.
    for seed, spec in enumerate(fonts_in_use() * 3):
        image = render_line(LONG_LINE, spec, "stroke", Jitter(), random.Random(seed))
        w, h = image.size
        frame = [image.crop(box) for box in ((0, 0, w, 1), (0, h - 1, w, h))]
        frame += [image.crop(box) for box in ((0, 0, 1, h), (w - 1, 0, w, h))]
        assert all(_ink(edge.tobytes()) == 0 for edge in frame), f"{spec.id}, seed {seed}"


def test_baseline_wanders_slowly_and_stays_in_bounds() -> None:
    jitter = Jitter()
    offsets = _baseline_offsets(2000, jitter, random.Random(0))
    limit = jitter.baseline_drift + jitter.baseline_noise
    assert all(abs(offset) <= limit for offset in offsets)
    # From one glyph to the next, the walk moves one step at most, and the noise adds its two
    # ends. An independent offset per glyph would jump across the whole range.
    largest_jump = jitter.baseline_drift / 4 + 2 * jitter.baseline_noise
    assert all(abs(b - a) <= largest_jump for a, b in pairwise(offsets))


# A run small enough to read: two verses, two fonts. The snapshot below is drawn from it.
RUTH_1_1 = Verse(
    book="ruth",
    chapter=1,
    verse=1,
    words=("ויהי", "בימי", "שפט", "השפטימ", "ויהי", "רעב", "בארצ", "וילכ", "איש", "מבית"),
)
TEXTS = (GENESIS_1_1, RUTH_1_1)


def _specs() -> list[FontSpec]:
    return [_font("culmus-siloam"), _font("noto-sans-phoenician")]


def test_fonts_open_with_the_basic_layout_engine() -> None:
    assert _font("culmus-siloam").open(48).layout_engine == ImageFont.Layout.BASIC


def test_image_seeds_of_different_runs_do_not_collide() -> None:
    # With run_seed + index, these two would be the same seed.
    assert image_seed(0, 1) != image_seed(1, 0)
    assert len({image_seed(run, index) for run in range(20) for index in range(20)}) == 400


def test_a_sample_is_drawn_again_from_its_index_alone() -> None:
    first = make_sample(7, 4812, TEXTS, _specs())
    second = make_sample(7, 4812, TEXTS, _specs())
    assert (first.label, first.verse_id, first.font_id, first.seed) == (
        second.label,
        second.verse_id,
        second.font_id,
        second.seed,
    )
    assert first.image.tobytes() == second.image.tobytes()


def test_samples_do_not_depend_on_the_order_they_are_drawn_in() -> None:
    # The same as two workers splitting the run differently: each image depends on its index.
    forward = {i: make_sample(3, i, TEXTS, _specs()) for i in range(10)}
    backward = {i: make_sample(3, i, TEXTS, _specs()) for i in reversed(range(10))}
    for i in range(10):
        assert forward[i].image.tobytes() == backward[i].image.tobytes()


def test_sample_label_is_a_run_of_words_from_its_verse() -> None:
    for index in range(50):
        sample = make_sample(11, index, TEXTS, _specs())
        verse = next(v for v in TEXTS if v.id == sample.verse_id)
        assert to_hebrew(sample.label) in verse.text


# A rendered image, pinned pixel for pixel. Any change to the fonts, the corpus reduction, the
# order of the random draws or the drawing itself shows up here as a failure. When a change is
# intended, redraw it from the repository root and commit the new file:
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
        assert sample.image.tobytes() == expected.convert("L").tobytes()
