import random

import pytest
from ktavik_synth.corpus import Verse
from ktavik_synth.fonts import FontSpec, fonts_in_use
from ktavik_synth.render import (
    DIVIDERS,
    MAX_WORDS,
    MIN_WORDS,
    Divider,
    Line,
    render_line,
    render_sample,
    sample_line,
    to_hebrew,
)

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
