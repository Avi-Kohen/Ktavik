import random

import numpy as np
from ktavik_synth.degrade import (
    DEFAULT_DAMAGE,
    NO_DAMAGE,
    UNREADABLE,
    Technique,
    harm,
    readable_label,
    survival,
    write_line,
)
from ktavik_synth.fonts import FontSpec, fonts_in_use
from ktavik_synth.render import DEFAULT_JITTER, Line, render_glyphs, render_line

LINE = Line("test", ("ויהי", "בימי", "שפט", "השפטימ"))
ALPHABET = {chr(cp) for cp in range(0x10900, 0x10916)} | {" ", UNREADABLE}


def _font() -> FontSpec:
    return next(spec for spec in fonts_in_use() if spec.id == "culmus-siloam")


def test_render_glyphs_keeps_one_glyph_per_letter_and_draws_the_same_image() -> None:
    rendered = render_glyphs(LINE, _font(), "dot", DEFAULT_JITTER, random.Random(1))
    assert len(rendered.glyphs) == sum(len(word) for word in LINE.words)
    drawn = render_line(LINE, _font(), "dot", DEFAULT_JITTER, random.Random(1))
    assert rendered.image.tobytes() == drawn.tobytes()


def test_no_damage_harms_nothing() -> None:
    hurt = harm((200, 50), np.random.default_rng(0), NO_DAMAGE)
    assert np.all(hurt.keep == 1)
    assert not hurt.lost.any()
    assert not hurt.cracks.any()


def test_harm_stays_in_range_and_comes_from_its_seed() -> None:
    first = harm((200, 50), np.random.default_rng(3), DEFAULT_DAMAGE)
    second = harm((200, 50), np.random.default_rng(3), DEFAULT_DAMAGE)
    for a, b in ((first.keep, second.keep), (first.lost, second.lost)):
        assert np.array_equal(a, b)
        assert a.min() >= 0 and a.max() <= 1


def test_survival_measures_the_share_of_ink_left() -> None:
    rendered = render_glyphs(LINE, _font(), "dot")
    glyph = rendered.glyphs[0]
    height, width = rendered.image.height, rendered.image.width
    assert survival(glyph, np.ones((height, width), dtype=np.float32)) == 1.0
    assert survival(glyph, np.zeros((height, width), dtype=np.float32)) == 0.0


def test_a_lost_letter_becomes_unreadable_and_nothing_else_changes() -> None:
    rendered = render_glyphs(LINE, _font(), "dot")
    keep = np.ones((rendered.image.height, rendered.image.width), dtype=np.float32)
    left, top = rendered.glyphs[5].corner  # the second letter of the second word
    mask = rendered.glyphs[5].mask
    keep[top : top + mask.height, left : left + mask.width] = 0
    label = readable_label(LINE, rendered.glyphs, keep)
    expected = list(LINE.label)
    expected[6] = UNREADABLE  # five letters and a space come before it
    # Its neighbours may overlap the erased box a little, but not by half their ink.
    assert label == "".join(expected)


def test_undamaged_line_keeps_its_whole_label() -> None:
    written = write_line(LINE, _font(), "dot", "ink", random.Random(2), damage=NO_DAMAGE)
    assert written.label == LINE.label
    assert written.image.mode == "RGB"


def test_damaged_labels_mark_gaps_and_keep_their_shape() -> None:
    marked = 0
    for seed in range(60):
        technique: Technique = "ink" if seed % 2 else "carving"
        written = write_line(LINE, _font(), "dot", technique, random.Random(seed))
        assert len(written.label) == len(LINE.label)
        assert set(written.label) <= ALPHABET
        assert any(ch not in {" ", UNREADABLE} for ch in written.label)  # never all lost
        marked += UNREADABLE in written.label
    # Damage does happen, and it does not mark every line.
    assert 0 < marked < 60


def test_written_line_comes_from_its_seed() -> None:
    first = write_line(LINE, _font(), "stroke", "carving", random.Random(8))
    second = write_line(LINE, _font(), "stroke", "carving", random.Random(8))
    assert first.label == second.label
    assert first.image.tobytes() == second.image.tobytes()
