import json
import random
from pathlib import Path

import numpy as np
import pytest
from ktavik_synth.degrade import NO_DAMAGE, READABLE, UNREADABLE, write_line
from ktavik_synth.fonts import FontSpec, fonts_in_use
from ktavik_synth.generate import RunConfig, load_config
from ktavik_synth.glyphs import (
    LETTERS,
    count_crops,
    crop_glyph,
    crop_table,
    cut_glyphs,
    cut_run,
    glyph_box,
    locate_glyphs,
)
from ktavik_synth.render import Line, PlacedGlyph, render_glyphs, to_hebrew
from ktavik_synth.sample import Sample, make_sample
from PIL import Image, ImageDraw
from test_sample import TEXTS, _specs

CONFIG = Path(__file__).parents[3] / "configs" / "glyphs-001.toml"
LINE = Line("test", ("ויהי", "בימי", "שפט"))


def _font() -> FontSpec:
    return next(spec for spec in fonts_in_use() if spec.id == "culmus-siloam")


# --- the refactor leaves every line as it was ------------------------------------------------

# Labels of the first six samples of run 0 drawn from test_sample's two verses, recorded
# before Written and Sample carried their glyphs. Sample 3 has two letters lost to damage.
PINNED = (
    "ויהי בימי שפט השפטימ ויהי רעב",
    "שפט",
    "ברא אלהימ",
    "שפט השפטימ ויהי רעב באר? ?ילכ איש",
    "ואת",
    "אלהימ את השמימ ואת הארצ",
)


def test_labels_are_unchanged_by_keeping_the_glyphs() -> None:
    labels = tuple(to_hebrew(make_sample(0, i, TEXTS, _specs()).label) for i in range(6))
    assert labels == PINNED


def test_a_written_line_carries_one_glyph_and_survival_per_letter() -> None:
    written = write_line(LINE, _font(), "dot", "ink", random.Random(2), damage=NO_DAMAGE)
    letters = LINE.label.replace(" ", "")
    assert len(written.glyphs) == len(written.survivals) == len(letters)
    assert all(kept == 1.0 for kept in written.survivals)
    assert written.label == LINE.label


# --- glyph_box -------------------------------------------------------------------------------


def _glyph(
    corner: tuple[int, int], size: tuple[int, int], ink: tuple[int, int, int, int]
) -> PlacedGlyph:
    mask = Image.new("L", size, 0)
    ImageDraw.Draw(mask).rectangle((ink[0], ink[1], ink[2] - 1, ink[3] - 1), fill=255)
    return PlacedGlyph(corner=corner, mask=mask)


def test_glyph_box_is_the_ink_offset_by_the_corner() -> None:
    glyph = _glyph((50, 10), (30, 40), (4, 6, 20, 30))  # padding around the ink is not boxed
    assert glyph_box(glyph, (200, 80)) == (54, 16, 70, 40)


def test_glyph_box_is_clipped_to_the_image() -> None:
    glyph = _glyph((-3, -2), (20, 20), (0, 0, 20, 20))  # a mask reaching past the corner
    assert glyph_box(glyph, (15, 12)) == (0, 0, 15, 12)


def test_glyph_box_holds_the_rendered_ink() -> None:
    rendered = render_glyphs(LINE, _font(), "dot")
    ink = np.asarray(rendered.image) < 128
    for glyph in rendered.glyphs:
        left, top, right, bottom = glyph_box(glyph, rendered.image.size)
        assert 0 <= left < right <= rendered.image.width
        assert 0 <= top < bottom <= rendered.image.height
        assert ink[top:bottom, left:right].any()


# --- locate_glyphs and cut_glyphs ------------------------------------------------------------


def test_letters_pair_with_glyphs_in_label_order() -> None:
    sample = make_sample(0, 2, TEXTS, _specs())  # "ברא אלהימ", nothing lost
    located = locate_glyphs(sample)
    assert located.skipped == 0
    assert "".join(cut.letter for cut in located.cuts) == sample.label.replace(" ", "")
    assert [cut.index for cut in located.cuts] == list(range(8))
    # Read right to left: each letter's box lies to the left of the one before it.
    centres = [(cut.box[0] + cut.box[2]) / 2 for cut in located.cuts]
    assert centres == sorted(centres, reverse=True)


def test_unreadable_letters_are_skipped_not_labelled() -> None:
    sample = make_sample(0, 3, TEXTS, _specs())  # two letters lost to damage
    located = locate_glyphs(sample)
    letters = sample.label.replace(" ", "")
    assert located.skipped == letters.count(UNREADABLE) == 2
    assert len(located.cuts) == len(letters) - 2
    assert all(cut.letter != UNREADABLE for cut in located.cuts)
    assert all(cut.survival >= READABLE for cut in located.cuts)
    # The skipped indices are exactly where the label has its "?".
    lost = {i for i, letter in enumerate(letters) if letter == UNREADABLE}
    assert lost.isdisjoint(cut.index for cut in located.cuts)


def test_a_sample_without_glyphs_is_refused() -> None:
    sample = make_sample(0, 1, TEXTS, _specs())
    bare = Sample(
        sample.image,
        sample.label,
        sample.verse_id,
        sample.font_id,
        sample.divider,
        sample.technique,
        sample.seed,
    )
    with pytest.raises(ValueError, match="no glyph"):
        locate_glyphs(bare)


def test_the_same_seed_locates_the_same_glyphs() -> None:
    first = make_sample(4, 17, TEXTS, _specs())
    second = make_sample(4, 17, TEXTS, _specs())
    assert locate_glyphs(first) == locate_glyphs(second)
    assert first.image.tobytes() == second.image.tobytes()


def test_crop_counts_cover_every_letter_in_every_split() -> None:
    rows = [{"split": "train", "letter": LETTERS[0]}, {"split": "test", "letter": LETTERS[21]}]
    counts = count_crops(rows)
    assert set(counts) == {"train", "validation", "test"}
    assert all(len(letters) == 22 for letters in counts.values())
    assert counts["train"][LETTERS[0]] == counts["test"][LETTERS[21]] == 1
    table = crop_table(counts).splitlines()
    assert len(table) == 1 + 22 + 1  # header, one row per letter, total
    assert table[1].split() == ["alf", "1", "0", "0", "1"]
    assert table[-1].split() == ["total", "1", "0", "1", "2"]


def test_the_first_glyph_config_loads() -> None:
    config = load_config(CONFIG)
    assert (config.name, config.seed, config.count, config.fonts) == ("glyphs-001", 1, 2000, "core")


# --- crop_glyph: Avi's piece. These fail with NotImplementedError until it is written. ------


def _page(size: tuple[int, int] = (200, 100)) -> Image.Image:
    """A white RGB image with a black 20 x 10 block at (90, 40, 110, 50)."""
    image = Image.new("RGB", size, "white")
    ImageDraw.Draw(image).rectangle((90, 40, 109, 49), fill="black")
    return image


def test_crop_is_a_square_of_the_given_size() -> None:
    for box in ((90, 40, 110, 50), (95, 20, 105, 80), (10, 10, 11, 11)):
        crop = crop_glyph(_page(), box, size=64)
        assert crop.size == (64, 64)
        assert crop.mode == "RGB"


def test_crop_is_centred_on_the_box_with_a_margin_of_pad() -> None:
    page = _page()
    # The longest side is 20, so the window is round(20 * 1.3) = 26 pixels, centred on
    # (100, 45): from (87, 32) to (113, 58). At size 26 nothing is resized.
    crop = crop_glyph(page, (90, 40, 110, 50), size=26, pad=0.15)
    assert crop.tobytes() == page.crop((87, 32, 113, 58)).tobytes()


def test_a_tall_box_sets_the_side_by_its_height() -> None:
    page = Image.new("RGB", (200, 100), "white")
    ImageDraw.Draw(page).rectangle((95, 30, 104, 59), fill="black")  # 10 wide, 30 tall
    crop = crop_glyph(page, (95, 30, 105, 60), size=36, pad=0.1)  # side round(30 * 1.2) = 36
    assert crop.tobytes() == page.crop((82, 27, 118, 63)).tobytes()


def test_neighbours_in_the_margin_are_kept() -> None:
    page = _page()
    ImageDraw.Draw(page).rectangle((111, 44, 112, 45), fill="red")  # just outside the box
    crop = crop_glyph(page, (90, 40, 110, 50), size=26, pad=0.15)
    assert crop.getpixel((24, 12)) == (255, 0, 0)  # (111 - 87, 44 - 32)


def test_a_glyph_at_the_edge_is_padded_with_the_edge_pixels() -> None:
    page = Image.new("RGB", (200, 100), "white")
    draw = ImageDraw.Draw(page)
    draw.rectangle((0, 40, 19, 49), fill="black")  # a glyph against the left edge
    draw.line((0, 0, 0, 99), fill=(0, 0, 255))  # the edge column is blue
    crop = crop_glyph(page, (0, 40, 20, 50), size=26, pad=0.15)  # window from x = -3 to 23
    pixels = np.asarray(crop)
    for x in range(3):  # the three columns outside the image repeat column 0, the blue edge
        assert np.array_equal(pixels[:, x], pixels[:, 3])
    assert tuple(pixels[0, 3]) == (0, 0, 255)
    assert np.array_equal(pixels[:, 3:], np.asarray(page.crop((0, 32, 23, 58))))


def test_crops_come_from_their_seed() -> None:
    first = cut_glyphs(make_sample(4, 17, TEXTS, _specs()))
    second = cut_glyphs(make_sample(4, 17, TEXTS, _specs()))
    assert [cut for cut, _ in first] == [cut for cut, _ in second]
    for (_, a), (_, b) in zip(first, second, strict=True):
        assert a.size == (64, 64)
        assert a.tobytes() == b.tobytes()


def test_a_glyph_run_writes_its_crops_labels_and_counts(tmp_path: Path) -> None:
    config = RunConfig(
        name="glyphs",
        seed=5,
        count=6,
        fonts="core",
        validation=0.05,
        test_books=("esther", "song-of-songs", "lamentations", "ecclesiastes"),
    )
    out = cut_run(config, runs_dir=tmp_path, workers=2)
    rows = [json.loads(line) for line in (out / "labels.jsonl").read_text("utf-8").splitlines()]
    assert rows and all((out / row["file"]).is_file() for row in rows)
    assert all(row["letter"] in LETTERS for row in rows)
    record = json.loads((out / "run.json").read_text("utf-8"))
    assert sum(record["samples"].values()) == 6
    crops = sum(n for letters in record["crops"].values() for n in letters.values())
    assert crops == len(rows)
    with Image.open(out / rows[0]["file"]) as image:
        assert image.size == (64, 64)
