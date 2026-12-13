from ktavik_synth.fonts import fonts_in_use
from ktavik_synth.specimen import CELL, HEADER, LABEL_WIDTH, LETTER_NAMES, render_specimen


def test_specimen_has_a_row_per_font_and_a_column_per_letter() -> None:
    specs = fonts_in_use()
    image = render_specimen(specs)
    assert image.size == (LABEL_WIDTH + CELL * len(LETTER_NAMES), HEADER + CELL * len(specs))
