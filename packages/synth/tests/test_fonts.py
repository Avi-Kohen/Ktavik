from dataclasses import replace
from pathlib import Path

import pytest
from ktavik_synth.fonts import (
    HEBREW,
    PHOENICIAN,
    FontError,
    FontSpec,
    fonts_in_use,
    load_manifest,
    verify,
)


def test_manifest_has_one_entry_per_evaluated_font() -> None:
    specs = load_manifest()
    assert len(specs) == 25
    assert len({spec.id for spec in specs}) == 25


def test_ten_fonts_are_in_use() -> None:
    in_use = [spec for spec in load_manifest() if spec.group != "excluded"]
    assert len(in_use) == 10


def test_hebrew_letters_line_up_with_phoenician() -> None:
    assert len(PHOENICIAN) == len(HEBREW) == 22
    # Kaf is the first letter a final form would displace: final kaf sits just before it.
    assert chr(HEBREW[10]) == "כ"
    assert PHOENICIAN[10] == 0x1090A
    assert chr(HEBREW[21]) == "ת"


def test_excluded_font_without_reason_is_rejected(tmp_path: Path) -> None:
    manifest = tmp_path / "fonts.toml"
    manifest.write_text(
        '[[font]]\nid = "x"\nfile = "x.ttf"\nlicense = "OFL-1.1"\n'
        'encoding = "hebrew"\ngroup = "excluded"\nsha256 = "0"\n',
        encoding="utf-8",
    )
    with pytest.raises(FontError, match="reason"):
        load_manifest(manifest)


def _spec(font_id: str) -> FontSpec:
    return next(spec for spec in load_manifest() if spec.id == font_id)


def test_every_font_in_use_verifies() -> None:
    assert len(fonts_in_use()) == 10


def test_checksum_mismatch_is_rejected() -> None:
    tampered = replace(_spec("culmus-siloam"), sha256="0" * 64)
    with pytest.raises(FontError, match="checksum"):
        verify(tampered)


def test_wrong_encoding_is_rejected() -> None:
    # Paleo-Hebrew Abjad maps its letters to the Hebrew block. Asked for the Phoenician block,
    # it would draw empty boxes, exactly the failure this check exists to stop.
    mislabelled = replace(_spec("paleo-hebrew-abjad"), encoding="phoenician")
    with pytest.raises(FontError, match="no glyph"):
        verify(mislabelled)


def test_excluded_font_cannot_be_used() -> None:
    with pytest.raises(FontError, match="excluded"):
        verify(_spec("culmus-proto-canaanite"))
