from pathlib import Path

import pytest
from ktavik_synth.fonts import HEBREW, PHOENICIAN, FontError, load_manifest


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
