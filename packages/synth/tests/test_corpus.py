from dataclasses import replace
from pathlib import Path

import pytest
from ktavik_synth import corpus
from ktavik_synth.corpus import (
    BookSpec,
    CorpusError,
    _parse_book,
    consonants,
    load_manifest,
    read_book,
    verify,
    verses,
)
from ktavik_synth.fonts import HEBREW


def _spec(book_id: str) -> BookSpec:
    return next(spec for spec in load_manifest() if spec.id == book_id)


def test_manifest_has_one_entry_per_book() -> None:
    specs = load_manifest()
    assert len(specs) == 39
    assert len({spec.id for spec in specs}) == 39


def test_every_book_verifies() -> None:
    for spec in load_manifest():
        verify(spec)


def test_checksum_mismatch_is_rejected() -> None:
    tampered = replace(_spec("ruth"), sha256="0" * 64)
    with pytest.raises(CorpusError, match="checksum"):
        verify(tampered)


def test_missing_file_is_rejected() -> None:
    missing = replace(_spec("ruth"), file="Ruth-missing.xml")
    with pytest.raises(CorpusError, match="does not exist"):
        verify(missing)


def test_duplicate_id_is_rejected(tmp_path: Path) -> None:
    manifest = tmp_path / "corpus.toml"
    manifest.write_text(
        '[source]\ndirectory = "uxlc-2.6"\n\n'
        '[[book]]\nid = "ruth"\nfile = "Ruth.xml"\nsha256 = "0"\n\n'
        '[[book]]\nid = "ruth"\nfile = "Esther.xml"\nsha256 = "0"\n',
        encoding="utf-8",
    )
    with pytest.raises(CorpusError, match="twice"):
        load_manifest(manifest)


def test_ruth_has_85_verses_in_order() -> None:
    verses = list(read_book(_spec("ruth")))
    assert len(verses) == 85
    assert verses[0].id == "ruth 1:1"
    assert verses[-1].id == "ruth 4:22"


def test_ketiv_is_kept_and_qere_dropped() -> None:
    # Ruth 1:8 holds 19 elements: 17 words, the ketiv יעשה and its qere. The qere must not count.
    verse = next(v for v in read_book(_spec("ruth")) if v.id == "ruth 1:8")
    assert "יעשה" in verse.words
    assert len(verse.words) == 18


def test_note_markers_are_not_part_of_words() -> None:
    # Genesis has 23 <x> note markers inside words. The first sits mid-word, in Genesis 2:8.
    for verse in read_book(_spec("genesis")):
        for word in verse.words:
            assert not any(ch.isascii() and ch.isalpha() for ch in word), f"{verse.id}: {word!r}"


def test_tampered_book_is_refused_before_any_verse_is_read() -> None:
    # No list() and no next(): the refusal comes from the call itself.
    with pytest.raises(CorpusError, match="checksum"):
        read_book(replace(_spec("ruth"), sha256="0" * 64))


def test_unknown_element_in_a_verse_is_refused(tmp_path: Path) -> None:
    book = tmp_path / "Book.xml"
    book.write_text(
        '<Tanach><tanach><book><c n="1"><v n="1">'
        "<w>בראשית</w><newmark/>"
        "</v></c></book></tanach></Tanach>",
        encoding="utf-8",
    )
    with pytest.raises(CorpusError, match="newmark"):
        list(_parse_book(book, "test"))


def test_marks_are_dropped_and_finals_made_regular() -> None:
    # The first and third words of Genesis 1:1, as the UXLC writes them.
    assert consonants("בְּרֵאשִׁ֖ית", "test") == "בראשית"
    assert consonants("אֱלֹהִ֑ים", "test") == "אלהימ"


# Written as escapes: on screen they pass for a hyphen, a colon and a vertical bar.
MAQAF, SOF_PASUQ, PASEQ = "\u05be", "\u05c3", "\u05c0"


def test_separators_are_dropped() -> None:
    assert consonants("עִם" + MAQAF, "test") == "עמ"  # Ruth 1:8
    assert consonants("וְעִמָּדִֽי" + SOF_PASUQ, "test") == "ועמדי"  # Ruth 1:8
    assert consonants("אֱלֹהִ֤ים " + PASEQ, "test") == "אלהימ"  # Genesis 1:5


def test_unknown_character_is_refused() -> None:
    # A Paleo-Hebrew alef (U+10900) is a real letter, but not one the corpus is written in.
    with pytest.raises(CorpusError, match="U\\+10900"):
        consonants("שלו\U00010900", "test")


def test_word_without_letters_is_refused() -> None:
    with pytest.raises(CorpusError, match="no letters"):
        consonants(SOF_PASUQ, "test")


def test_ruth_1_1_in_the_22_letters() -> None:
    verse = next(read_book(_spec("ruth")))
    assert verse.text == (
        "ויהי בימי שפט השפטימ ויהי רעב בארצ וילכ איש מבית לחמ "
        "יהודה לגור בשדי מואב הוא ואשתו ושני בניו"
    )


def test_whole_corpus_is_written_in_the_22_letters() -> None:
    # Every character of every label is a letter the fonts are verified to draw, or a space.
    allowed = {chr(cp) for cp in HEBREW} | {" "}
    texts = [verse.text for verse in verses()]
    assert len(texts) == 23_213
    assert sum(len(text.replace(" ", "")) for text in texts) == 1_197_043
    for text in texts:
        assert set(text) <= allowed
        assert text == text.strip()
        assert "  " not in text


def test_tampered_book_fails_before_the_first_verse(monkeypatch: pytest.MonkeyPatch) -> None:
    # The last book in the manifest is the one a lazy check would reach last.
    specs = load_manifest()
    specs[-1] = replace(specs[-1], sha256="0" * 64)
    monkeypatch.setattr(corpus, "load_manifest", lambda: specs)
    with pytest.raises(CorpusError, match=specs[-1].id):
        verses()
