from dataclasses import replace
from pathlib import Path

import pytest
from ktavik_synth.corpus import BookSpec, CorpusError, load_manifest, verify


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
