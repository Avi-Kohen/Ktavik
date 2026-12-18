"""Load the text corpus the synthetic data generator renders.

The corpus is described in corpus.toml, next to this module. The generator never opens a book
file directly: it goes through this module, which reads the manifest and refuses any book whose
bytes do not match what the manifest records. Its entry point is verses().

Where the written text and the reading tradition differ, the written form (ketiv, <k> in the
UXLC) is kept and the reading (qere, <q>) is dropped. A label describes the letters in the image,
and the qere includes words that no scribe ever wrote.
"""

import hashlib
import tomllib
import unicodedata
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
MANIFEST = PACKAGE_DIR / "corpus.toml"
CORPUS_DIR = PACKAGE_DIR / "corpus"

# Every element the UXLC places directly inside a verse. The written ones become words; the rest
# are dropped: the qere, notes, and the paragraph and section marks. An element in neither set
# is refused, so that a new UXLC release cannot slip unknown markup into the labels unnoticed.
_WRITTEN = frozenset({"w", "k"})
_DROPPED = frozenset({"q", "x", "samekh", "pe", "reversednun"})

# Besides letters and marks, these are the only characters the UXLC writes inside a word,
# measured over all 39 books: maqaf, sof pasuq, paseq, the space before a paseq, and a
# zero-width joiner. Any other character is refused.
_SEPARATORS = frozenset("\u05be\u05c3\u05c0 \u200d")

# Paleo-Hebrew has no final forms: each final letter is written as its regular letter.
_FINALS = str.maketrans("ךםןףץ", "כמנפצ")


class CorpusError(Exception):
    """A book, or its manifest entry, is not what the generator can trust."""


@dataclass(frozen=True)
class BookSpec:
    """One [[book]] entry of the manifest."""

    id: str
    file: str
    sha256: str
    # Copied from [source] into every entry. A BookSpec alone is then enough to find and verify
    # its file, and the folder name is still written in one place only: the manifest.
    directory: str

    @property
    def path(self) -> Path:
        """Where the book file sits inside the package."""
        return CORPUS_DIR / self.directory / self.file


def load_manifest(path: Path = MANIFEST) -> list[BookSpec]:
    """Read the manifest and return one BookSpec per [[book]] entry, in file order.

    Refuses a manifest in which two books share an id. The id becomes part of every verse id,
    and two books under one id would merge into a single group when the data is split.
    """
    with path.open("rb") as f:
        data = tomllib.load(f)

    directory = data["source"]["directory"]
    specs: list[BookSpec] = []
    seen: set[str] = set()
    for entry in data["book"]:
        book_id = entry["id"]
        if book_id in seen:
            raise CorpusError(f"{book_id}: listed twice in the manifest")
        seen.add(book_id)

        specs.append(
            BookSpec(
                id=book_id,
                file=entry["file"],
                sha256=entry["sha256"],
                directory=directory,
            )
        )
    return specs


def verify(spec: BookSpec) -> None:
    """Refuse a book whose file is missing or does not match its manifest checksum."""
    if not spec.path.is_file():
        raise CorpusError(f"{spec.id}: {spec.path} does not exist")

    digest = hashlib.sha256(spec.path.read_bytes()).hexdigest()
    if digest != spec.sha256:
        raise CorpusError(f"{spec.id}: checksum {digest} does not match the manifest")


@dataclass(frozen=True)
class Verse:
    """One verse: where it stands, and its words as the book file writes them."""

    book: str
    chapter: int
    verse: int
    words: tuple[str, ...]

    @property
    def id(self) -> str:
        """A stable name for the verse, such as "ruth 1:8"."""
        return f"{self.book} {self.chapter}:{self.verse}"

    @property
    def text(self) -> str:
        """The verse in the 22 letters, with one space between words."""
        return " ".join(consonants(word, self.id) for word in self.words)


def consonants(word: str, where: str) -> str:
    """The word reduced to the 22 letters, alef to tav, with final forms made regular.

    Vowel points and cantillation marks are Unicode marks, and are dropped, as are the
    separators above. Any other character is refused, and so is a word with no letters left.
    """
    letters = []
    for ch in word:
        if "\u05d0" <= ch <= "\u05ea":  # alef to tav, the five final forms included
            letters.append(ch)
        elif not (unicodedata.category(ch).startswith("M") or ch in _SEPARATORS):
            raise CorpusError(f"{where}: unknown character U+{ord(ch):04X} in {word!r}")
    if not letters:
        raise CorpusError(f"{where}: no letters in {word!r}")
    return "".join(letters).translate(_FINALS)


def read_book(spec: BookSpec) -> Iterator[Verse]:
    """The verses of one book, in order. The book is verified before anything is read."""
    # verify() runs here, when read_book() is called. Inside a generator it would wait for the
    # first verse to be asked for, and a tampered book would fail far from where it was opened.
    verify(spec)
    return _parse_book(spec.path, spec.id)


def verses() -> Iterator[Verse]:
    """Every verse of the corpus, book by book in manifest order.

    All the books are verified before the first verse is returned, so a tampered book fails the
    call itself, not halfway through the corpus.
    """
    specs = load_manifest()
    for spec in specs:
        verify(spec)
    return _verses_of(specs)


def _verses_of(specs: list[BookSpec]) -> Iterator[Verse]:
    for spec in specs:
        yield from _parse_book(spec.path, spec.id)


def _parse_book(path: Path, book_id: str) -> Iterator[Verse]:
    book = ET.parse(path).getroot().find("tanach/book")
    if book is None:
        raise CorpusError(f"{book_id}: {path.name} has no <book> element")

    for chapter in book.findall("c"):
        for verse in chapter.findall("v"):
            c, v = _number(chapter, book_id), _number(verse, book_id)
            where = f"{book_id} {c}:{v}"
            yield Verse(book=book_id, chapter=c, verse=v, words=_words(verse, where))


def _number(element: ET.Element, book_id: str) -> int:
    n = element.get("n")
    if n is None or not n.isdigit():
        raise CorpusError(f"{book_id}: <{element.tag}> without a number")
    return int(n)


def _words(verse: ET.Element, where: str) -> tuple[str, ...]:
    words = []
    for element in verse:
        if element.tag in _WRITTEN:
            words.append(_text(element, where))
        elif element.tag not in _DROPPED:
            raise CorpusError(f"{where}: unknown element <{element.tag}> in a verse")
    return tuple(words)


def _text(word: ET.Element, where: str) -> str:
    """The letters of a <w> or <k>, without the note markers (<x>) set inside it."""
    # A note marker can sit in the middle of a word, so its own text must be skipped while the
    # text after it (its tail) is kept. itertext() would keep both, and the note letter would end up
    # in the label.
    parts = [word.text or ""]
    for child in word:
        if child.tag == "s":  # a letter written small or large; still part of the word
            parts.append(child.text or "")
        elif child.tag != "x":
            raise CorpusError(f"{where}: unknown element <{child.tag}> in a word")
        parts.append(child.tail or "")
    return "".join(parts)
