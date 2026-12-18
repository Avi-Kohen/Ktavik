"""Load the text corpus the synthetic data generator renders.

The corpus is described in corpus.toml, next to this module. The generator never opens a book
file directly: it goes through this module, which reads the manifest and refuses any book whose
bytes do not match what the manifest records.
"""

import hashlib
import tomllib
from dataclasses import dataclass
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
MANIFEST = PACKAGE_DIR / "corpus.toml"
CORPUS_DIR = PACKAGE_DIR / "corpus"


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
