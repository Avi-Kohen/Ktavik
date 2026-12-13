"""Load the fonts the synthetic data generator renders with.

Every font is described in fonts.toml, next to this module. The generator never opens a
font file directly: it goes through load_manifest(), so every font it uses has a recorded
source, licence and checksum.
"""

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Encoding = Literal["phoenician", "hebrew"]
Group = Literal["core", "experiment", "excluded"]

PACKAGE_DIR = Path(__file__).resolve().parent
MANIFEST = PACKAGE_DIR / "fonts.toml"
FONTS_DIR = PACKAGE_DIR / "fonts"

# The 22 letters, alef to tav, in the Phoenician block: U+10900 to U+10915.
PHOENICIAN: tuple[int, ...] = tuple(range(0x10900, 0x10916))

# The same 22 letters in the Hebrew block. The five final forms are skipped: Paleo-Hebrew has
# none, and leaving them in would shift every letter from kaf onwards by one place.
_HEBREW_FINALS = {0x05DA, 0x05DD, 0x05DF, 0x05E3, 0x05E5}
HEBREW: tuple[int, ...] = tuple(cp for cp in range(0x05D0, 0x05EB) if cp not in _HEBREW_FINALS)

_ENCODINGS = ("phoenician", "hebrew")
_GROUPS = ("core", "experiment", "excluded")


class FontError(Exception):
    """A font, or its manifest entry, is not what the generator can trust."""


@dataclass(frozen=True)
class FontSpec:
    """One [[font]] entry of the manifest."""

    id: str
    file: str
    license: str
    encoding: Encoding
    group: Group
    sha256: str
    derived_from: str | None = None

    @property
    def path(self) -> Path:
        """Where the font file sits inside the package."""
        return FONTS_DIR / self.file

    @property
    def codepoints(self) -> tuple[int, ...]:
        """The 22 letters, alef to tav, at the addresses this font uses for them."""
        return PHOENICIAN if self.encoding == "phoenician" else HEBREW


def load_manifest(path: Path = MANIFEST) -> list[FontSpec]:
    """Read the manifest and return one FontSpec per entry, in file order."""
    with path.open("rb") as f:
        data = tomllib.load(f)

    specs = []
    for entry in data["font"]:
        font_id = entry["id"]
        if entry["encoding"] not in _ENCODINGS:
            raise FontError(f"{font_id}: unknown encoding {entry['encoding']!r}")
        if entry["group"] not in _GROUPS:
            raise FontError(f"{font_id}: unknown group {entry['group']!r}")
        if ("reason" in entry) != (entry["group"] == "excluded"):
            raise FontError(f"{font_id}: 'reason' must be present exactly when excluded")

        specs.append(
            FontSpec(
                id=font_id,
                file=entry["file"],
                license=entry["license"],
                encoding=entry["encoding"],
                group=entry["group"],
                sha256=entry["sha256"],
                derived_from=entry.get("derived_from"),
            )
        )
    return specs
