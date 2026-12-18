"""Load the fonts the synthetic data generator renders with.

Every font is described in fonts.toml, next to this module. The generator never opens a
font file directly: it goes through fonts_in_use(), which reads the manifest and refuses any
font whose bytes or encoding do not match what the manifest records.
"""

import hashlib
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from fontTools.ttLib import TTFont
from PIL import ImageFont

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

    def open(self, size: int) -> ImageFont.FreeTypeFont:
        """The font at a pixel size, always with Pillow's basic layout engine.

        Pillow uses libraqm where it is installed and its basic engine where it is not, and the
        two place glyphs a pixel or more apart. Linux builds usually have libraqm and Windows
        builds often do not, so the same code would draw different images on the two. Glyphs
        are drawn one at a time here, so nothing that libraqm adds is needed.
        """
        return ImageFont.truetype(self.path, size, layout_engine=ImageFont.Layout.BASIC)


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


def verify(spec: FontSpec) -> None:
    """Refuse a font whose file or encoding does not match its manifest entry."""
    if spec.group == "excluded":
        raise FontError(f"{spec.id}: excluded fonts are not vendored and cannot be used")
    if not spec.path.is_file():
        raise FontError(f"{spec.id}: {spec.path} does not exist")

    digest = hashlib.sha256(spec.path.read_bytes()).hexdigest()
    if digest != spec.sha256:
        raise FontError(f"{spec.id}: checksum {digest} does not match the manifest")

    # A missing code point would not raise anywhere else: the renderer would quietly draw the
    # font's empty box while the label still names the letter.
    with TTFont(spec.path) as font:
        cmap = font.getBestCmap() or {}
    missing = [cp for cp in spec.codepoints if cp not in cmap]
    if missing:
        names = ", ".join(f"U+{cp:04X}" for cp in missing)
        raise FontError(f"{spec.id}: no glyph for {names} in the {spec.encoding} block")


def fonts_in_use() -> list[FontSpec]:
    """The core and experiment fonts, each one verified before it is returned."""
    specs = [spec for spec in load_manifest() if spec.group != "excluded"]
    for spec in specs:
        verify(spec)
    return specs
