import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
from ktavik_synth import ostraca
from ktavik_synth.degrade import clay, to_picture
from ktavik_synth.glyphs import CROP_SIZE, LETTERS, crop_glyph
from ktavik_synth.ostraca import (
    CANVAS,
    LETTER_LENGTH,
    LetterSet,
    OstracaError,
    cut_ostraca,
    load_manifest,
    on_canvas,
    read_shapes,
    write_letter,
)
from PIL import Image, ImageDraw


@pytest.fixture
def vav() -> Image.Image:
    """A black T, 100 wide and 200 high, off centre on a white page, as the sets have them."""
    picture = Image.new("L", (360, 360), 255)
    draw = ImageDraw.Draw(picture)
    draw.rectangle((20, 30, 119, 69), fill=0)
    draw.rectangle((50, 30, 89, 229), fill=0)
    return picture


def _archive(pictures: dict[str, Image.Image]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("Set/readme.txt", "not a letter")
        for name, picture in pictures.items():
            bmp = io.BytesIO()
            picture.save(bmp, format="BMP")
            archive.writestr(name, bmp.getvalue())
    return buffer.getvalue()


def _set(data: bytes, letters: int, name: str = "arad") -> LetterSet:
    return LetterSet(name, "https://example.org/x.zip", hashlib.sha256(data).hexdigest(), letters)


# --- reading the sets ------------------------------------------------------------------------


def test_the_manifest_names_both_sets() -> None:
    assert {letters.id: letters.letters for letters in load_manifest()} == {
        "samaria": 293,
        "arad": 427,
    }


def test_a_letter_is_named_by_its_folders_number(vav: Image.Image) -> None:
    data = _archive(
        {
            "Text_24/Alphabet/6_Waw/3.bmp": vav,
            "Text_24/Alphabet/22_Tav/1.bmp": vav.convert("1"),
            "Text_1/Alphabet/1_Alef/1.bmp": vav,
        }
    )
    shapes = read_shapes(_set(data, 3), lambda url: data)
    assert {(shape.letter, shape.text) for shape in shapes} == {
        (LETTERS[0], "Text_1"),
        (LETTERS[5], "Text_24"),
        (LETTERS[21], "Text_24"),
    }
    assert {shape.picture.mode for shape in shapes} == {"L"}


def test_another_file_than_the_manifests_is_refused(vav: Image.Image) -> None:
    data = _archive({"Text_1/Alphabet/6_Waw/1.bmp": vav})
    with pytest.raises(OstracaError, match="checksum"):
        read_shapes(_set(data, 1), lambda url: data + b"\0")


def test_a_missing_letter_is_noticed(vav: Image.Image) -> None:
    data = _archive({"Text_1/Alphabet/6_Waw/1.bmp": vav})
    with pytest.raises(OstracaError, match="1 letters, not 2"):
        read_shapes(_set(data, 2), lambda url: data)


@pytest.mark.parametrize("folder", ["Waw", "0_Waw", "23_Waw"])
def test_a_folder_that_names_no_letter_is_refused(vav: Image.Image, folder: str) -> None:
    data = _archive({f"Text_1/Alphabet/{folder}/1.bmp": vav})
    with pytest.raises(OstracaError, match="names no letter"):
        read_shapes(_set(data, 1), lambda url: data)


# --- one letter ------------------------------------------------------------------------------


def test_the_letter_is_scaled_to_the_generators_size_and_centred(vav: Image.Image) -> None:
    canvas, box = on_canvas(vav)
    assert canvas.size == (CANVAS, CANVAS)
    left, top, right, bottom = box
    assert (right - left, bottom - top) == (LETTER_LENGTH // 2, LETTER_LENGTH)  # still 1 to 2
    assert (left + right, top + bottom) == (CANVAS, CANVAS)
    assert canvas.getpixel(((left + right) // 2, bottom - 3)) == 0  # the stem
    assert canvas.getpixel((left + 1, bottom - 3)) == 255  # beside it


def test_a_page_without_ink_is_refused() -> None:
    with pytest.raises(ValueError, match="no ink"):
        on_canvas(Image.new("L", (50, 50), 255))


def test_the_letter_is_dark_ink_on_the_clay_its_seed_draws(vav: Image.Image) -> None:
    crop = write_letter(vav, np.random.default_rng(3))
    assert (crop.mode, crop.size) == ("RGB", (CROP_SIZE, CROP_SIZE))

    canvas, box = on_canvas(vav)
    bare = crop_glyph(to_picture(clay(canvas.size, np.random.default_rng(3))), box)
    written, clean = np.asarray(crop, dtype=int), np.asarray(bare, dtype=int)
    # The corners are bare clay: the clay is drawn first, and by the same rng.
    assert np.array_equal(written[-8:, :8], clean[-8:, :8])
    assert np.array_equal(written[-8:, -8:], clean[-8:, -8:])
    # The stem runs down the middle, in ink much darker than the clay under it.
    middle = slice(CROP_SIZE // 2 - 2, CROP_SIZE // 2 + 2)
    assert written[20:50, middle].mean() < 0.75 * clean[20:50, middle].mean()


def test_the_ink_goes_on_drawing_from_the_clays_rng(vav: Image.Image) -> None:
    # An rng of the ink's own would leave this one where the clay left it.
    rng, clay_alone = np.random.default_rng(3), np.random.default_rng(3)
    write_letter(vav, rng)
    clay((CANVAS, CANVAS), clay_alone)
    assert rng.random() != clay_alone.random()


# --- a whole run -----------------------------------------------------------------------------


def test_a_run_holds_every_letter_as_a_test_crop(
    vav: Image.Image, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    arad = _archive({"Text_1/Alphabet/6_Waw/1.bmp": vav, "Text_1/Alphabet/6_Waw/2.bmp": vav})
    samaria = _archive({"S/11/Alphabet/12_Lamed/1.bmp": vav})
    archives = {"arad": arad, "samaria": samaria}
    sets = [
        LetterSet("samaria", "samaria", hashlib.sha256(samaria).hexdigest(), 1),
        LetterSet("arad", "arad", hashlib.sha256(arad).hexdigest(), 2),
    ]
    monkeypatch.setattr(ostraca, "load_manifest", lambda: sets)
    out = cut_ostraca(tmp_path / "runs" / "ostraca-001", fetch=lambda url: archives[url])

    lines = (out / "labels.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines]
    assert [(row["font"], row["letter"], row["text"], row["split"]) for row in rows] == [
        ("samaria", LETTERS[11], "11", "test"),
        ("arad", LETTERS[5], "Text_1", "test"),
        ("arad", LETTERS[5], "Text_1", "test"),
    ]
    crops = [(out / row["file"]).read_bytes() for row in rows]
    assert len(set(crops)) == 3  # the same shape three times, each on clay of its own
    record = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert record["config"] == {"name": "ostraca-001", "seed": 0}
