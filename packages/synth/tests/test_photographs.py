import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from ktavik_synth.glyphs import CROP_SIZE, crop_glyph
from ktavik_synth.photographs import (
    MANIFEST,
    VIEWS,
    Inscription,
    PhotographError,
    cut_photographs,
    load_inscriptions,
    write_drawn,
)
from PIL import Image


@pytest.fixture(scope="module")
def arad() -> Inscription:
    [inscription] = load_inscriptions()
    return inscription


# --- what the repository holds -----------------------------------------------------------------


def test_the_labels_say_what_the_publication_reads(arad: Inscription) -> None:
    # The transcription of the front, line by line, without the letters that the drawing leaves
    # hollow or draws as one. It comes from the paper, not from letters.jsonl.
    hebrew = "אבגדהוזחטיכלמנסעפצקרשת"
    read: dict[int, str] = {}
    for letter in arad.letters:
        place = ord(letter.letter) - 0x10900
        read[letter.line] = read.get(letter.line, "") + hebrew[place]
    assert read == {
        1: "אהבכחנניהושלחלשל",
        2: "מאלשבולשלמביתכ",
        3: "כתליהוהועתכצא",
        4: "ביתכושלחתיאת",
        5: "סזכהלפניגאלו",
        6: "יזריהוואתהצרור",
        7: "שאאתכוהשכ",
        8: "אמכספואמי",
        9: "צבכשמנשלח",
        10: "הנחואלתשלח",
    }


def test_every_box_holds_ink_of_the_drawing_up_to_its_edges(arad: Inscription) -> None:
    ink = np.asarray(arad.views["drawing"]).min(axis=2) < 160
    for letter in arad.letters:
        left, top, right, bottom = letter.boxes["drawing"]
        box = ink[top:bottom, left:right]
        assert box[0].any() and box[-1].any() and box[:, 0].any() and box[:, -1].any()


def test_the_infrared_is_darker_on_the_strokes_than_around_them(arad: Inscription) -> None:
    # The drawing and the infrared photograph lie on each other: moved by ten pixels, about a
    # third of a letter, the strokes no longer fall on the ink.
    grey = np.asarray(arad.views["infrared"].convert("L"), dtype=float)
    ink = np.asarray(arad.views["drawing"]).min(axis=2) < 160
    inside = np.zeros_like(ink)
    for letter in arad.letters:
        left, top, right, bottom = letter.boxes["infrared"]
        inside[top:bottom, left:right] = True
    on = grey[ink & inside].mean()
    for step in ((0, 10), (0, -10), (10, 0), (-10, 0)):
        assert on < grey[np.roll(ink & inside, step, axis=(0, 1))].mean() - 5


def test_the_colour_boxes_find_the_same_patch_of_the_sherd(arad: Inscription) -> None:
    # The same surface, seen in two lights: a box's patch in one photograph looks more like the
    # patch of its own box in the other than like that of the letter before it.
    def patch(view: str, index: int) -> np.ndarray:
        crop = crop_glyph(arad.views[view].convert("L"), arad.letters[index].boxes[view])
        pixels = np.asarray(crop, dtype=float)
        return (pixels - pixels.mean()) / pixels.std()

    count = len(arad.letters)
    own = [(patch("infrared", i) * patch("colour", i)).mean() for i in range(count)]
    other = [(patch("infrared", i) * patch("colour", i - 1)).mean() for i in range(count)]
    assert np.mean(own) > 0.4 > np.mean(other) + 0.2


def _copy(folder: Path) -> Path:
    shutil.copytree(MANIFEST.parent / "photographs", folder / "photographs")
    return Path(shutil.copy(MANIFEST, folder / "photographs.toml"))


def test_a_file_that_is_not_the_manifests_is_refused(tmp_path: Path) -> None:
    manifest = _copy(tmp_path)
    labels = tmp_path / "photographs" / "arad-16" / "letters.jsonl"
    labels.write_text(labels.read_text(encoding="utf-8")[:-10], encoding="utf-8")
    with pytest.raises(PhotographError, match="the letters does not match"):
        load_inscriptions(manifest)


def test_a_picture_is_known_by_its_pixels(tmp_path: Path) -> None:
    # Packing the same pixels differently changes nothing; changing one pixel does.
    manifest = _copy(tmp_path)
    file = tmp_path / "photographs" / "arad-16" / "infrared.png"
    with Image.open(file) as picture:
        picture.load()
    picture.save(file, compress_level=1)
    load_inscriptions(manifest)
    picture.paste(0, (5, 5, 6, 6))
    picture.save(file)
    with pytest.raises(PhotographError, match="the infrared does not match"):
        load_inscriptions(manifest)


def test_a_licence_that_forbids_publishing_is_refused(tmp_path: Path) -> None:
    manifest = _copy(tmp_path)
    text = manifest.read_text(encoding="utf-8")
    manifest.write_text(text.replace('"CC BY 4.0"', '"CC BY-NC 4.0"'), encoding="utf-8")
    with pytest.raises(PhotographError, match="not a publishable licence"):
        load_inscriptions(manifest)


# --- cutting the letters out -------------------------------------------------------------------


def test_the_drawn_letter_fills_the_crop_as_the_photographed_one_does() -> None:
    drawing = Image.new("RGB", (300, 200), "white")
    drawing.paste((255, 0, 0), (100, 80, 140, 110))  # red strokes are ink too
    crop = write_drawn(drawing, (100, 80, 140, 110), np.random.default_rng(0)).convert("L")
    expected = crop_glyph(drawing.convert("L"), (100, 80, 140, 110))
    dark = np.asarray(crop) < 90
    assert crop.size == (CROP_SIZE, CROP_SIZE)
    assert np.mean(dark == (np.asarray(expected) < 160)) > 0.95


def test_a_run_holds_every_letter_in_every_view_in_the_same_order(tmp_path: Path) -> None:
    run = cut_photographs(tmp_path / "arad-16-001")
    rows = [json.loads(line) for line in (run / "labels.jsonl").open(encoding="utf-8")]
    views = {view: [row for row in rows if row["font"] == view] for view in VIEWS}
    assert [len(members) for members in views.values()] == [118, 118, 118]
    letters = [[(row["number"], row["letter"]) for row in members] for members in views.values()]
    assert letters[0] == letters[1] == letters[2]
    assert {row["split"] for row in rows} == {"test"}
    assert {row["font"] for row in rows if row["photographed"]} == {"infrared", "colour"}
    for row in rows:
        with Image.open(run / row["file"]) as crop:
            assert (crop.mode, crop.size) == ("RGB", (CROP_SIZE, CROP_SIZE))


def test_the_same_seed_writes_the_same_run(tmp_path: Path) -> None:
    def pixels(name: str, seed: int) -> str:
        run = cut_photographs(tmp_path / name, seed)
        crops = sorted((run / "images").iterdir())
        return hashlib.sha256(b"".join(crop.read_bytes() for crop in crops)).hexdigest()

    assert pixels("a", 0) == pixels("b", 0) != pixels("c", 1)
