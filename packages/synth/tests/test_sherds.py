import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from ktavik_synth import photographs
from ktavik_synth.fonts import fonts_in_use
from ktavik_synth.glyphs import CROP_SIZE, LETTERS
from ktavik_synth.sherds import (
    DARKER,
    MANIFEST,
    OURS,
    PATCH,
    SherdError,
    bare_patch,
    ink_into,
    known_letters,
    load_sherds,
    write_on_sherds,
)
from PIL import Image

SHERDS = ("samaria-14", "samaria-18", "arad-40")

# --- what the repository holds -----------------------------------------------------------------


def test_every_sherd_is_the_one_the_manifest_names() -> None:
    assert tuple(load_sherds()) == SHERDS


def test_no_sherd_here_is_also_a_test() -> None:
    # A sherd that steers the generator can no longer judge it (ADR-0015).
    tests = {inscription.id for inscription in photographs.load_inscriptions()} | {"arad-18"}
    assert tests.isdisjoint(load_sherds())


def _copy(folder: Path) -> Path:
    shutil.copytree(MANIFEST.parent / "sherds", folder / "sherds")
    return Path(shutil.copy(MANIFEST, folder / "sherds.toml"))


def test_a_picture_that_is_not_the_manifests_is_refused(tmp_path: Path) -> None:
    manifest = _copy(tmp_path)
    file = tmp_path / "sherds" / "arad-40.png"
    with Image.open(file) as picture:
        picture.load()
    picture.paste(0, (5, 5, 6, 6))
    picture.save(file)
    with pytest.raises(SherdError, match="arad-40: the picture does not match"):
        load_sherds(manifest)


def test_a_licence_that_forbids_publishing_is_refused(tmp_path: Path) -> None:
    manifest = _copy(tmp_path)
    text = manifest.read_text(encoding="utf-8")
    manifest.write_text(text.replace('"CC BY 4.0"', '"CC BY-NC 4.0"'), encoding="utf-8")
    with pytest.raises(SherdError, match="not a publishable licence"):
        load_sherds(manifest)


# --- the letters and the patches ---------------------------------------------------------------


def test_the_letters_are_those_the_network_trains_on() -> None:
    letters = known_letters()
    core = [spec.id for spec in fonts_in_use() if spec.group == "core"]
    assert [(letter, font) for letter, font, _ in letters] == [
        (letter, font) for font in core for letter in LETTERS
    ]
    for _, _, strokes in letters:
        assert (strokes.mode, strokes.size) == ("L", (PATCH, PATCH))
        ink = np.asarray(strokes) < 128
        assert ink.any() and not (ink[0].any() or ink[-1].any())


def test_a_patch_comes_from_the_sherd_as_it_is() -> None:
    sherd = load_sherds()["samaria-18"]
    patch = np.asarray(bare_patch(sherd, np.random.default_rng(0)))
    pixels = np.asarray(sherd)
    windows = np.lib.stride_tricks.sliding_window_view(pixels, (PATCH, PATCH, 3))
    assert (windows[:, :, 0] == patch).all(axis=(2, 3, 4)).sum() == 1


# --- your piece: ink that soaks into the sherd -------------------------------------------------


@pytest.fixture
def patch() -> Image.Image:
    """A rough surface: every pixel its own brightness, from 100 to 219."""
    pixels = np.random.default_rng(0).integers(100, 220, (PATCH, PATCH, 3), dtype=np.uint8)
    return Image.fromarray(pixels)


@pytest.fixture
def strokes() -> Image.Image:
    """A black bar, 16 pixels wide, down the middle of a white square."""
    picture = Image.new("L", (PATCH, PATCH), 255)
    picture.paste(0, (16, 0, 32, PATCH))
    return picture


def test_where_there_is_no_ink_the_sherd_is_untouched(
    patch: Image.Image, strokes: Image.Image
) -> None:
    written = ink_into(patch, strokes)
    assert (written.mode, written.size) == ("RGB", patch.size)
    assert np.array_equal(np.asarray(written)[:, :10], np.asarray(patch)[:, :10])
    assert np.array_equal(np.asarray(written)[:, 38:], np.asarray(patch)[:, 38:])


def test_the_grain_goes_on_under_the_ink(patch: Image.Image, strokes: Image.Image) -> None:
    under = np.asarray(ink_into(patch, strokes), dtype=float)[:, 20:28]
    before = np.asarray(patch, dtype=float)[:, 20:28]
    assert np.abs(under - before * (1 - DARKER)).max() <= 1  # one level of rounding


def test_the_edge_of_the_ink_is_soft(strokes: Image.Image) -> None:
    flat = Image.new("RGB", (PATCH, PATCH), (200, 200, 200))
    row = np.asarray(ink_into(flat, strokes))[PATCH // 2, :, 0].astype(int)
    assert row[10] == 200 and row[24] == 100
    assert (np.diff(row[10:25]) <= 0).all()  # darker all the way in
    assert ((row[10:25] > 105) & (row[10:25] < 195)).sum() >= 2  # and not in one step


# --- a run -------------------------------------------------------------------------------------


def test_a_run_holds_the_same_letters_on_every_surface(tmp_path: Path) -> None:
    run = write_on_sherds(tmp_path / "sherds-001")
    rows = [json.loads(line) for line in (run / "labels.jsonl").open(encoding="utf-8")]
    surfaces = list(dict.fromkeys(row["font"] for row in rows))
    assert surfaces == [OURS, *SHERDS]  # our clay first: the others are set beside it
    letters = [
        [(row["number"], row["letter"], row["text"]) for row in rows if row["font"] == surface]
        for surface in surfaces
    ]
    assert len(letters[0]) == 8 * 22
    assert all(members == letters[0] for members in letters)
    # Our clay goes through our camera, as in training. A photograph has been through one.
    assert {row["font"] for row in rows if row["photographed"]} == set(SHERDS)
    assert {row["split"] for row in rows} == {"test"}
    for row in rows:
        with Image.open(run / row["file"]) as crop:
            assert (crop.mode, crop.size) == ("RGB", (CROP_SIZE, CROP_SIZE))


def test_the_same_seed_writes_the_same_run(tmp_path: Path) -> None:
    def pixels(name: str, seed: int) -> str:
        run = write_on_sherds(tmp_path / name, seed)
        crops = sorted((run / "images").iterdir())
        return hashlib.sha256(b"".join(crop.read_bytes() for crop in crops)).hexdigest()

    assert pixels("a", 0) == pixels("b", 0) != pixels("c", 1)
