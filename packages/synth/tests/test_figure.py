import hashlib
import io
from dataclasses import replace
from pathlib import Path

import pytest
from ktavik_synth.corpus import Verse
from ktavik_synth.degrade import TECHNIQUES, Technique
from ktavik_synth.figure import (
    CROP_HEIGHT,
    MANIFEST,
    FigureError,
    PhotoSpec,
    crop,
    draw,
    load_photos,
    matching_samples,
    publishable,
)
from ktavik_synth.fonts import FontSpec, fonts_in_use
from ktavik_synth.sample import make_sample
from PIL import Image

REPO = Path(__file__).parents[3]

GENESIS_1_1 = Verse(
    book="genesis",
    chapter=1,
    verse=1,
    words=("בראשית", "ברא", "אלהימ", "את", "השמימ", "ואת", "הארצ"),
)
RUTH_1_1 = Verse(
    book="ruth",
    chapter=1,
    verse=1,
    words=("ויהי", "בימי", "שפט", "השפטימ", "ויהי", "רעב", "בארצ", "וילכ", "איש", "מבית"),
)
TEXTS = (GENESIS_1_1, RUTH_1_1)


def _specs() -> list[FontSpec]:
    return [spec for spec in fonts_in_use() if spec.id in ("culmus-siloam", "noto-sans-phoenician")]


def _letters(label: str) -> int:
    return len(label.replace(" ", ""))


# --- The manifest --------------------------------------------------------------


def test_the_manifest_lists_both_techniques() -> None:
    photos = load_photos(REPO / MANIFEST)
    assert len(photos) >= 4
    assert {photo.technique for photo in photos} == {"ink", "carving"}


@pytest.mark.parametrize(
    ("license", "allowed"),
    [
        ("Public domain", True),
        ("CC0", True),
        ("CC BY 4.0", True),
        ("CC BY-SA 3.0", True),
        ("CC BY-NC 4.0", False),
        ("CC BY-ND 2.0", False),
        ("CC BY-NC-SA 4.0", False),
        ("GFDL", False),
        ("Attribution", False),
    ],
)
def test_only_open_licences_are_publishable(license: str, allowed: bool) -> None:
    assert publishable(license) is allowed


def _manifest(tmp_path: Path, **changes: str) -> Path:
    entry = {
        "id": "x",
        "object": "An ostracon",
        "technique": "ink",
        "file_url": "https://example.org/x.jpg",
        "sha1": "0" * 40,
        "author": "Someone",
        "license": "CC0",
    } | changes
    lines = ["[[photo]]", *(f'{key} = "{value}"' for key, value in entry.items())]
    path = tmp_path / "photos.toml"
    path.write_text("\n".join([*lines, "crop = [0, 0, 10, 10]", ""]), encoding="utf-8")
    return path


def test_a_non_commercial_photograph_is_refused(tmp_path: Path) -> None:
    with pytest.raises(FigureError, match="publishable"):
        load_photos(_manifest(tmp_path, license="CC BY-NC 4.0"))


def test_an_unknown_technique_is_refused(tmp_path: Path) -> None:
    with pytest.raises(FigureError, match="technique"):
        load_photos(_manifest(tmp_path, technique="papyrus"))


def test_every_photograph_is_vendored() -> None:
    # Fails until `python -m ktavik_synth.figure vendor` has been run and its crops committed.
    missing = [photo.id for photo in load_photos(REPO / MANIFEST) if not photo.path.is_file()]
    assert missing == []


# --- Cropping ------------------------------------------------------------------


def _original() -> bytes:
    """A 400 x 1000 image: black above y = 500, white below."""
    image = Image.new("RGB", (400, 1000), "white")
    image.paste((0, 0, 0), (0, 0, 400, 500))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _photo(tmp_path: Path, data: bytes, box: tuple[int, int, int, int]) -> PhotoSpec:
    return PhotoSpec(
        id="x",
        object="An ostracon",
        technique="ink",
        file_url="https://example.org/x.png",
        sha1=hashlib.sha1(data).hexdigest(),
        author="Someone",
        license="CC0",
        crop=box,
        path=tmp_path / "photos" / "x.png",
    )


def test_a_different_original_is_refused(tmp_path: Path) -> None:
    data = _original()
    photo = replace(_photo(tmp_path, data, (0, 0, 10, 10)), sha1="0" * 40)
    with pytest.raises(FigureError, match="SHA-1"):
        crop(photo, fetch=lambda url: data)


def test_the_crop_is_the_box_of_the_original(tmp_path: Path) -> None:
    data = _original()
    line = crop(_photo(tmp_path, data, (0, 450, 200, 550)), fetch=lambda url: data)
    assert line.size == (200, 100)
    assert line.getpixel((0, 0)) == (0, 0, 0)  # above the edge at y = 500
    assert line.getpixel((0, 99)) == (255, 255, 255)  # below it


def test_a_tall_crop_is_scaled_down(tmp_path: Path) -> None:
    data = _original()
    line = crop(_photo(tmp_path, data, (0, 0, 200, 800)), fetch=lambda url: data)
    assert line.height == CROP_HEIGHT
    assert line.width == round(200 * CROP_HEIGHT / 800)


# --- Choosing samples: your piece -----------------------------------------------


@pytest.mark.parametrize("technique", TECHNIQUES)
def test_samples_match_the_technique_and_length(technique: Technique) -> None:
    picked = matching_samples(technique, 3, TEXTS, _specs(), run_seed=7, min_letters=8)
    assert len(picked) == 3
    for _, sample in picked:
        assert sample.technique == technique
        assert 8 <= _letters(sample.label) <= 24


def test_each_sample_is_the_one_its_index_draws() -> None:
    for index, sample in matching_samples("ink", 2, TEXTS, _specs(), run_seed=7):
        again = make_sample(7, index, TEXTS, _specs())
        assert sample.image.tobytes() == again.image.tobytes()


def test_samples_are_the_first_that_qualify() -> None:
    picked = matching_samples("carving", 3, TEXTS, _specs(), run_seed=7, min_letters=8)
    indices = [index for index, _ in picked]
    assert indices == sorted(set(indices))
    # Every index skipped on the way to the last one must fail the test.
    for index in set(range(indices[-1])) - set(indices):
        sample = make_sample(7, index, TEXTS, _specs())
        assert sample.technique != "carving" or not 8 <= _letters(sample.label) <= 24


def test_an_impossible_request_gives_up() -> None:
    # No line of these two verses has 500 letters.
    with pytest.raises(FigureError):
        matching_samples("ink", 1, TEXTS, _specs(), min_letters=500, max_letters=600, limit=50)


# --- Drawing -------------------------------------------------------------------


def test_the_figure_is_drawn(tmp_path: Path) -> None:
    photo = _photo(tmp_path, b"", (0, 0, 10, 10))
    photo.path.parent.mkdir(parents=True)
    Image.new("RGB", (300, 60), (180, 140, 100)).save(photo.path)
    sample = make_sample(7, 0, TEXTS, _specs())
    out = tmp_path / "figure.png"
    draw([(photo, 0, sample), (photo, 0, sample)], out)
    with Image.open(out) as figure:
        assert figure.width > figure.height
