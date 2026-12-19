"""The figure that sets synthetic samples beside photographs of real inscriptions.

    uv run python -m ktavik_synth.figure vendor   # once: crop the photographs into the repo
    uv run python -m ktavik_synth.figure draw     # draw docs/assets/synthetic-vs-real.png

Each row pairs one photograph with one sample written the same way, ink with ink and carving
with carving, so the eye compares like with like and can see where the gap between them lies.

Both halves can be drawn again from the repository alone. The photographs are listed in
docs/figures/real/photos.toml, each with its licence, the SHA-1 of its original and the box
cropped from it (ADR-0007). The samples are not read from data/runs/run-001, which only DVC
holds: they are drawn again from run-001's seed and their index, which gives the same image.
"""

import argparse
import hashlib
import io
import re
import tomllib
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files only; no window, on any machine

import matplotlib.pyplot as plt
from PIL import Image, ImageChops, ImageOps

from ktavik_synth.corpus import Verse, verses
from ktavik_synth.degrade import TECHNIQUES, Technique
from ktavik_synth.fonts import FontSpec, fonts_in_use
from ktavik_synth.sample import Sample, make_sample

PHOTOS_DIR = Path("docs") / "figures" / "real"
MANIFEST = PHOTOS_DIR / "photos.toml"
FIGURE = Path("docs") / "assets" / "synthetic-vs-real.png"

RUN_SEED = 1  # run-001's seed, from configs/run-001.toml
CORE_FONTS = "core"  # run-001's fonts
CROP_HEIGHT = 256  # crops taller than this are scaled down, to keep the repository small
USER_AGENT = "ktavik-figure/0.1 (https://github.com/Avi-Kohen/Ktavik)"

# ADR-0007: public domain, CC0, CC BY and CC BY-SA. Anything with NC or ND terms is left out,
# and so is anything this pattern does not name, such as a bare "Attribution".
_PUBLISHABLE = re.compile(r"Public domain|CC0|CC BY(-SA)? \d\.\d")


class FigureError(Exception):
    """A photograph, or its manifest entry, is not what the figure can publish."""


@dataclass(frozen=True)
class PhotoSpec:
    """One [[photo]] entry of the manifest."""

    id: str
    object: str
    technique: Technique
    file_url: str
    sha1: str
    author: str
    license: str
    crop: tuple[int, int, int, int]
    path: Path  # where the vendored crop lives


def publishable(license: str) -> bool:
    """Whether a photograph under this licence may appear in the figure (ADR-0007)."""
    return _PUBLISHABLE.fullmatch(license) is not None


def load_photos(path: Path = MANIFEST) -> list[PhotoSpec]:
    """Read the manifest, refusing any entry the figure cannot honestly publish."""
    with path.open("rb") as f:
        data = tomllib.load(f)

    photos: list[PhotoSpec] = []
    for entry in data["photo"]:
        photo_id = entry["id"]
        if not publishable(entry["license"]):
            raise FigureError(f"{photo_id}: {entry['license']!r} is not a publishable licence")
        if entry["technique"] not in TECHNIQUES:
            raise FigureError(f"{photo_id}: unknown technique {entry['technique']!r}")
        left, top, right, bottom = entry["crop"]
        if not (0 <= left < right and 0 <= top < bottom):
            raise FigureError(f"{photo_id}: crop {entry['crop']} is not a box")
        if any(photo.id == photo_id for photo in photos):
            raise FigureError(f"{photo_id}: listed twice")
        photos.append(
            PhotoSpec(
                id=photo_id,
                object=entry["object"],
                technique=entry["technique"],
                file_url=entry["file_url"],
                sha1=entry["sha1"],
                author=entry["author"],
                license=entry["license"],
                crop=(left, top, right, bottom),
                path=path.parent / "photos" / f"{photo_id}.png",
            )
        )
    return photos


def download(url: str) -> bytes:
    """The bytes at a URL. Wikimedia asks every client to name itself, so this one does."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        data: bytes = response.read()
    return data


def crop(photo: PhotoSpec, fetch: Callable[[str], bytes] = download) -> Image.Image:
    """Fetch a photograph's original, check it is the file the manifest names, and crop it."""
    data = fetch(photo.file_url)
    digest = hashlib.sha1(data).hexdigest()  # Commons identifies files by SHA-1
    if digest != photo.sha1:
        raise FigureError(f"{photo.id}: SHA-1 {digest} does not match the manifest")

    # Rotate as the EXIF says first: the crop box is measured on the photograph as Commons
    # shows it, and that is how Commons shows it.
    original = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    line = original.crop(photo.crop)
    if line.height > CROP_HEIGHT:
        width = round(line.width * CROP_HEIGHT / line.height)
        line = line.resize((width, CROP_HEIGHT), Image.Resampling.LANCZOS)
    return line


def vendor(photos: Sequence[PhotoSpec], check: bool = False) -> None:
    """Write every crop into the repository, or with check, confirm the ones there are right.

    The check compares pixels, not bytes: two builds of zlib can compress one image into two
    different PNG files.
    """
    for photo in photos:
        line = crop(photo)
        if not check:
            photo.path.parent.mkdir(parents=True, exist_ok=True)
            line.save(photo.path)
            print(f"{photo.id}: wrote {photo.path} ({line.width} x {line.height})")
            continue
        with Image.open(photo.path) as vendored:
            same = ImageChops.difference(vendored.convert("RGB"), line).getbbox() is None
        if not same:
            raise FigureError(f"{photo.id}: {photo.path} is not the crop of its original")
        print(f"{photo.id}: matches its original")


def matching_samples(
    technique: Technique,
    count: int,
    texts: Sequence[Verse],
    specs: Sequence[FontSpec],
    run_seed: int = RUN_SEED,
    min_letters: int = 12,
    max_letters: int = 24,
    limit: int = 1000,
) -> list[tuple[int, Sample]]:
    """The first count samples of the run written with technique, each with its index.

    A sample qualifies if it is drawn with the technique and its line holds from min_letters
    to max_letters letters, both included. A letter made unreadable ("?") counts, a space does
    not. A line of one short word says little next to a photograph, and a line of forty
    letters is drawn so thin beside it that its letters cannot be seen. Samples are taken in
    index order, the lowest first, so the same arguments always pick the same samples.

    Give up with a FigureError once limit indices have been looked at without finding
    count samples, rather than search for ever.
    """
    found: list[tuple[int, Sample]] = []
    for index in range(limit):
        sample = make_sample(run_seed, index, texts, specs)
        letters = len(sample.label.replace(" ", ""))
        if sample.technique == technique and min_letters <= letters <= max_letters:
            found.append((index, sample))
            if len(found) == count:
                return found
    raise FigureError(f"found {len(found)} of {count} {technique} samples in {limit} images")


def draw(rows: Sequence[tuple[PhotoSpec, int, Sample]], out: Path = FIGURE) -> None:
    """Draw one row per photograph: the photograph on the left, its synthetic pair on the right."""
    fig = plt.figure(figsize=(9, 1.3 * len(rows) + 0.8), layout="constrained")
    real_side, synthetic_side = fig.subfigures(1, 2, squeeze=False)[0]
    real_side.suptitle("Photograph", fontsize=10, weight="bold", x=0.02, ha="left")
    synthetic_side.suptitle("Synthetic", fontsize=10, weight="bold", x=0.02, ha="left")
    real_axes = real_side.subplots(len(rows), 1, squeeze=False)[:, 0]
    synthetic_axes = synthetic_side.subplots(len(rows), 1, squeeze=False)[:, 0]

    for (photo, index, sample), real_ax, synthetic_ax in zip(
        rows, real_axes, synthetic_axes, strict=True
    ):
        with Image.open(photo.path) as real:
            real_ax.imshow(real.convert("RGB"))
        synthetic_ax.imshow(sample.image.convert("RGB"))
        real_ax.set_title(photo.object, fontsize=8, loc="left")
        synthetic_ax.set_title(f"run-001, image {index}", fontsize=8, loc="left")
        real_ax.set_axis_off()
        synthetic_ax.set_axis_off()

    credits = "; ".join(sorted({f"{photo.author}, {photo.license}" for photo, _, _ in rows}))
    fig.supxlabel(f"Photographs: {credits}, via Wikimedia Commons.", fontsize=7)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)  # 1350 px wide, under the 1 MB pre-commit limit
    plt.close(fig)


def pair(photos: Sequence[PhotoSpec]) -> list[tuple[PhotoSpec, int, Sample]]:
    """Give each photograph its own synthetic sample, written the same way."""
    texts = list(verses())
    specs = [spec for spec in fonts_in_use() if spec.group == CORE_FONTS]
    picked: dict[Technique, list[tuple[int, Sample]]] = {}
    for technique in TECHNIQUES:
        wanted = sum(photo.technique == technique for photo in photos)
        picked[technique] = matching_samples(technique, wanted, texts, specs)
    return [(photo, *picked[photo.technique].pop(0)) for photo in photos]


def main() -> None:
    parser = argparse.ArgumentParser(description="The synthetic-versus-real figure.")
    commands = parser.add_subparsers(dest="command", required=True)
    vendor_parser = commands.add_parser("vendor", help="crop the photographs into the repo")
    vendor_parser.add_argument(
        "--check", action="store_true", help="confirm the crops instead of writing them"
    )
    draw_parser = commands.add_parser("draw", help="draw the figure")
    draw_parser.add_argument("out", type=Path, nargs="?", default=FIGURE)
    args = parser.parse_args()

    photos = load_photos()
    if args.command == "vendor":
        vendor(photos, check=args.check)
    else:
        draw(pair(photos), args.out)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
