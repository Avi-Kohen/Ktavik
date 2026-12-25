"""Feed glyph crops to the network: which crop comes next, and what the network sees of it.

A run of ktavik_synth.glyphs is a folder of 64x64 crops and a labels.jsonl. Training needs more
than reading them:

- the sampler picks which crop comes next. Letters are as unequal here as in the Bible, about 22
  yods for each tet, so a balanced epoch draws every letter about as often as any other;
- the letter can be bent, as if another hand had written it (ktavik_models.hands);
- the camera then photographs the crop again, differently in every epoch. A tet drawn several
  times in one epoch is the same photograph each time, so rare letters still need many crops;
- the result becomes the tensor a network pretrained on ImageNet expects.

Validation and test crops are photographed too, as real ones will be, but always the same way,
so that two epochs are scored on the same pictures. Only crops cut from a real photograph
(ktavik_synth.photographs) are left as they are.

    uv run python -m ktavik_models.crops data/runs/glyphs-001 --sheet crops.png

prints how often each letter comes up in one epoch, with balancing and without, and draws what
the network sees of the rarest letters.
"""

import argparse
import json
import random
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from ktavik_synth.camera import DEFAULT_CAMERA, NO_CAMERA, Camera, epoch_seed, photograph
from ktavik_synth.glyphs import CROP_SIZE, LETTERS, letter_name
from ktavik_synth.split import SPLITS, Split
from PIL import Image
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, RandomSampler, WeightedRandomSampler

from ktavik_models.hands import bend_letter

CLASSES = {letter: index for index, letter in enumerate(LETTERS)}  # a letter's class, 0 to 21

# The mean and spread of ImageNet's red, green and blue. The pretrained network only ever saw
# pictures shifted and scaled by these, so ours are too.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class GlyphCrops(Dataset[tuple[Tensor, int]]):
    """One split of a run of crops: item i is a photographed crop and the class of its letter.

    without leaves out every crop drawn in that font, and only leaves out every other font's:
    together they train a network on seven hands and test it on the eighth. bend is how strongly
    each letter is bent before it is photographed; 0 leaves it as its font drew it.
    """

    def __init__(
        self,
        run: Path,
        split: Split,
        seed: int = 0,
        camera: Camera = DEFAULT_CAMERA,
        without: str | None = None,
        only: str | None = None,
        bend: float = 0.0,
    ) -> None:
        with (run / "labels.jsonl").open(encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        # Each crop keeps its row number in the run: it seeds the crop's photographs.
        self.rows = [
            (i, row)
            for i, row in enumerate(rows)
            if row["split"] == split and row["font"] != without and only in (None, row["font"])
        ]
        if not self.rows:
            raise ValueError(f"{run} has no {split} crops")
        self.targets = [CLASSES[row["letter"]] for _, row in self.rows]
        self.run = run
        self.split = split
        self.seed = seed
        self.camera = camera
        self.bend = bend
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Photograph the training crops anew. Call it before iterating over a loader, whose
        workers copy the dataset when the iteration starts."""
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.rows)

    def picture(self, index: int) -> Image.Image:
        """The crop as this epoch's camera took it, in RGB, at the size it was cut."""
        number, row = self.rows[index]
        epoch = self.epoch if self.split == "train" else 0
        rng = random.Random(epoch_seed(self.seed, epoch, number))
        # A crop of a real photograph has been through a camera; ours would blur it twice.
        camera = NO_CAMERA if row.get("photographed") else self.camera
        with Image.open(self.run / row["file"]) as crop:
            photo = photograph(bend_letter(crop, rng, self.bend), rng, camera)
        # The camera adds a margin of flat colour for the tilt; cut it off, so that the letter
        # stays the size it was.
        left, top = (photo.width - CROP_SIZE) // 2, (photo.height - CROP_SIZE) // 2
        return photo.crop((left, top, left + CROP_SIZE, top + CROP_SIZE))

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        return to_tensor(self.picture(index)), self.targets[index]


def to_tensor(picture: Image.Image) -> Tensor:
    """An RGB picture as the network takes it: channels first, on ImageNet's scale."""
    pixels = np.asarray(picture, dtype=np.float32) / 255
    scaled = (pixels - np.array(IMAGENET_MEAN)) / np.array(IMAGENET_STD)
    return torch.from_numpy(scaled.astype(np.float32).transpose(2, 0, 1))


def sampling_weights(targets: Sequence[int]) -> list[float]:
    """How likely each crop is to be drawn next, so that every letter is drawn equally often.

    The contract, which tests/test_crops.py checks:

    - One weight per crop, in the order of targets, which holds each crop's class.
    - Crops of the same letter weigh the same.
    - The weights of all crops of one letter add up to 1, whichever letter it is. So the letters
      are equally likely, and a crop of a rare letter is likelier than one of a common letter.
    """
    crops_of = Counter(targets)
    return [1 / crops_of[target] for target in targets]


def train_loader(
    crops: GlyphCrops, batch_size: int, balanced: bool, seed: int = 0, workers: int = 0
) -> DataLoader[tuple[Tensor, int]]:
    """Batches of training crops in random order, as many crops in an epoch as the split holds.

    balanced is the switch: on, every letter comes up about equally often, rare ones by being
    drawn again and again; off, every crop comes up exactly once, as unequal as the text is.
    """
    generator = torch.Generator().manual_seed(seed)
    sampler: WeightedRandomSampler | RandomSampler
    if balanced:
        weights = sampling_weights(crops.targets)
        sampler = WeightedRandomSampler(weights, num_samples=len(crops), generator=generator)
    else:
        sampler = RandomSampler(crops, generator=generator)
    return DataLoader(crops, batch_size=batch_size, sampler=sampler, num_workers=workers)


def epoch_table(crops: GlyphCrops, seed: int = 0) -> str:
    """How often each letter comes up in one epoch, without balancing and with it."""
    counts = []
    for balanced in (False, True):
        sampler = train_loader(crops, 1, balanced, seed).sampler
        counts.append(Counter(crops.targets[index] for index in sampler))
    lines = [f"{'letter':<8}{'as it is':>12}{'balanced':>12}"]
    for letter, target in CLASSES.items():
        lines.append(f"{letter_name(letter):<8}{counts[0][target]:>12}{counts[1][target]:>12}")
    return "\n".join(lines)


def draw_sheet(crops: GlyphCrops, out: Path, letters: int = 4, epochs: int = 8) -> None:
    """What the network sees: one crop of each of the rarest letters, a column for each epoch."""
    rarest = [target for target, _ in Counter(crops.targets).most_common()[::-1][:letters]]
    zoom, gap = 2 * CROP_SIZE, 4
    size = (epochs * (zoom + gap) - gap, len(rarest) * (zoom + gap) - gap)
    sheet = Image.new("RGB", size, "white")
    for column in range(epochs):
        crops.set_epoch(column)
        for row, target in enumerate(rarest):
            picture = crops.picture(crops.targets.index(target))
            corner = (column * (zoom + gap), row * (zoom + gap))
            sheet.paste(picture.resize((zoom, zoom), Image.Resampling.NEAREST), corner)
    sheet.save(out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Show what one epoch of a run of crops holds.")
    parser.add_argument("run", type=Path, help="a run of ktavik_synth.glyphs")
    parser.add_argument("--sheet", type=Path, help="also draw the rarest letters to this image")
    parser.add_argument("--bend", type=float, default=0.0, help="bend the letters this strongly")
    args = parser.parse_args()
    for split in SPLITS:
        print(f"{split}: {len(GlyphCrops(args.run, split))} crops")
    crops = GlyphCrops(args.run, "train", bend=args.bend)
    print(epoch_table(crops))
    if args.sheet:
        draw_sheet(crops, args.sheet)
        print(f"Wrote {args.sheet}")


if __name__ == "__main__":
    main()
