"""Bend a letter, as if another hand had written it.

A font draws a letter in one shape only, so eight fonts teach the network eight mems. A real
inscription is a ninth. Every training crop is therefore bent at random, differently in every
epoch: it leans, it is stretched, and its strokes wobble.

The limit is the label. A letter may be bent only as far as a hand could write it: bent too far,
the strokes of a mem run together into a nun, and the network is taught that a nun is a mem.
Nothing is mirrored either, because no hand in our inscriptions writes that way.

The new picture is made backwards. For each of its pixels, read_from() says which point of the old
picture to read. Going forwards, moving each old pixel to its new place, would leave holes where
no pixel lands.
"""

import random

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.nn.functional import grid_sample, interpolate

# The most a letter is bent at strength 1. Points are measured from the middle of the picture,
# which is 0, to its edges, which are -1 and 1.
SLANT = 0.3  # leaning: a point at the top moves sideways by up to this much, the bottom opposite
STRETCH = 0.25  # width and height: each up or down by up to this share
WOBBLE = 0.12  # each stroke strays by up to this much from where the font put it
KNOTS = 4  # the wobble is drawn at 4x4 points and runs smoothly between them


def bend_letter(picture: Image.Image, rng: random.Random, strength: float = 1.0) -> Image.Image:
    """The picture in RGB, its letter bent at random; at strength 0, the picture as it was."""
    if not strength:
        return picture
    slant = strength * rng.uniform(-SLANT, SLANT)
    width = 1 + strength * rng.uniform(-STRETCH, STRETCH)
    height = 1 + strength * rng.uniform(-STRETCH, STRETCH)
    knots = [strength * rng.uniform(-WOBBLE, WOBBLE) for _ in range(2 * KNOTS * KNOTS)]

    size = (picture.height, picture.width)
    grid = torch.tensor(knots).view(1, 2, KNOTS, KNOTS)
    wobble_x, wobble_y = interpolate(grid, size, mode="bicubic", align_corners=True)[0]
    down, across = (torch.linspace(-1, 1, length) for length in size)
    y, x = torch.meshgrid(down, across, indexing="ij")
    points = torch.stack(read_from(x, y, slant, width, height, wobble_x, wobble_y), dim=-1)

    pixels = torch.from_numpy(np.array(picture.convert("RGB"), dtype=np.float32)).permute(2, 0, 1)
    # Points outside the picture read its nearest edge, which is more of the same surface.
    bent = grid_sample(pixels[None], points[None], padding_mode="border", align_corners=True)[0]
    return Image.fromarray(bent.round().clamp(0, 255).byte().permute(1, 2, 0).numpy())


def read_from(
    x: Tensor,
    y: Tensor,
    slant: float,
    width: float,
    height: float,
    wobble_x: Tensor,
    wobble_y: Tensor,
) -> tuple[Tensor, Tensor]:
    """For each point (x, y) of the new picture, the point of the old picture to read.

    The contract, which tests/test_hands.py checks:

    - x runs from -1 at the left to 1 at the right, y from -1 at the top to 1 at the bottom.
    - Stretching divides: in a letter twice as wide, the point at 0.8 shows what was at 0.4. So x
      is divided by width, and y by height.
    - Leaning adds slant times y to x. The middle row stays, and the top and the bottom move in
      opposite directions; a positive slant leans to the right.
    - The wobble is added last: wobble_x to x, and wobble_y to y.
    """
    from_x = x / width + slant * y + wobble_x
    from_y = y / height + wobble_y
    return from_x, from_y
