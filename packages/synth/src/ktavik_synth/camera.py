"""Photograph a finished image: the last layer of any real picture of an inscription.

The generator stops at the object: surface, writing and damage. How the picture was taken is
left to training. The dataloader calls photograph() on every image in every epoch, with an RNG
seeded by epoch_seed(), so one inscription is photographed differently each time, and what the
model saw in any epoch can still be drawn again exactly.

The effects run in the order light takes: the camera's angle to the surface, then the lens,
then the exposure and the sensor, then the JPEG encoder. None changes the label, and the
perspective works inside a margin, so no letter is pushed out of the frame.
"""

import hashlib
import io
import random
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter, ImageOps


@dataclass(frozen=True)
class Camera:
    """How far a photograph may stray from a flat, sharp, clean scan. Drawn uniformly."""

    tilt: float = 0.08  # each corner moves by up to this share of the image height
    blur: float = 1.2  # Gaussian blur radius, up to this many pixels
    exposure: float = 0.15  # brightness, up or down by this share
    contrast: float = 0.20  # contrast, up or down by this share
    white_balance: float = 0.05  # each colour channel's gain, up or down by this share
    noise: float = 0.04  # sensor noise, a standard deviation of up to this share of white
    quality: tuple[int, int] | None = (35, 90)  # JPEG quality range; None for no JPEG


NO_CAMERA = Camera(tilt=0, blur=0, exposure=0, contrast=0, white_balance=0, noise=0, quality=None)
DEFAULT_CAMERA = Camera()


def epoch_seed(run_seed: int, epoch: int, index: int) -> int:
    """The seed of one photograph: one image of a run, in one epoch of training."""
    digest = hashlib.sha256(f"{run_seed}:{epoch}:{index}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def photograph(
    image: Image.Image, rng: random.Random, camera: Camera = DEFAULT_CAMERA
) -> Image.Image:
    """The image as a camera might have taken it, in RGB, a little larger than it was."""
    picture = _tilt(image.convert("RGB"), rng, camera.tilt)
    if camera.blur:
        picture = picture.filter(ImageFilter.GaussianBlur(rng.uniform(0, camera.blur)))

    pixels = np.asarray(picture, dtype=np.float32) / 255
    gain = 1 + rng.uniform(-camera.exposure, camera.exposure)
    contrast = 1 + rng.uniform(-camera.contrast, camera.contrast)
    balance = np.array(
        [1 + rng.uniform(-camera.white_balance, camera.white_balance) for _ in range(3)],
        dtype=np.float32,
    )
    pixels = ((pixels - 0.5) * contrast + 0.5) * gain * balance
    if camera.noise:
        sigma = rng.uniform(0, camera.noise)
        np_rng = np.random.default_rng(rng.getrandbits(64))
        pixels = pixels + np_rng.normal(0, sigma, pixels.shape).astype(np.float32)
    picture = Image.fromarray(np.round(np.clip(pixels, 0, 1) * 255).astype(np.uint8))

    if camera.quality is not None:
        buffer = io.BytesIO()
        picture.save(buffer, format="JPEG", quality=rng.randint(*camera.quality))
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            picture = decoded.convert("RGB")
    return picture


def _tilt(image: Image.Image, rng: random.Random, tilt: float) -> Image.Image:
    """Seen from a little off-centre: each corner moves inwards or outwards, inside a margin."""
    if not tilt:
        return image
    reach = tilt * image.height  # how far a corner may move
    margin = round(reach) + 2
    # The margin is filled with the image's median colour, which is the surface's: ink covers far
    # less than half of any line. So the margin reads as more surface, not as a frame.
    pixels = np.asarray(image).reshape(-1, 3)
    edge = tuple(int(v) for v in np.median(pixels, axis=0))
    padded = ImageOps.expand(image, border=margin, fill=edge)
    w, h = padded.size
    x0, y0, x1, y1 = margin, margin, w - margin, h - margin  # where the image sits
    target: list[tuple[float, float]] = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    source = [(x + rng.uniform(-reach, reach), y + rng.uniform(-reach, reach)) for x, y in target]
    return padded.transform(
        (w, h),
        Image.Transform.PERSPECTIVE,
        _perspective_coefficients(target, source),
        Image.Resampling.BICUBIC,
        fillcolor=edge,
    )


def _perspective_coefficients(
    target: list[tuple[float, float]], source: list[tuple[float, float]]
) -> tuple[float, ...]:
    """The eight numbers Pillow wants: for each output pixel, where to read in the input.

    Pillow maps an output point (x, y) to the input point
    ((a x + b y + c) / (g x + h y + 1), (d x + e y + f) / (g x + h y + 1)).
    Four point pairs give eight equations for the eight unknowns.
    """
    rows = []
    values = []
    for (x, y), (u, v) in zip(target, source, strict=True):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        values += [u, v]
    solution = np.linalg.solve(np.array(rows, dtype=np.float64), np.array(values))
    return tuple(float(c) for c in solution)
