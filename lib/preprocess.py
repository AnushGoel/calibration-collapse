"""Turn an arbitrary upload into the input every model here was trained on.

All three detectors were trained on CIFAKE: 32x32 RGB, pixel values / 255. An
upload is a photo of any size, mode and orientation, so it has to be reduced to
that - and HOW it is reduced turns out to decide the verdict.

Measured on the 256 gallery images (synthetic half), each enlarged to 512 px and
then reduced back the way an upload is, scored by the BaselineCNN at tau = 0.5:

    reduction filter        AI images still called AI
    BILINEAR (old app)                46.1%
    BICUBIC                           67.2%
    LANCZOS (this module)             75.0%
    LANCZOS + mirrored copy           77.3%
    original 32x32, no resizing       96.1%

No filter flagged a real photograph at that threshold (0 of 128). Smoothing does
not invent AI evidence; it erases it. LANCZOS keeps the most of the fine texture
the detectors rely on, so it is the reduction used here.
"""
from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageOps

SIZE = 32
FILTER = Image.LANCZOS


class UploadError(ValueError):
    """The bytes could not be read as an image."""


def load(data: bytes) -> Image.Image:
    """Decode, apply EXIF orientation, and flatten to RGB on white."""
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception as exc:                       # Pillow raises many types here
        raise UploadError(f"not a readable image ({type(exc).__name__})") from exc
    img = ImageOps.exif_transpose(img)              # phone photos are often stored sideways
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        # convert("RGB") would drop alpha and expose whatever colour sits under it,
        # often black; composite on white so a transparent PNG looks as it displays
        rgba = img.convert("RGBA")
        flat = Image.new("RGB", rgba.size, (255, 255, 255))
        flat.paste(rgba, mask=rgba.getchannel("A"))
        return flat
    return img.convert("RGB")


def square_box(w: int, h: int) -> tuple[int, int, int, int]:
    """Largest centred square. CIFAKE is square; squashing a 3:2 photo into a
    square distorts every shape in it, and nothing in training looked like that."""
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    return left, top, left + s, top + s


def reduce(img: Image.Image, crop: bool = True) -> Image.Image:
    """The 32x32 image the models actually see.

    Crop first, then resize: resize(box=...) lets the filter's tails sample pixels
    outside the box, so part of the discarded border would leak into the edges.
    """
    if crop:
        img = img.crop(square_box(*img.size))
    return img.resize((SIZE, SIZE), FILTER)


def to_array(small: Image.Image) -> np.ndarray:
    """(1, 3, 32, 32) float32 in [0, 1] - the shared contract of lib/detectors.py."""
    a = np.asarray(small.convert("RGB"), dtype=np.float32) / 255.0
    return a.transpose(2, 0, 1)[None].copy()


def prepare(data: bytes, crop: bool = True) -> tuple[Image.Image, Image.Image, np.ndarray]:
    """bytes -> (display image, 32x32 image, model input)."""
    img = load(data)
    small = reduce(img, crop)
    return img, small, to_array(small)
