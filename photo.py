"""Turns a photo into what the network was trained on.

Fashion-MNIST was made from shop photos: the item alone on a black background, in gray, with
light and dark swapped, 28 pixels on the longest side. A normal photo has to look like that too.
"""
import io

import numpy as np
from PIL import Image, ImageFilter, ImageOps, UnidentifiedImageError

SIZE = 28
WORK_SIZE = 400
MAX_PIXELS = 50_000_000
BACKGROUND_DISTANCE = 32


class PhotoError(ValueError):
    """The file can't be used, with a reason to show to the person who sent it."""


def load(data):
    try:
        image = Image.open(io.BytesIO(data))
        if image.width * image.height > MAX_PIXELS:
            raise PhotoError("That picture is too large.")
        return ImageOps.exif_transpose(image).convert("RGBA")
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as error:
        raise PhotoError("That file is not a picture I can read.") from error


def prepare(image):
    """The item on black, 28 by 28, with values from 0 to 1."""
    image = image.copy()
    image.thumbnail((WORK_SIZE, WORK_SIZE))
    pixels = np.asarray(image, dtype=np.float32)
    colors, alpha = pixels[..., :3], pixels[..., 3] / 255

    if alpha.min() < 0.5:  # already cut out
        mask, background = alpha, 255.0
    else:
        mask, background = separate(colors)
    gray = np.asarray(Image.fromarray(colors.astype(np.uint8)).convert("L"), dtype=np.float32)
    value = (255 - gray if background > 127 else gray) * mask

    rows, columns = np.where(mask > 0.5)
    if len(rows) < mask.size * 0.005:
        raise PhotoError("I can't see an item in that picture. Use a plain background.")
    value = value[rows.min():rows.max() + 1, columns.min():columns.max() + 1]

    item = Image.fromarray(value.clip(0, 255).astype(np.uint8))
    scale = SIZE / max(item.size)
    item = item.resize([max(1, round(side * scale)) for side in item.size], Image.LANCZOS)
    canvas = Image.new("L", (SIZE, SIZE))
    canvas.paste(item, ((SIZE - item.width) // 2, (SIZE - item.height) // 2))
    return np.asarray(canvas, dtype=np.float32) / 255


def separate(colors):
    """Split the item from a plain background, using the color around the edge."""
    edge = np.concatenate([colors[0], colors[-1], colors[:, 0], colors[:, -1]])
    background = np.median(edge, axis=0)
    distance = np.abs(colors - background).max(axis=-1)
    noise = float(np.median(np.abs(edge - background).max(axis=-1)))
    limit = min(BACKGROUND_DISTANCE + noise, 90) if background.mean() > 20 else 4
    found = Image.fromarray(((distance > limit) * 255).astype(np.uint8))
    if min(found.size) > 100:  # drop specks
        found = found.filter(ImageFilter.MedianFilter(5))
    return np.asarray(found, dtype=np.float32) / 255, float(background.mean())
