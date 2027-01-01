"""Finds which parts of a picture decided, by covering it bit by bit.

When a part is covered and the network is less sure of a class, that part spoke for the class.
"""
import numpy as np

from model import CLASSES, better_mirrored, softmax

PATCH = 7
STEP = 2


def parts(classifier, image):
    """{class: 28 by 28 numbers}, from 1 (speaks for the class) to -1 (speaks against it)."""
    image = np.asarray(image, dtype=np.float32)
    seen = np.stack([image, image[:, ::-1]])
    first = classifier.evidence(seen)
    chances = softmax(first)
    turned = int(better_mirrored(chances[:1], chances[1:])[0])
    image, whole = seen[turned], lead(first[turned])

    places = covers(image.shape)
    covered = np.where(places, 0, image)
    lost = whole - lead(classifier.evidence(covered))  # a row for each place, a column each class
    lost[~(covered != image).any(axis=(1, 2))] = 0

    maps = {}
    for column, name in enumerate(CLASSES):
        found = np.tensordot(lost[:, column], places, axes=1) / places.sum(axis=0)
        largest = np.abs(found).max()
        found = found / largest if largest else found
        maps[name] = found[:, ::-1] if turned else found
    return maps


def lead(evidence):
    """How far each class is ahead of all the others together.

    Chances don't work here: near 100% they hardly move, whatever you cover.
    """
    others = np.stack([np.delete(evidence, i, axis=-1) for i in range(evidence.shape[-1])], axis=-1)
    top = others.max(axis=-2, keepdims=True)
    return evidence - (top[..., 0, :] + np.log(np.exp(others - top).sum(axis=-2)))


def covers(shape):
    """A mask for each place of the patch. It also hangs over the edge, to reach the border."""
    rows, columns = np.ogrid[:shape[0], :shape[1]]
    starts = [range(-PATCH + STEP, side, STEP) for side in shape]
    return np.array([(rows >= r) & (rows < r + PATCH) & (columns >= c) & (columns < c + PATCH)
                     for r in starts[0] for c in starts[1]])
