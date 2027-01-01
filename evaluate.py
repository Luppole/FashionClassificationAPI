"""Measures the network on the 10,000 test pictures of Fashion-MNIST, which it never saw."""
import gzip
import urllib.request
from pathlib import Path

import numpy as np

from model import CLASSES, Classifier

SOURCE = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/"
CACHE = Path(__file__).with_name(".data")


def fetch(name, header):
    path = CACHE / name
    if not path.exists():
        CACHE.mkdir(exist_ok=True)
        urllib.request.urlretrieve(SOURCE + name, path)
    return np.frombuffer(gzip.decompress(path.read_bytes()), np.uint8, offset=header)


def test_set():
    images = fetch("t10k-images-idx3-ubyte.gz", 16).reshape(-1, 28, 28)
    return images, fetch("t10k-labels-idx1-ubyte.gz", 8)


def guess(network, images):
    parts = [network.predict_both_ways(images[i:i + 500] / 255)
             for i in range(0, len(images), 500)]
    return np.concatenate(parts).argmax(axis=1)


def main():
    images, labels = test_set()
    network = Classifier()
    guesses = guess(network, images)
    print(f"Correct: {(guesses == labels).mean():.1%} of {len(labels):,} pictures")
    print(f"Mirrored: {(guess(network, images[:, :, ::-1]) == labels).mean():.1%}\n")
    for i, name in enumerate(CLASSES):
        mine = guesses[labels == i]
        wrong = np.bincount(mine[mine != i], minlength=len(CLASSES))
        print(f"{name:<12} {(mine == i).mean():>6.1%}   most often mistaken for "
              f"{CLASSES[wrong.argmax()]} ({wrong.max() / len(mine):.1%})")


if __name__ == "__main__":
    main()
