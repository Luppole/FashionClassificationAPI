"""Runs the trained network with NumPy alone, so the server doesn't need TensorFlow."""
import io
import json
import zipfile
from pathlib import Path

import h5py
import numpy as np

CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker",
           "Bag", "Ankle boot"]
SHOES = [CLASSES.index(name) for name in ("Sandal", "Sneaker", "Ankle boot")]
SURE_OF_SHOE = 0.7
MODEL_FILE = Path(__file__).with_name("model.keras")


def conv2d(x, kernel, bias):
    """Slide every filter over every position. `x` is (images, height, width, channels)."""
    windows = np.lib.stride_tricks.sliding_window_view(x, kernel.shape[:2], axis=(1, 2))
    # windows: images, rows, columns, channels, kernel rows, kernel columns
    return np.tensordot(windows, kernel, axes=([4, 5, 3], [0, 1, 2])) + bias


def max_pool(x, size):
    """Keep the largest value of each `size` by `size` square."""
    rows, columns = x.shape[1] // size, x.shape[2] // size
    x = x[:, :rows * size, :columns * size]
    return x.reshape(len(x), rows, size, columns, size, -1).max(axis=(2, 4))


def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


ACTIVATIONS = {"linear": lambda x: x, "relu": lambda x: np.maximum(x, 0), "softmax": softmax}


def better_mirrored(normal, mirrored):
    shoe = mirrored[:, SHOES].max(axis=1)
    return (shoe > SURE_OF_SHOE) & (shoe > normal[:, SHOES].max(axis=1))


class Classifier:
    """The network in a .keras file: a zip with the layers as JSON and the weights as HDF5."""

    def __init__(self, path=MODEL_FILE):
        with zipfile.ZipFile(path) as archive:
            layers = json.loads(archive.read("config.json"))["config"]["layers"]
            weights = io.BytesIO(archive.read("model.weights.h5"))
        self.steps = []
        with h5py.File(weights, "r") as saved:
            for layer in layers:
                kind, config = layer["class_name"], layer["config"]
                if kind in ("Conv2D", "Dense"):
                    stored = saved["layers"][config["name"]]["vars"]
                    kernel, bias = stored["0"][()], stored["1"][()]
                    self.steps.append((kind, (kernel, bias, ACTIVATIONS[config["activation"]])))
                elif kind == "MaxPooling2D":
                    self.steps.append((kind, config["pool_size"][0]))
                elif kind == "Flatten":
                    self.steps.append((kind, None))
                elif kind != "InputLayer":
                    raise ValueError(f"I can't run a {kind} layer")

    def predict(self, images):
        """Chances for each class, for images of 28 by 28 with values from 0 to 1."""
        return softmax(self.evidence(images))

    def evidence(self, images):
        """What the last layer adds up for each class, before it is turned into chances."""
        x = np.asarray(images, dtype=np.float32).reshape(-1, 28, 28, 1)
        for kind, setting in self.steps:
            if kind == "Flatten":
                x = x.reshape(len(x), -1)
            elif kind == "MaxPooling2D":
                x = max_pool(x, setting)
            else:
                kernel, bias, activation = setting
                x = conv2d(x, kernel, bias) if kind == "Conv2D" else x @ kernel + bias
                if activation is not softmax:
                    x = activation(x)
        return x

    def predict_both_ways(self, images):
        """Like `predict`, but shoes may point either way.

        Every shoe it learned from points left. One that points right looks like a bag to it,
        so the mirrored picture counts when that one is clearly a shoe.
        """
        images = np.asarray(images, dtype=np.float32).reshape(-1, 28, 28)
        normal, mirrored = self.predict(images), self.predict(images[:, :, ::-1])
        return np.where(better_mirrored(normal, mirrored)[:, None], mirrored, normal)

    def classify(self, image):
        """[(class, chance)] for one image, most likely first."""
        chances = self.predict_both_ways(image)[0]
        return [(CLASSES[i], float(chances[i])) for i in np.argsort(-chances)]
