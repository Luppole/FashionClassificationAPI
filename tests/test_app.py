import io

import numpy as np
import pytest
from PIL import Image, ImageDraw

from app import create_app
from explain import parts
from model import CLASSES, Classifier, conv2d, max_pool
from photo import PhotoError, load, prepare

TROUSERS = [(150, 60), (250, 60), (262, 340), (212, 340), (200, 130), (188, 340), (138, 340)]


@pytest.fixture(scope="module")
def network():
    return Classifier()


@pytest.fixture(scope="module")
def client(network):
    return create_app(network).test_client()


BOOT = [(110, 60), (230, 60), (230, 200), (350, 270), (360, 330), (105, 330)]


def picture(background, color, mode="RGB", shape=TROUSERS):
    image = Image.new(mode, (400, 400), background)
    ImageDraw.Draw(image).polygon(shape, fill=color)
    return image


def as_file(image, kind="PNG"):
    out = io.BytesIO()
    image.save(out, kind)
    out.seek(0)
    return out


def test_convolution_by_hand():
    x = np.arange(9, dtype=float).reshape(1, 3, 3, 1)
    kernel = np.array([[1, 0], [0, 2]], dtype=float).reshape(2, 2, 1, 1)
    assert conv2d(x, kernel, np.array([1.0]))[0, :, :, 0].tolist() == [[9, 12], [18, 21]]


def test_pooling_drops_the_odd_edge():
    x = np.arange(25).reshape(1, 5, 5, 1)
    assert max_pool(x, 2)[0, :, :, 0].tolist() == [[6, 8], [16, 18]]


def test_chances_add_up_to_one(network):
    chances = network.predict(np.random.default_rng(1).random((3, 28, 28)))
    assert chances.shape == (3, 10)
    assert np.allclose(chances.sum(axis=1), 1)


@pytest.mark.parametrize(("background", "color", "mode"), [
    ("white", "navy", "RGB"), ("#d8d4cc", "#30343a", "RGB"), ("black", "#8899bb", "RGB"),
    ((0, 0, 0, 0), (30, 30, 90, 255), "RGBA"),
])
def test_trousers_on_different_backgrounds(network, background, color, mode):
    image = prepare(load(as_file(picture(background, color, mode)).read()))
    assert image[0, 0] == 0
    assert image.max() > 0.4
    assert network.classify(image)[0][0] == "Trouser"


def test_a_boot_may_point_either_way(network):
    right = prepare(load(as_file(picture("white", "#6b3d1c", shape=BOOT)).read()))
    assert network.classify(right)[0][0] == "Ankle boot"
    assert network.classify(right[:, ::-1])[0][0] == "Ankle boot"


def test_an_empty_picture_is_refused():
    with pytest.raises(PhotoError):
        prepare(Image.new("RGBA", (200, 200), "white"))


def test_api_with_a_form(client):
    answer = client.post("/api", data={"image": (as_file(picture("white", "navy")), "a.png")})
    assert answer.status_code == 200
    assert answer.json["label"] == "Trouser"
    assert sorted(s["label"] for s in answer.json["scores"]) == sorted(CLASSES)
    assert answer.json["seen"].startswith("data:image/png;base64,")


def test_api_with_the_picture_as_the_body(client):
    answer = client.post("/api", data=as_file(picture("white", "navy"), "JPEG").read())
    assert answer.json["label"] == "Trouser"


def test_the_toe_makes_it_a_boot(network):
    image = prepare(load(as_file(picture("white", "#6b3d1c", shape=BOOT)).read()))
    boot = parts(network, image)["Ankle boot"]
    assert boot.shape == (28, 28)
    assert np.abs(boot).max() == pytest.approx(1)
    assert boot[20:, 14:].max() > boot[:8, 20:].max()  # the toe, against the empty corner
    flipped = parts(network, image[:, ::-1])["Ankle boot"]
    assert np.allclose(flipped, boot[:, ::-1], atol=0.35)


def test_parts_that_change_nothing_stay_empty(network):
    assert not np.nan_to_num(parts(network, np.zeros((28, 28)))["Bag"], nan=9).any()


def test_api_explains_when_asked(client):
    file = as_file(picture("white", "navy")).read()
    assert "parts" not in client.post("/api", data=file).json
    answer = client.post("/api?explain=1", data=file, content_type="image/png").json
    assert list(answer["parts"])
    assert np.shape(answer["parts"]["Trouser"]) == (28, 28)


def test_api_errors(client):
    assert client.post("/api").status_code == 400
    assert client.post("/api", data=b"not a picture").status_code == 422
    assert client.post("/api", data=b"x" * (11 * 1024 * 1024)).status_code == 413


def test_page(client):
    assert b"What is this item?" in client.get("/").data
