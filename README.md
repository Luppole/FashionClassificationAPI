# FashionClassificationAPI

Send a photo of a piece of clothing, a shoe or a bag, and get back what it is. Runs a neural network trained on [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist), with a web page and an API.

![A drawing of a boot, recognised as an ankle boot. Orange marks on the small picture show that the shaft and the toe decided](docs/page.png)

## Run it

You need Python 3.10 or newer. TensorFlow isn't needed: the network runs on NumPy.

```bash
git clone https://github.com/Luppole/FashionClassificationAPI.git
cd FashionClassificationAPI
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000 and drop a picture on the page.

## API

```bash
curl -F image=@boot.jpg http://127.0.0.1:5000/api
```

```json
{
  "status": "success",
  "label": "Ankle boot",
  "confidence": 0.9998,
  "scores": [{ "label": "Ankle boot", "score": 0.9998 }, { "label": "Bag", "score": 0.0001 }],
  "seen": "data:image/png;base64,..."
}
```

`scores` has all ten classes. `seen` is the small picture the network worked with. You can also send the picture as the whole body of the request. `GET /api/classes` lists the classes.

Add `?explain=1` to see what decided: `parts` then has a 28 by 28 grid for each of the five most likely classes, from 1 (this part speaks for the class) to -1 (it speaks against it).

| Answer | When |
| --- | --- |
| 400 | There is no picture in the request |
| 413 | The picture is larger than 10 MB |
| 422 | The file isn't a picture, or there is no item to see in it |

## How well it works

`python evaluate.py` measures it on the 10,000 test pictures that the network never saw.

| Class | Correct | Class | Correct |
| --- | --- | --- | --- |
| Trouser | 98.4% | Pullover | 90.2% |
| Bag | 98.0% | T-shirt/top | 87.5% |
| Sneaker | 97.0% | Coat | 80.0% |
| Sandal | 96.5% | Shirt | 71.5% |
| Ankle boot | 95.4% | **All** | **90.5%** |
| Dress | 90.5% | | |

Those are shop pictures. Your own photos will do worse, above all with a busy background.

## How it works

1. `photo.py` makes your photo look like the training pictures. It finds the item against the plain background, cuts it out, turns it gray, swaps light and dark, and shrinks it to 28 by 28 pixels.
2. `model.py` opens the trained `model.keras` file and runs its layers, two convolutions and two dense ones, with NumPy.
3. Every shoe in the training pictures points left, so a shoe that points right used to come out as a bag. The network now looks at the mirrored picture too, which took mirrored pictures from 65% to 89% correct.
4. `explain.py` finds what decided. It covers the picture with a small black square in about 250 places and measures how much less sure the network gets each time. On 400 test pictures, covering the spot it points at changed the answer 70% of the time, and covering a random spot of the item 24%.

## Development

```bash
pip install -r requirements-dev.txt
pytest
ruff check .
```

Made by Itamar Peretz Cohen, with the first Flask version by [Moooose](https://github.com/MoooseBoi). MIT licensed.
