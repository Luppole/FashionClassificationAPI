"""The web page and the API. Run: python app.py"""
import argparse
import base64
import io

from flask import Flask, jsonify, render_template, request
from PIL import Image

from explain import parts
from model import CLASSES, Classifier
from photo import PhotoError, load, prepare

MAX_BYTES = 10 * 1024 * 1024
EXPLAINED = 5  # classes, the most likely ones


def create_app(classifier=None):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_BYTES
    classifier = classifier or Classifier()

    @app.get("/")
    def page():
        return render_template("index.html")

    @app.get("/api/classes")
    def classes():
        return jsonify(CLASSES)

    @app.post("/api")
    def classify():
        """Takes a picture as the form field "image", or as the whole body.

        With ?explain=1 the answer also says which parts of the picture decided.
        """
        upload = request.files.get("image")
        data = upload.read() if upload else request.get_data()
        if not data:
            return failure("Send a picture in the form field 'image'.", 400)
        try:
            image = prepare(load(data))
        except PhotoError as error:
            return failure(str(error), 422)
        result = classifier.classify(image)
        answer = {
            "status": "success",
            "label": result[0][0],
            "confidence": round(result[0][1], 4),
            "scores": [{"label": name, "score": round(score, 4)} for name, score in result],
            "seen": as_png(image),
        }
        if request.args.get("explain") == "1":
            maps = parts(classifier, image)
            answer["parts"] = {name: maps[name].round(2).tolist() for name, _ in result[:EXPLAINED]}
        return jsonify(answer)

    @app.errorhandler(413)
    def too_large(_):
        return failure("The picture can be 10 MB at most.", 413)

    return app


def failure(message, code):
    return jsonify({"status": "error", "error": message}), code


def as_png(image):
    """The 28 by 28 picture the network saw, for the page to show."""
    out = io.BytesIO()
    Image.fromarray((image * 255).astype("uint8")).save(out, "PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Recognise clothes in pictures.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()
    create_app().run(args.host, args.port)
