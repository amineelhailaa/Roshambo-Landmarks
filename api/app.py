import json
from pathlib import Path
from threading import Lock

import mediapipe as mp
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from huggingface_hub import hf_hub_download
from mediapipe.tasks.python import BaseOptions, vision
from PIL import Image, ImageOps

HERE = Path(__file__).parent
REPO = "amineelhailaa/roshambo-landmarks"
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 25_000_000

# The repository is private: the login is read from HF_TOKEN
config = json.loads(Path(hf_hub_download(REPO, "config.json")).read_text())
session = ort.InferenceSession(hf_hub_download(REPO, "model.onnx"))
landmarker = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(HERE / "model" / "hand_landmarker.task")), num_hands=2))
lock = Lock()  # one picture at a time: there is a single landmarker, and large pictures take a lot of memory

app = FastAPI(title="Roshambo")


def read_gesture(image):
    """The gesture and its confidence, same steps as in 07_inference.ipynb."""
    result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=image))
    hands = [np.array([[p.x, p.y, p.z] for p in hand]) for hand in result.hand_landmarks]
    if not hands:
        return "none", 0.0
    points = max(hands, key=lambda hand: np.prod(np.ptp(hand[:, :2], axis=0)))

    height, width = image.shape[:2]
    points = points * [width, height, width]
    points = points - points[0]
    points = points / np.linalg.norm(points[:, :2], axis=1).max()

    probabilities = session.run(None, {"points": points[None].astype(np.float32)})[0][0]
    best = probabilities.argmax()
    gesture = config["gestures"][best] if probabilities[best] >= config["none_threshold"] else "none"
    return gesture, float(probabilities[best])


@app.get("/", include_in_schema=False)
def page():
    return FileResponse(HERE / "index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(file: UploadFile):
    if file.size > MAX_BYTES:
        raise HTTPException(413, "The picture is larger than 10 MB")
    with lock:
        try:
            picture = Image.open(file.file)
            if picture.width * picture.height > MAX_PIXELS:  # checked before the pixels are loaded
                raise HTTPException(413, "The picture has more than 25 megapixels")
            picture.thumbnail((1920, 1920))  # only shrinks, and saves a lot of memory on phone photos
            image = np.array(ImageOps.exif_transpose(picture).convert("RGB"))
        except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
            raise HTTPException(400, "This file is not a picture that can be read")
        gesture, confidence = read_gesture(image)
    return {"gesture": gesture, "confidence": round(confidence, 4)}
