import json
import os

import pytest
from fastapi.testclient import TestClient

from ml import synth, train_los


SAMPLE_VISION_RESULT = {
    "labelAnnotations": [
        {"description": "cat", "score": 0.99}, {"description": "kitten", "score": 0.78},
        {"description": "whiskers", "score": 0.91}],
    "imagePropertiesAnnotation": {"dominantColors": {"colors": [
        {"color": {"red": 200, "green": 200, "blue": 200}, "pixelFraction": 0.6},
        {"color": {"red": 250, "green": 80, "blue": 170}, "pixelFraction": 0.4}]}},
    "cropHintsAnnotation": {"cropHints": [{"boundingPoly": {"vertices": [
        {"x": 0, "y": 10}, {"x": 300, "y": 10}, {"x": 300, "y": 410}, {"x": 0, "y": 410}]},
        "confidence": 0.8, "importanceFraction": 1.0}]},
}


@pytest.fixture(scope="session")
def client(tmp_path_factory):
    root = tmp_path_factory.mktemp("furgood")
    data_dir, art_dir = root / "data", root / "artifacts"
    synth.main(["--out", str(data_dir / "train.csv"), "--rows", "1500", "--seed", "1"])
    train_los.main(["--data-dir", str(data_dir), "--out-dir", str(art_dir), "--folds", "3"])
    os.environ["DATABASE_URL"] = f"sqlite:///{root / 'test.db'}"
    os.environ["LOS_ARTIFACT_DIR"] = str(art_dir)
    images = root / "images"
    images.mkdir()
    (images / "abc123def-1.jpg").write_bytes(b"\xff\xd8\xff\xe0fake-jpeg")
    os.environ["PET_IMAGES_DIR"] = str(images)
    meta = root / "metadata"
    meta.mkdir()
    (meta / "abc123def-1.json").write_text(json.dumps(SAMPLE_VISION_RESULT))
    os.environ["PET_METADATA_DIR"] = str(meta)
    from app.main import app
    with TestClient(app) as c:
        yield c


@pytest.fixture
def pet_payload():
    return {
        "name": "Milo", "type": 1, "age": 30, "breed1": 307, "gender": 1, "color1": 1,
        "color2": 7, "maturity_size": 2, "fur_length": 1, "vaccinated": 1, "dewormed": 1,
        "sterilized": 2, "health": 1, "quantity": 1, "fee": 0, "state": 41326,
        "photo_amt": 2, "description": "Friendly and playful boy rescued from the street.",
    }
