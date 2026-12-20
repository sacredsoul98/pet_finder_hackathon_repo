import math

import numpy as np
import pandas as pd

from ml.features import LabelScorer
from ml.image_meta import FEATURE_NAMES, photo_features
from tests.conftest import SAMPLE_VISION_RESULT


def test_photo_features_from_vision_result():
    f, labels = photo_features([SAMPLE_VISION_RESULT, SAMPLE_VISION_RESULT])
    assert set(f) == set(FEATURE_NAMES)
    assert f["img_meta_photos"] == 2
    assert f["img_label_count"] == 3
    assert math.isclose(f["img_animal_label_score"], 0.99)
    assert f["img_crop_width"] == 300 and f["img_crop_height"] == 400
    assert 0 < f["img_brightness"] < 255 and 0 <= f["img_colourfulness"] <= 1
    assert f["img_has_text"] == 0 and f["img_has_face"] == 0
    assert labels.split()[:2] == ["cat", "kitten"]


def test_no_photos_means_missing_features():
    f, labels = photo_features([])
    assert all(math.isnan(v) for v in f.values()) and labels == ""


def test_label_scorer_falls_back_to_constant_without_labels():
    df = pd.DataFrame({"ImageLabels": [""] * 20})
    y = np.array([0, 1, 2, 3, 4] * 4)
    s = LabelScorer().fit(df, y, np.arange(20))
    assert np.allclose(s.training_scores(), y.mean())
    assert np.allclose(s.score(df.iloc[:3]), y.mean())


def test_score_endpoint_accepts_photos(client, pet_payload):
    r = client.post("/api/v1/los/score", json={**pet_payload, "photos": ["abc123def-1.jpg"]})
    assert r.status_code == 200, r.text
    bad = client.post("/api/v1/los/score", json={**pet_payload, "photos": ["../x.json"]})
    assert bad.status_code == 422


def test_pets_without_photo_results_never_get_photo_content_drivers(client, pet_payload):
    s = client.post("/api/v1/los/score", json={**pet_payload, "photo_amt": 0}).json()
    photo_labels = {"what the photos show", "photo quality", "photo framing", "photo lighting",
                    "text on photo", "people in photo"}
    assert not photo_labels & {d["factor"] for d in s["drivers"]}
