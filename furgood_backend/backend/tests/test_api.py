import math

import numpy as np

from ml.los import SPEED_LABELS, days_to_speed_class, format_expected_days


def test_format_expected_days():
    assert format_expected_days(0.5) == "less than a day in care"
    assert format_expected_days(1.2) == "about 1 day in care"
    assert format_expected_days(54.9) == "about 55 days in care"
    assert format_expected_days(132.0) == "about 132 days in care"
    assert format_expected_days(130.5) == "about 131 days in care"


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["los_model"].startswith("los-")


def test_score_is_valid(client, pet_payload):
    r = client.post("/api/v1/los/score", json=pet_payload)
    assert r.status_code == 200, r.text
    s = r.json()
    assert len(s["probabilities"]) == 5
    assert math.isclose(sum(s["probabilities"]), 1.0, abs_tol=1e-3)
    assert 0 <= s["speed_class"] <= 4
    assert 0.5 <= s["expected_days"] <= 150
    assert s["expected_days_text"] == format_expected_days(s["expected_days"])
    assert math.isclose(s["funding_gap"], s["expected_days"] * s["daily_cost"], rel_tol=0.01)
    assert 1 <= len(s["drivers"]) <= 4


def test_days_to_speed_class_boundaries():
    days = np.array([0.5, 1.0, 1.1, 7.0, 7.1, 30.0, 30.1, 100.0, 100.1, 150.0])
    assert days_to_speed_class(days).tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]


def test_speed_label_matches_expected_days(client, pet_payload):
    variants = [pet_payload, {**pet_payload, "age": 2, "photo_amt": 10},
                {**pet_payload, "age": 120, "photo_amt": 0, "description": "old shy sick"}]
    for p in variants:
        s = client.post("/api/v1/los/score", json=p).json()
        assert s["speed_class"] == days_to_speed_class(np.array([s["expected_days"]]))[0]
        assert s["speed_label"] == SPEED_LABELS[s["speed_class"]]


def test_funding_gap_scales_with_quantity(client, pet_payload):
    one = client.post("/api/v1/los/score", json=pet_payload).json()
    litter = client.post("/api/v1/los/score", json={**pet_payload, "quantity": 4}).json()
    assert math.isclose(litter["funding_gap"],
                        litter["expected_days"] * litter["daily_cost"] * 4, rel_tol=0.01)
    assert one["daily_cost"] == litter["daily_cost"]


def test_edge_cases_do_not_break(client, pet_payload):
    minimal = {"type": 2, "age": 0, "breed1": 0, "gender": 2, "color1": 1}
    assert client.post("/api/v1/los/score", json=minimal).status_code == 200
    unseen = {**pet_payload, "breed1": 399, "state": 99999, "description": "猫 " * 500}
    assert client.post("/api/v1/los/score", json=unseen).status_code == 200


def test_bad_input_rejected(client, pet_payload):
    for bad in ({**pet_payload, "type": 3}, {**pet_payload, "age": -1},
                {**pet_payload, "unexpected": 1}, {"type": 1}):
        assert client.post("/api/v1/los/score", json=bad).status_code == 422


def test_create_pet_and_feed_order(client, pet_payload):
    sh = client.post("/api/v1/shelters", json={"name": "Test Shelter", "state": 41326})
    assert sh.status_code == 201
    sid = sh.json()["id"]
    young = {**pet_payload, "name": "Pup", "age": 2, "photo_amt": 8}
    old = {**pet_payload, "name": "Senior", "age": 120, "photo_amt": 0,
           "description": "old shy sick dog", "maturity_size": 3}
    ids = []
    for p in (young, old):
        r = client.post("/api/v1/pets", json={**p, "shelter_id": sid})
        assert r.status_code == 201, r.text
        assert r.json()["score"]["funding_gap"] > 0
        ids.append(r.json()["id"])

    detail = client.get(f"/api/v1/pets/{ids[0]}")
    assert detail.status_code == 200
    sc = detail.json()["score"]
    assert sc["expected_days_text"] == format_expected_days(sc["expected_days"])
    feed = client.get("/api/v1/feed").json()
    gaps = [f["funding_gap"] for f in feed]
    assert gaps == sorted(gaps, reverse=True)
    for f in feed:
        assert f["expected_days_text"] == format_expected_days(f["expected_days"])
        assert list(f).index("expected_days") < list(f).index("speed_label")
    assert client.get("/api/v1/feed", params={"species": "cat"}).json() == []


def test_missing_records(client, pet_payload):
    assert client.get("/api/v1/pets/999999").status_code == 404
    r = client.post("/api/v1/pets", json={**pet_payload, "shelter_id": 999999})
    assert r.status_code == 404


def test_model_card(client):
    r = client.get("/api/v1/los/model").json()
    assert "lightgbm" in r["cv"] and "baseline_logreg_tabular" in r["cv"]


def test_root_serves_donor_page(client):
    r = client.get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    assert "/static/app.js" in r.text
    assert client.get("/static/app.css").status_code == 200


def test_pet_photos_round_trip(client, pet_payload):
    sid = client.post("/api/v1/shelters", json={"name": "Photo Shelter"}).json()["id"]
    r = client.post("/api/v1/pets", json={**pet_payload, "shelter_id": sid,
                                          "photos": ["abc123def-1.jpg", "abc123def-2.jpg"]})
    assert r.status_code == 201, r.text
    pet = r.json()
    assert pet["photo_urls"] == ["/media/pets/abc123def-1.jpg", "/media/pets/abc123def-2.jpg"]
    assert pet["quantity"] == 1 and pet["shelter"] == "Photo Shelter"
    item = next(f for f in client.get("/api/v1/feed", params={"limit": 100}).json()
                if f["pet_id"] == pet["id"])
    assert item["photo_url"] == "/media/pets/abc123def-1.jpg"

    img = client.get("/media/pets/abc123def-1.jpg")
    assert img.status_code == 200 and img.headers["content-type"] == "image/jpeg"
    assert client.get("/media/pets/abc123def-2.jpg").status_code == 404  # not on disk


def test_photo_names_are_restricted(client, pet_payload):
    for bad in ("../secret.jpg", "abc.png", "x" * 9 + "-1.jpg"):
        r = client.post("/api/v1/pets", json={**pet_payload, "shelter_id": 1, "photos": [bad]})
        assert r.status_code == 422
    for path in ("/media/pets/..%2F..%2Fapp%2Fmain.py", "/media/pets/main.py"):
        assert client.get(path).status_code == 404


def test_list_shelters_and_pets(client, pet_payload):
    sid = client.post("/api/v1/shelters", json={"name": "List Test", "state": 41326}).json()["id"]
    empty = client.post("/api/v1/shelters", json={"name": "Empty Test"}).json()["id"]
    dog = client.post("/api/v1/pets", json={**pet_payload, "shelter_id": sid}).json()
    cat = client.post("/api/v1/pets", json={**pet_payload, "shelter_id": sid, "type": 2,
                                            "name": "Kit"}).json()

    shelters = {s["id"]: s for s in client.get("/api/v1/shelters?limit=100").json()}
    assert shelters[sid]["pet_count"] == 2 and shelters[sid]["name"] == "List Test"
    assert shelters[empty]["pet_count"] == 0

    pets = client.get(f"/api/v1/pets?shelter_id={sid}").json()
    assert [p["id"] for p in pets] == [cat["id"], dog["id"]]  # newest first
    assert pets[0]["score"]["expected_days_text"] == cat["score"]["expected_days_text"]
    assert pets[0]["shelter"] == "List Test"

    cats = client.get(f"/api/v1/pets?shelter_id={sid}&species=cat").json()
    assert [p["id"] for p in cats] == [cat["id"]]
    assert client.get(f"/api/v1/pets?shelter_id={sid}&status=adopted").json() == []
    assert len(client.get(f"/api/v1/pets?shelter_id={sid}&limit=1&offset=1").json()) == 1

    assert client.get("/api/v1/pets?shelter_id=999999").status_code == 404
    assert client.get("/api/v1/pets?species=bird").status_code == 422
    assert client.get("/api/v1/pets?limit=0").status_code == 422
