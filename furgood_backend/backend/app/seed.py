"""Load demo shelters and pets into a running API, so the feed has something to show.

All pets here are made up: their names, details and descriptions are not from the
competition data. Only their photos are: each pet borrows the photos of a dataset
listing with the same species, a similar age and the same single/litter status,
read from the local images folder (licensed for competition use only, so this is
for local demos; never publish the result). Pets go through POST /api/v1/pets, so
each one is scored by the live model exactly as a real listing would be.

    python -m app.seed                      # API at http://localhost:8000
    python -m app.seed --base-url http://localhost:9000
    python -m app.seed --force              # add them again even if pets exist
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from app.config import get_settings

KL, SELANGOR, PENANG = 41401, 41326, 41327  # state codes from state_labels.csv

SHELTERS = [
    {"name": "Paws Haven Selangor", "state": SELANGOR},
    {"name": "KL Cat Rescue", "state": KL},
    {"name": "Penang Strays Shelter", "state": PENANG},
]

# (shelter index, pet). Codes follow the Adoption Prediction data dictionary:
# type 1 dog / 2 cat; breed1 307 = mixed breed; gender 1 male / 2 female / 3 group;
# vaccinated, dewormed, sterilized 1 yes / 2 no / 3 not sure; maturity_size 1-4.
PETS = [
    (0, {"name": "Milo", "type": 1, "age": 2, "breed1": 307, "gender": 1, "color1": 2,
         "maturity_size": 2, "fur_length": 1, "vaccinated": 1, "dewormed": 1,
         "sterilized": 2, "photo_amt": 6, "fee": 0,
         "description": "Milo is a playful, healthy puppy. Vaccinated and dewormed, "
                        "great with kids and other dogs. Loves belly rubs!"}),
    (0, {"name": "Rex", "type": 1, "age": 96, "breed1": 307, "gender": 1, "color1": 1,
         "maturity_size": 3, "fur_length": 2, "vaccinated": 1, "dewormed": 1,
         "sterilized": 1, "photo_amt": 0, "fee": 0,
         "description": "Old dog, calm and quiet. Needs a patient home."}),
    (0, {"name": "Bella", "type": 1, "age": 18, "breed1": 307, "gender": 2, "color1": 5,
         "color2": 7, "maturity_size": 2, "fur_length": 1, "vaccinated": 1,
         "dewormed": 1, "sterilized": 1, "photo_amt": 3, "fee": 50,
         "description": "Bella is a gentle girl rescued from a construction site. "
                        "Spayed, fully vaccinated and toilet trained."}),
    (0, {"name": "", "type": 1, "age": 3, "breed1": 307, "gender": 3, "color1": 1,
         "color2": 2, "maturity_size": 2, "quantity": 4, "photo_amt": 2,
         "description": "4 puppies found in a drain. Need homes urgently."}),
    (1, {"name": "Oreo", "type": 2, "age": 4, "breed1": 266, "gender": 1, "color1": 1,
         "color2": 7, "maturity_size": 1, "fur_length": 1, "vaccinated": 1,
         "dewormed": 1, "sterilized": 2, "photo_amt": 8, "fee": 0,
         "description": "Oreo is a curious, cuddly kitten who purrs non-stop. "
                        "Litter trained, vaccinated and dewormed."}),
    (1, {"name": "Luna", "type": 2, "age": 60, "breed1": 266, "gender": 2, "color1": 3,
         "maturity_size": 2, "fur_length": 1, "vaccinated": 1, "dewormed": 1,
         "sterilized": 1, "photo_amt": 1, "fee": 0,
         "description": "Shy adult cat, a bit scared of strangers."}),
    (1, {"name": "Kitty", "type": 2, "age": 1, "breed1": 266, "gender": 3, "color1": 1,
         "color2": 6, "maturity_size": 1, "quantity": 3, "photo_amt": 4, "fee": 0,
         "description": "Three kittens looking for a loving home, can adopt separately."}),
    (2, {"name": "Tiger", "type": 2, "age": 24, "breed1": 266, "gender": 1, "color1": 6,
         "maturity_size": 2, "fur_length": 2, "vaccinated": 2, "dewormed": 2,
         "sterilized": 2, "health": 2, "photo_amt": 2, "fee": 0,
         "description": "Tiger was hit by a car and limps a little. Healing well, "
                        "very affectionate."}),
    (2, {"name": "Coco", "type": 1, "age": 36, "breed1": 307, "gender": 2, "color1": 2,
         "maturity_size": 4, "fur_length": 1, "vaccinated": 1, "dewormed": 1,
         "sterilized": 1, "photo_amt": 5, "fee": 100,
         "description": "Coco is a big, friendly guard dog. Needs a house with a yard."}),
]


def call(base: str, method: str, path: str, body: dict | None = None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def _age_band(months: int) -> int:
    return int(np.digitize(months, [3, 12, 36, 84]))


def pick_photos(pets: list[dict], images_dir: Path, seed: int = 7) -> list[list[str]]:
    """For each pet, the photo file names of a matching dataset listing ([] if none)."""
    csv = images_dir.parent / "train" / "train.csv"
    if not images_dir.is_dir() or not csv.is_file():
        print(f"No dataset images at {images_dir}; pets will have no photos.")
        return [[] for _ in pets]
    df = pd.read_csv(csv, usecols=["PetID", "Type", "Age", "Quantity", "PhotoAmt"])
    df["band"] = df["Age"].map(_age_band)
    rng = np.random.default_rng(seed)
    used: set[str] = set()
    out = []
    for pet in pets:
        n = int(pet.get("photo_amt", 0))
        if n == 0:
            out.append([])
            continue
        litter = int(pet.get("quantity", 1)) > 1
        c = df[(df["Type"] == pet["type"]) & (df["band"] == _age_band(pet["age"]))
               & ((df["Quantity"] > 1) == litter) & (df["PhotoAmt"] >= n)
               & ~df["PetID"].isin(used)]
        chosen: list[str] = []
        for pid in rng.permutation(c["PetID"].to_numpy()):
            files = [f"{pid}-{k}.jpg" for k in range(1, n + 1)]
            if all((images_dir / f).is_file() for f in files):
                used.add(pid)
                chosen = files
                break
        out.append(chosen)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--force", action="store_true", help="seed even if pets already exist")
    ap.add_argument("--images-dir", type=Path, default=get_settings().pet_images_dir,
                    help="dataset train_images folder (train/train.csv must sit beside it)")
    args = ap.parse_args(argv)
    base = args.base_url.rstrip("/")

    try:
        existing = call(base, "GET", "/api/v1/feed?limit=1")
    except urllib.error.URLError as e:
        print(f"Can't reach the API at {base} ({e.reason}). Start it first.", file=sys.stderr)
        return 1
    if existing and not args.force:
        print("Pets already exist; nothing added. Use --force to add the demo pets again.")
        return 0

    photos = pick_photos([pet for _, pet in PETS], args.images_dir)
    shelter_ids = [call(base, "POST", "/api/v1/shelters", s)["id"] for s in SHELTERS]
    for (idx, pet), files in zip(PETS, photos):
        body = {**pet, "shelter_id": shelter_ids[idx], "photos": files}
        p = call(base, "POST", "/api/v1/pets", body)
        s = p["score"]
        print(f"  #{p['id']:<3} {p['name'] or 'Unnamed':<8} {s['expected_days_text']:<24} "
              f"gap {s['funding_gap']:>8.2f} {s['currency']}  {len(files)} photo(s)")
    print(f"Added {len(SHELTERS)} shelters and {len(PETS)} pets. Feed: {base}/api/v1/feed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
