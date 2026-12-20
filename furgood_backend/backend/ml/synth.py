"""Synthetic data shaped exactly like Adoption Prediction train.csv.

For smoke tests and CI only: it lets the pipeline and API run without the
competition data. Scores on this data mean nothing about the real model.

    python -m ml.synth --out ../data/synthetic/train.csv --rows 3000
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

WORDS_GOOD = "playful friendly healthy cute loving gentle active vaccinated trained calm".split()
WORDS_BAD = "shy injured sick old scared blind skin limping abandoned stray".split()
WORDS_FILLER = ("rescued from the street near my house she he is looking for a home "
                "please contact adopt kindly serious adopters only food toilet").split()
STATES = [41326, 41401, 41327, 41336, 41330, 41332, 41324, 41325, 41335, 41361, 41345,
          41367, 41342, 41415]
NAMES = ["Milo", "Luna", "Bobby", "No Name", "Kitty", "Puppy", "Oreo", "Coco", "", "Max"]
CLASS_SHARE = [0.03, 0.21, 0.27, 0.22, 0.27]


def make(rows: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = rows
    pet_type = rng.choice([1, 2], n, p=[0.54, 0.46])
    age = np.clip(rng.gamma(1.2, 8, n).astype(int), 0, 180)
    breed1 = np.where(rng.random(n) < 0.55, 307, rng.integers(1, 307, n))
    breed2 = np.where(rng.random(n) < 0.7, 0, rng.integers(1, 308, n))
    photo = rng.poisson(3.5, n)
    fee = np.where(rng.random(n) < 0.85, 0, rng.choice([50, 100, 150, 300], n))
    qty = np.where(rng.random(n) < 0.77, 1, rng.integers(2, 8, n))
    n_good = rng.poisson(2, n)
    n_bad = rng.poisson(0.6, n)
    rescuers = [f"R{int(i):05d}" for i in rng.zipf(1.6, n) % 1500]

    latent = (0.025 * age - 0.25 * photo + 0.5 * (breed1 == 307) + 0.3 * (fee > 0)
              - 0.3 * (pet_type == 2) - 0.3 * n_good + 0.5 * n_bad + rng.normal(0, 1.1, n))
    edges = np.quantile(latent, np.cumsum(CLASS_SHARE)[:-1])
    speed = np.digitize(latent, edges)

    def desc(g, b):
        words = (list(rng.choice(WORDS_GOOD, g)) + list(rng.choice(WORDS_BAD, b))
                 + list(rng.choice(WORDS_FILLER, rng.integers(5, 60))))
        rng.shuffle(words)
        return " ".join(words)

    return pd.DataFrame({
        "Type": pet_type,
        "Name": rng.choice(NAMES, n),
        "Age": age,
        "Breed1": breed1,
        "Breed2": breed2,
        "Gender": rng.choice([1, 2, 3], n, p=[0.37, 0.48, 0.15]),
        "Color1": rng.integers(1, 8, n),
        "Color2": np.where(rng.random(n) < 0.3, 0, rng.integers(2, 8, n)),
        "Color3": np.where(rng.random(n) < 0.7, 0, rng.integers(3, 8, n)),
        "MaturitySize": rng.choice([1, 2, 3, 4], n, p=[0.23, 0.69, 0.078, 0.002]),
        "FurLength": rng.choice([1, 2, 3], n, p=[0.59, 0.35, 0.06]),
        "Vaccinated": rng.choice([1, 2, 3], n, p=[0.39, 0.48, 0.13]),
        "Dewormed": rng.choice([1, 2, 3], n, p=[0.56, 0.32, 0.12]),
        "Sterilized": rng.choice([1, 2, 3], n, p=[0.21, 0.67, 0.12]),
        "Health": rng.choice([1, 2, 3], n, p=[0.965, 0.032, 0.003]),
        "Quantity": qty,
        "Fee": fee,
        "State": rng.choice(STATES, n),
        "RescuerID": rescuers,
        "VideoAmt": (rng.random(n) < 0.04).astype(int),
        "Description": [desc(g, b) for g, b in zip(n_good, n_bad)],
        "PetID": [f"syn{i:06d}" for i in range(n)],
        "PhotoAmt": photo.astype(float),
        "AdoptionSpeed": speed,
    })


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rows", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    make(args.rows, args.seed).to_csv(args.out, index=False)
    print(f"Wrote {args.rows} synthetic rows to {args.out}")


if __name__ == "__main__":
    main()
