"""Photo features from Google Cloud Vision results.

The Adoption Prediction dataset ships one Vision API result per photo
(`train_metadata/{PetID}-{n}.json`): labels with confidence scores, dominant colours,
crop hints, and sometimes detected text or faces. This module turns those results into
a few numeric features plus a "labels" text. Training and serving both call
`photo_features`, so the model sees the same features live as in training.

A live listing only has these features if its photos were sent to the Vision API (or,
in this demo, if its photos come from the dataset). Otherwise every feature is missing
(NaN), which LightGBM handles, but the model then treats the pet like a listing whose
photos it couldn't see. See the README for the in-browser alternative.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

ANIMAL_WORDS = ("dog", "cat", "puppy", "kitten", "kitty", "canine", "feline")

FEATURE_NAMES = [
    "img_meta_photos",          # photos with a Vision result
    "img_label_count",          # labels on the cover photo
    "img_top_label_score",
    "img_mean_label_score",
    "img_animal_label_score",   # best "dog/cat/puppy/kitten..." label: is the pet clearly in shot?
    "img_crop_confidence",
    "img_crop_importance",
    "img_crop_width",           # crop size in pixels, a proxy for photo resolution
    "img_crop_height",
    "img_brightness",           # pixel-weighted brightness of dominant colours, 0-255
    "img_colourfulness",        # pixel-weighted saturation of dominant colours, 0-1
    "img_top_colour_fraction",  # share of the photo taken by the main colour
    "img_has_text",
    "img_has_face",
    "img_mean_animal_score_all",  # across all photos
]


def _label_scores(meta: dict) -> list[tuple[str, float]]:
    return [(l.get("description", "").lower(), float(l.get("score", 0.0)))
            for l in meta.get("labelAnnotations", [])]


def _colour_stats(meta: dict) -> tuple[float, float, float]:
    colours = (meta.get("imagePropertiesAnnotation", {})
               .get("dominantColors", {}).get("colors", []))
    if not colours:
        return math.nan, math.nan, math.nan
    total = sum(c.get("pixelFraction", 0.0) for c in colours) or 1.0
    bright = sat = 0.0
    for c in colours:
        rgb = c.get("color", {})
        r, g, b = (float(rgb.get(k, 0)) for k in ("red", "green", "blue"))
        w = c.get("pixelFraction", 0.0) / total
        bright += w * (0.299 * r + 0.587 * g + 0.114 * b)
        mx, mn = max(r, g, b), min(r, g, b)
        sat += w * ((mx - mn) / mx if mx else 0.0)
    top = max(c.get("pixelFraction", 0.0) for c in colours)
    return bright, sat, top


def _animal_score(labels: list[tuple[str, float]]) -> float:
    return max((s for d, s in labels if any(w in d for w in ANIMAL_WORDS)), default=0.0)


def photo_features(metas: list[dict]) -> tuple[dict, str]:
    """Features and label text from a pet's Vision results, cover photo first.
    An empty list gives all-NaN features and empty text."""
    feats = {k: math.nan for k in FEATURE_NAMES}
    if not metas:
        return feats, ""
    cover = metas[0]
    labels = _label_scores(cover)
    scores = [s for _, s in labels]
    crop = (cover.get("cropHintsAnnotation", {}).get("cropHints") or [{}])[0]
    verts = crop.get("boundingPoly", {}).get("vertices", [])
    xs = [v.get("x", 0) for v in verts] or [math.nan]
    ys = [v.get("y", 0) for v in verts] or [math.nan]
    bright, sat, top = _colour_stats(cover)
    feats.update({
        "img_meta_photos": float(len(metas)),
        "img_label_count": float(len(labels)),
        "img_top_label_score": max(scores, default=math.nan),
        "img_mean_label_score": sum(scores) / len(scores) if scores else math.nan,
        "img_animal_label_score": _animal_score(labels),
        "img_crop_confidence": float(crop.get("confidence", math.nan)),
        "img_crop_importance": float(crop.get("importanceFraction", math.nan)),
        "img_crop_width": float(max(xs) - min(xs)),
        "img_crop_height": float(max(ys) - min(ys)),
        "img_brightness": bright,
        "img_colourfulness": sat,
        "img_top_colour_fraction": top,
        "img_has_text": float(bool(cover.get("textAnnotations"))),
        "img_has_face": float(bool(cover.get("faceAnnotations"))),
        "img_mean_animal_score_all": sum(_animal_score(_label_scores(m)) for m in metas)
                                     / len(metas),
    })
    words = " ".join(d.replace(" ", "_") for m in metas for d, _ in _label_scores(m))
    return feats, words


def load_metas(meta_dir: Path, stems: list[str]) -> list[dict]:
    """Read the Vision results for photo stems like '0008c5398-1' (missing files skipped)."""
    out = []
    for stem in stems:
        p = Path(meta_dir) / f"{stem}.json"
        if p.is_file():
            with open(p, encoding="utf-8") as f:
                out.append(json.load(f))
    return out


def dataset_photo_features(meta_dir: Path, pet_ids, photo_amts, max_photos: int = 30):
    """Features for dataset listings: photos are {PetID}-1.json ... {PetID}-{PhotoAmt}.json."""
    rows, texts = [], []
    for pid, n in zip(pet_ids, photo_amts):
        n = int(n) if n == n else 0
        stems = [f"{pid}-{k}" for k in range(1, min(n, max_photos) + 1)]
        f, t = photo_features(load_metas(meta_dir, stems))
        rows.append(f)
        texts.append(t)
    return rows, texts
