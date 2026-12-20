"""Length-of-stay model: loading, scoring and funding-gap maths.

Shared by the training script (to write artifacts) and the API (to serve them).

Model: LightGBM multiclass over AdoptionSpeed (0-4).
- Class probabilities -> expected days in care (sum of p_k * bucket_days_k)
- Speed class shown to donors -> the AdoptionSpeed bucket that the expected days
  fall in (see days_to_speed_class). The QWK-tuned cutoffs in meta.json are for
  the competition metric only: they bunch classes 2-4 together, so they make a
  misleading label.
- Drivers: per-feature contributions to the "not adopted within 100 days" logit
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from ml.features import FeatureBuilder

N_CLASSES = 5
SPEED_LABELS = {
    0: "same day",
    1: "within 1 week",
    2: "within 1 month",
    3: "within 3 months",
    4: "not adopted after 100 days",
}

# Human-readable names for the drivers shown in the UI.
FEATURE_LABELS = {
    "Age": "age", "age_years": "age", "is_baby": "is a baby", "Type": "species",
    "Breed1": "breed", "Breed2": "second breed", "is_mixed": "mixed breed",
    "Gender": "gender", "Color1": "colour", "Color2": "colour", "Color3": "colour",
    "n_colors": "number of colours", "MaturitySize": "adult size", "FurLength": "fur length",
    "Vaccinated": "vaccination", "Dewormed": "deworming", "Sterilized": "sterilisation",
    "care_score": "vet care done", "Health": "health", "Quantity": "pets in listing",
    "Fee": "adoption fee", "fee_per_pet": "adoption fee", "is_free": "free adoption",
    "State": "state", "VideoAmt": "videos", "PhotoAmt": "photos",
    "photos_per_pet": "photos", "has_real_name": "has a name", "name_len": "name",
    "desc_chars": "description length", "desc_words": "description length",
    "desc_non_ascii_ratio": "description language", "desc_exclaims": "description tone",
    "rescuer_listing_count": "rescuer size", "log_rescuer_listing_count": "rescuer size",
    "breed1_freq": "breed", "pure_breed": "breed", "age_vs_breed_median": "age",
    "desc_has_cjk": "description language", "desc_upper_ratio": "description tone",
    "desc_urgent_words": "description content", "desc_health_words": "health notes",
    "desc_sentences": "description length", "name_words": "name",
    "not_sure_count": "vet care done", "fee_per_month_age": "adoption fee",
    "text_score": "description content",
    "img_label_score": "what the photos show", "img_animal_label_score": "what the photos show",
    "img_mean_animal_score_all": "what the photos show", "img_label_count": "what the photos show",
    "img_top_label_score": "what the photos show", "img_mean_label_score": "what the photos show",
    "img_meta_photos": "photos", "img_crop_confidence": "photo framing",
    "img_crop_importance": "photo framing", "img_crop_width": "photo quality",
    "img_crop_height": "photo quality", "img_brightness": "photo lighting",
    "img_colourfulness": "photo lighting", "img_top_colour_fraction": "photo framing",
    "img_has_text": "text on photo", "img_has_face": "people in photo",
}


# Upper bound, in days, of AdoptionSpeed classes 0-3 (data dictionary: 0 = same day,
# 1 = 1-7 days, 2 = 8-30 days, 3 = 31-90 days, 4 = no adoption after 100 days).
# 3 ends at 100, not 90, so the class 4 label ("not adopted after 100 days") is
# only shown when the estimate is actually past 100 days.
SPEED_CLASS_MAX_DAYS = [1.0, 7.0, 30.0, 100.0]


def days_to_speed_class(expected_days: np.ndarray) -> np.ndarray:
    """Map expected days in care to the AdoptionSpeed bucket they fall in."""
    return np.digitize(expected_days, SPEED_CLASS_MAX_DAYS, right=True).astype(int)


def format_expected_days(days: float) -> str:
    """Donor-facing text for expected days in care, rounded to whole days."""
    if days < 1:
        return "less than a day in care"
    n = math.floor(days + 0.5)  # round half up, as the web page's Math.round does
    return f"about {n} day{'s' if n != 1 else ''} in care"


def apply_cutoffs(expected_class: np.ndarray, cutoffs: list[float]) -> np.ndarray:
    return np.digitize(expected_class, np.sort(np.asarray(cutoffs))).astype(int)


def expected_class_index(proba: np.ndarray) -> np.ndarray:
    return proba @ np.arange(proba.shape[1])


def load_care_costs(path: str | Path) -> dict:
    with open(path) as f:
        return json.load(f)


def daily_cost_for(care: dict, pet_type: int, maturity_size: int) -> float:
    species = "dog" if int(pet_type) == 1 else "cat"
    table = care["daily_cost"][species]
    return float(table.get(str(int(maturity_size)), table["0"]))


def bucket_days_vector(care: dict) -> np.ndarray:
    b = care["bucket_days"]
    return np.array([float(b[str(k)]) for k in range(N_CLASSES)])


@dataclass
class LOSResult:
    probabilities: list[float]
    speed_class: int
    speed_label: str
    expected_class_index: float
    expected_days: float
    daily_cost: float
    funding_gap: float
    currency: str
    drivers: list[dict] = field(default_factory=list)


class LOSModel:
    """Loads artifacts written by ml.train_los and scores raw pet rows."""

    def __init__(self, artifact_dir: str | Path, care_costs_path: str | Path):
        artifact_dir = Path(artifact_dir)
        self.booster = lgb.Booster(model_file=str(artifact_dir / "model.txt"))
        self.features: FeatureBuilder = joblib.load(artifact_dir / "features.joblib")
        with open(artifact_dir / "meta.json") as f:
            self.meta = json.load(f)
        self.feature_names = self.meta["feature_names"]
        self.care = load_care_costs(care_costs_path)
        self.bucket_days = bucket_days_vector(self.care)

    @property
    def version(self) -> str:
        return self.meta["model_version"]

    def score(self, raw: pd.DataFrame, top_k_drivers: int = 4) -> list[LOSResult]:
        X = self.features.transform(raw)[self.feature_names]
        proba = self.booster.predict(X)
        proba = proba / proba.sum(axis=1, keepdims=True)
        ec = expected_class_index(proba)
        exp_days = proba @ self.bucket_days
        classes = days_to_speed_class(np.round(exp_days, 1))  # match the rounded days shown

        # Contributions to the class-4 ("long stay") raw score. Layout from LightGBM:
        # [class0 feats..., class0 bias, class1 feats..., bias, ...]
        contrib = self.booster.predict(X, pred_contrib=True)
        width = len(self.feature_names) + 1
        long_stay = contrib[:, 4 * width: 4 * width + len(self.feature_names)]

        # Pets whose photos weren't analysed (or have none): photo features are NaN.
        has_no_photo_results = (X["img_meta_photos"].isna().to_numpy()
                                if "img_meta_photos" in X else np.zeros(len(X), bool))
        results = []
        for i in range(len(raw)):
            row = raw.iloc[i]
            qty = max(1, int(row.get("Quantity", 1) or 1))
            dc = daily_cost_for(self.care, row.get("Type", 1), row.get("MaturitySize", 0))
            results.append(LOSResult(
                probabilities=[round(float(p), 4) for p in proba[i]],
                speed_class=int(classes[i]),
                speed_label=SPEED_LABELS[int(classes[i])],
                expected_class_index=round(float(ec[i]), 3),
                expected_days=round(float(exp_days[i]), 1),
                daily_cost=dc,
                funding_gap=round(float(exp_days[i]) * dc * qty, 2),
                currency=self.care["currency"],
                drivers=self._drivers(long_stay[i], top_k_drivers,
                                      no_photos=has_no_photo_results[i]),
            ))
        return results

    def _drivers(self, contrib_row: np.ndarray, k: int, no_photos: bool = False) -> list[dict]:
        # Merge features that map to the same human label (e.g. Age + age_years).
        merged: dict[str, float] = {}
        for name, v in zip(self.feature_names, contrib_row):
            if no_photos and name.startswith("img_"):
                label = "no photos"  # photo features are all missing: say so plainly
            else:
                label = FEATURE_LABELS.get(name, "description content"
                                           if name.startswith("desc_svd") else name)
            merged[label] = merged.get(label, 0.0) + float(v)
        top = sorted(merged.items(), key=lambda kv: abs(kv[1]), reverse=True)[:k]
        return [{"factor": lbl, "effect": "longer stay" if v > 0 else "shorter stay",
                 "weight": round(abs(v), 3)} for lbl, v in top]
