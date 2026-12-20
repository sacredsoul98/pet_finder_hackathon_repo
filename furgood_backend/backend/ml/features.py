"""Feature engineering for the length-of-stay model.

This module is the single source of truth for features: the training script
and the API both call `FeatureBuilder.transform`, so what the model sees live
is exactly what it saw in training (no train/serve skew).

Deliberately NOT used: the Google Cloud Vision / Natural Language metadata that
ships with the Adoption Prediction dataset. A new pet entered live has no such
metadata, so training on it would inflate offline scores that the live system
can never reproduce.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from ml.image_meta import FEATURE_NAMES as IMAGE_FEATURES

MIXED_BREED_ID = 307  # "Mixed Breed" in breed_labels.csv
GENERIC_NAMES = {
    "", "no name", "noname", "no name yet", "unknown", "nameless", "not named",
    "puppy", "puppies", "kitten", "kittens", "kitty", "cat", "cats", "dog", "dogs",
}

# Raw input fields (names follow the Adoption Prediction train.csv schema).
RAW_INT_COLUMNS = [
    "Type", "Age", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3",
    "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized",
    "Health", "Quantity", "Fee", "State", "VideoAmt", "PhotoAmt",
]
RAW_TEXT_COLUMNS = ["Name", "Description"]

CATEGORICAL_FEATURES = [
    "Type", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3", "State",
    "Vaccinated", "Dewormed", "Sterilized", "Health", "MaturitySize", "FurLength",
]


def _clean_text(s: pd.Series) -> pd.Series:
    return s.fillna("").astype(str)


class TextEncoder:
    """TF-IDF + truncated SVD over pet descriptions. Small, CPU-only."""

    def __init__(self, n_components: int = 16, random_state: int = 42):
        self.n_components = n_components
        self.random_state = random_state
        self.tfidf: TfidfVectorizer | None = None
        self.svd: TruncatedSVD | None = None

    def fit(self, texts: pd.Series) -> "TextEncoder":
        texts = _clean_text(texts)
        self.tfidf = TfidfVectorizer(
            min_df=3, max_features=20000, ngram_range=(1, 2),
            sublinear_tf=True, strip_accents="unicode",
        )
        x = self.tfidf.fit_transform(texts)
        n = max(1, min(self.n_components, x.shape[1] - 1))
        self.svd = TruncatedSVD(n_components=n, random_state=self.random_state)
        self.svd.fit(x)
        return self

    def transform(self, texts: pd.Series) -> pd.DataFrame:
        if self.tfidf is None or self.svd is None:
            raise RuntimeError("TextEncoder is not fitted")
        z = self.svd.transform(self.tfidf.transform(_clean_text(texts)))
        cols = [f"desc_svd_{i}" for i in range(z.shape[1])]
        return pd.DataFrame(z, columns=cols, index=texts.index)


CJK = re.compile(r"[\u4e00-\u9fff]")
URGENT_WORDS = re.compile(r"\b(urgent|urgently|asap|abandon\w*|dump\w*|stray|rescued?)\b", re.I)
HEALTH_WORDS = re.compile(r"\b(sick|injur\w*|blind|skin|wound\w*|limp\w*|vet|treatment)\b", re.I)


class TextScorer:
    """Ridge regression on word + character TF-IDF of name and description, predicting
    AdoptionSpeed. Its score becomes one feature for the tree model (stacking).

    Rows the scorer was fitted on must not get in-sample scores, or the tree model would
    learn to trust an over-confident feature. So `fit` also stores out-of-fold scores for
    its own rows (folds grouped by rescuer), returned by `training_scores`."""

    def __init__(self, alpha: float = 8.0, n_folds: int = 5):
        self.alpha = alpha
        self.n_folds = n_folds

    @staticmethod
    def _texts(df: pd.DataFrame) -> pd.Series:
        name = _clean_text(df.get("Name", pd.Series("", index=df.index)))
        desc = _clean_text(df.get("Description", pd.Series("", index=df.index)))
        return name + " | " + desc

    def _matrix(self, texts: pd.Series):
        return hstack([v.transform(texts) for v in self.vectorizers]).tocsr()

    def fit(self, df: pd.DataFrame, y: np.ndarray, groups: np.ndarray) -> "TextScorer":
        texts = self._texts(df)
        self.constant = None
        try:
            self.vectorizers = [
                TfidfVectorizer(min_df=2, max_features=60000, ngram_range=(1, 2),
                                sublinear_tf=True, strip_accents="unicode").fit(texts),
                TfidfVectorizer(min_df=3, max_features=60000, ngram_range=(2, 5),
                                analyzer="char_wb", sublinear_tf=True).fit(texts),
            ]
        except ValueError:  # no usable text at all (e.g. no photo labels): constant score
            self.constant = float(np.mean(y))
            self._oof = np.full(len(df), self.constant)
            return self
        X = self._matrix(texts)
        oof = np.zeros(len(df))
        n_splits = min(self.n_folds, len(np.unique(groups)))
        for tr, va in GroupKFold(n_splits=n_splits).split(X, y, groups):
            oof[va] = Ridge(alpha=self.alpha).fit(X[tr], y[tr]).predict(X[va])
        self._oof = oof
        self.model = Ridge(alpha=self.alpha).fit(X, y)
        return self

    def training_scores(self) -> np.ndarray:
        if getattr(self, "_oof", None) is None:
            raise ValueError("training scores were dropped before saving; refit to get them")
        return self._oof

    def drop_training_scores(self) -> None:
        self._oof = None

    def score(self, df: pd.DataFrame) -> np.ndarray:
        if getattr(self, "constant", None) is not None:
            return np.full(len(df), self.constant)
        return self.model.predict(self._matrix(self._texts(df)))


class LabelScorer(TextScorer):
    """The same stacking, over the Vision label words of a pet's photos ("kitten whiskers
    cat_like_mammal ...", column ImageLabels)."""

    def __init__(self, alpha: float = 4.0, n_folds: int = 5):
        super().__init__(alpha, n_folds)

    @staticmethod
    def _texts(df: pd.DataFrame) -> pd.Series:
        return _clean_text(df.get("ImageLabels", pd.Series("", index=df.index)))


class FeatureBuilder:
    """Turns raw pet rows into the model's feature matrix."""

    def __init__(self, n_text_components: int = 16, random_state: int = 42):
        self.text = TextEncoder(n_text_components, random_state)
        self.scorer = TextScorer()
        self.label_scorer = LabelScorer()

    def fit(self, df: pd.DataFrame) -> "FeatureBuilder":
        """Fit on labelled training rows (needs AdoptionSpeed and RescuerID columns)."""
        self.text.fit(df["Description"])
        y, groups = df["AdoptionSpeed"].to_numpy(), df["RescuerID"].to_numpy()
        self.scorer.fit(df, y, groups)
        self.label_scorer.fit(df, y, groups)
        ages = pd.to_numeric(df["Age"], errors="coerce").fillna(0)
        self.breed_freq = df["Breed1"].value_counts(normalize=True).to_dict()
        self.breed_age_median = ages.groupby(df["Breed1"]).median().to_dict()
        self.overall_age_median = float(ages.median())
        return self

    def drop_training_scores(self) -> None:
        """Forget the per-row out-of-fold scores of the training rows. Call before saving:
        serving never needs them, and they are row-level data from the competition set."""
        self.scorer.drop_training_scores()
        self.label_scorer.drop_training_scores()

    def transform(self, df: pd.DataFrame, training_rows: bool = False) -> pd.DataFrame:
        """Feature matrix for `df`. Pass training_rows=True only for the exact rows given
        to `fit`, so the text score is out-of-fold for them."""
        raw = df
        df = df.copy()
        for c in RAW_INT_COLUMNS:
            col = df[c] if c in df else pd.Series(0, index=df.index)
            df[c] = pd.to_numeric(col, errors="coerce").fillna(0).astype("int64")
        name = _clean_text(df.get("Name", pd.Series("", index=df.index)))
        desc = _clean_text(df.get("Description", pd.Series("", index=df.index)))

        out = df[RAW_INT_COLUMNS].copy()

        # Age and life stage
        out["age_years"] = df["Age"] / 12.0
        out["is_baby"] = (df["Age"] <= 3).astype(int)

        # Breed purity
        second_breed_differs = (df["Breed2"] != 0) & (df["Breed2"] != df["Breed1"])
        out["is_mixed"] = ((df["Breed1"] == MIXED_BREED_ID) | (df["Breed2"] == MIXED_BREED_ID)
                           | second_breed_differs).astype(int)

        # Appearance
        out["n_colors"] = (df[["Color1", "Color2", "Color3"]] != 0).sum(axis=1)

        # Listing quality signals
        norm_name = name.str.strip().str.lower()
        out["has_real_name"] = (~norm_name.isin(GENERIC_NAMES)
                                & ~norm_name.str.contains(r"\d", regex=True)).astype(int)
        out["name_len"] = name.str.len()
        out["desc_chars"] = desc.str.len()
        out["desc_words"] = desc.str.split().str.len().fillna(0).astype(int)
        out["desc_non_ascii_ratio"] = desc.map(
            lambda t: sum(ord(ch) > 127 for ch in t) / len(t) if t else 0.0)
        out["desc_exclaims"] = desc.str.count("!")

        # Cost and care
        qty = df["Quantity"].clip(lower=1)
        out["is_free"] = (df["Fee"] == 0).astype(int)
        out["fee_per_pet"] = df["Fee"] / qty
        out["care_score"] = ((df["Vaccinated"] == 1).astype(int)
                             + (df["Dewormed"] == 1).astype(int)
                             + (df["Sterilized"] == 1).astype(int))
        out["photos_per_pet"] = df["PhotoAmt"] / qty

        # How many listings this rescuer / shelter has (known at listing time live).
        if "rescuer_listing_count" in df:
            rc = pd.to_numeric(df["rescuer_listing_count"], errors="coerce").fillna(1)
        else:
            rc = pd.Series(1, index=df.index)
        out["rescuer_listing_count"] = rc.clip(lower=1)
        out["log_rescuer_listing_count"] = np.log1p(out["rescuer_listing_count"])

        # Breed popularity and how old this pet is for its breed
        out["breed1_freq"] = df["Breed1"].map(self.breed_freq).fillna(0.0)
        out["age_vs_breed_median"] = df["Age"] - df["Breed1"].map(
            self.breed_age_median).fillna(self.overall_age_median)
        out["pure_breed"] = ((df["Breed1"] != MIXED_BREED_ID)
                             & ((df["Breed2"] == 0) | (df["Breed2"] == df["Breed1"]))).astype(int)

        # More listing signals
        out["desc_has_cjk"] = desc.map(lambda t: bool(CJK.search(t))).astype(int)
        out["desc_upper_ratio"] = desc.map(
            lambda t: sum(c.isupper() for c in t) / max(1, sum(c.isalpha() for c in t)))
        out["desc_urgent_words"] = desc.str.count(URGENT_WORDS)
        out["desc_health_words"] = desc.str.count(HEALTH_WORDS)
        out["desc_sentences"] = desc.str.count(r"[.!?]+")
        out["name_words"] = name.str.split().str.len().fillna(0).astype(int)
        out["not_sure_count"] = (df[["Vaccinated", "Dewormed", "Sterilized"]] == 3).sum(axis=1)
        out["fee_per_month_age"] = df["Fee"] / (df["Age"] + 1)

        # Stacked text model score
        if training_rows:
            if len(raw) != len(self.scorer.training_scores()):
                raise ValueError("training_rows=True needs exactly the rows passed to fit()")
            out["text_score"] = self.scorer.training_scores()
            out["img_label_score"] = self.label_scorer.training_scores()
        else:
            out["text_score"] = self.scorer.score(raw)
            out["img_label_score"] = self.label_scorer.score(raw)

        # Photo features from Vision results (NaN when the photos weren't analysed)
        for c in IMAGE_FEATURES:
            col = raw[c] if c in raw else pd.Series(np.nan, index=raw.index)
            out[c] = pd.to_numeric(col, errors="coerce").to_numpy()

        out = pd.concat([out, self.text.transform(desc)], axis=1)
        return out

    @property
    def categorical_features(self) -> list[str]:
        return list(CATEGORICAL_FEATURES)


def validate_raw(df: pd.DataFrame) -> None:
    """Fail loudly if the training file doesn't look like Adoption Prediction train.csv."""
    missing = [c for c in RAW_INT_COLUMNS + RAW_TEXT_COLUMNS + ["RescuerID", "AdoptionSpeed"]
               if c not in df.columns]
    if missing:
        raise ValueError(f"train.csv is missing columns: {missing}")
    bad = set(df["AdoptionSpeed"].dropna().unique()) - {0, 1, 2, 3, 4}
    if bad:
        raise ValueError(f"Unexpected AdoptionSpeed values: {sorted(bad)}")

