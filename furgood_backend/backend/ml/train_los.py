"""Train the length-of-stay model and write serving artifacts.

Usage (from backend/):
    python -m ml.train_los --data-dir ../data/petfinder-adoption-prediction --out-dir ../artifacts/los

Validation design (what goes in the writeup):
- StratifiedGroupKFold grouped by RescuerID: the same rescuer never appears in
  both train and validation, so the score reflects new rescuers, not memorised ones.
- Early stopping uses a separate grouped slice of each training fold, never the
  validation fold.
- QWK cutoffs are cross-fitted: each fold's cutoffs come from the other folds, by
  distribution matching (each class gets the share of rows it has in the labels). This
  is steadier than searching cutoffs with an optimiser, which stalled in poor spots.
- The stacked text score is out-of-fold for every row the tree model trains on.
- Two baselines: majority class, and multinomial logistic regression on the same
  tabular features (no text).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, log_loss
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ml.features import FeatureBuilder, validate_raw
from ml.image_meta import dataset_photo_features
from ml.los import N_CLASSES, apply_cutoffs, expected_class_index

DEFAULT_CUTOFFS = [0.5, 1.5, 2.5, 3.5]

LGB_PARAMS = {
    "objective": "multiclass",
    "num_class": N_CLASSES,
    "learning_rate": 0.01,
    "num_leaves": 15,
    "min_data_in_leaf": 60,
    "feature_fraction": 0.5,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 5.0,
    "cat_smooth": 10,
    "cat_l2": 10,
    "min_data_per_group": 50,
    "verbose": -1,
}


def qwk(y_true, y_pred) -> float:
    return float(cohen_kappa_score(y_true, y_pred, weights="quadratic"))


def tune_cutoffs(expected: np.ndarray, y: np.ndarray) -> list[float]:
    """Distribution matching: cutoffs at the quantiles of `expected` that give each class
    the share of rows it has in `y`."""
    shares = np.bincount(y, minlength=N_CLASSES) / len(y)
    return [float(c) for c in np.quantile(expected, np.cumsum(shares)[:-1])]


def find_train_csv(data_dir: Path) -> Path:
    for p in (data_dir / "train" / "train.csv", data_dir / "train.csv"):
        if p.exists():
            return p
    raise FileNotFoundError(f"No train.csv under {data_dir} (looked in train/ and the root)")


def file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def train_lgb(X_tr, y_tr, X_es, y_es, cats, seed, rounds=None):
    params = {**LGB_PARAMS, "seed": seed}
    dtr = lgb.Dataset(X_tr, y_tr, categorical_feature=cats, free_raw_data=False)
    if rounds is not None:
        return lgb.train(params, dtr, num_boost_round=rounds)
    des = lgb.Dataset(X_es, y_es, categorical_feature=cats, reference=dtr)
    return lgb.train(params, dtr, num_boost_round=5000, valid_sets=[des],
                     callbacks=[lgb.early_stopping(200, verbose=False)])


def segment_report(df: pd.DataFrame, pred: np.ndarray) -> dict:
    """Error analysis: QWK and mean error per segment."""
    out = {}
    segs = {
        "species": df["Type"].map({1: "dog", 2: "cat"}),
        "age_band": pd.cut(df["Age"], [-1, 3, 12, 36, 1000],
                           labels=["0-3m", "4-12m", "1-3y", "3y+"]).astype(str),
        "photos": pd.cut(df["PhotoAmt"], [-1, 0, 2, 5, 1000],
                         labels=["0", "1-2", "3-5", "6+"]).astype(str),
    }
    y = df["AdoptionSpeed"].to_numpy()
    for name, seg in segs.items():
        rows = {}
        for val in sorted(seg.unique()):
            m = (seg == val).to_numpy()
            if m.sum() < 30:
                continue
            rows[val] = {"n": int(m.sum()), "qwk": round(qwk(y[m], pred[m]), 4),
                         "mean_signed_error": round(float((pred[m] - y[m]).mean()), 3)}
        out[name] = rows
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--text-components", type=int, default=16)
    ap.add_argument("--metadata-dir", type=Path, default=None,
                    help="Vision results per photo (default: <data-dir>/train_metadata)")
    args = ap.parse_args(argv)
    t0 = time.time()

    csv_path = find_train_csv(args.data_dir)
    df = pd.read_csv(csv_path)
    validate_raw(df)
    df = df.dropna(subset=["AdoptionSpeed"]).reset_index(drop=True)
    df["AdoptionSpeed"] = df["AdoptionSpeed"].astype(int)
    df["rescuer_listing_count"] = df.groupby("RescuerID")["RescuerID"].transform("count")

    meta_dir = args.metadata_dir or args.data_dir / "train_metadata"
    if meta_dir.is_dir() and "PetID" in df:
        rows, labels = dataset_photo_features(meta_dir, df["PetID"], df["PhotoAmt"])
        df = pd.concat([df, pd.DataFrame(rows, index=df.index)], axis=1)
        df["ImageLabels"] = labels
        print(f"Photo features from {meta_dir}: "
              f"{df['img_meta_photos'].notna().mean():.1%} of pets have Vision results")
    else:
        print(f"No Vision results at {meta_dir}: photo features will be missing")
    y = df["AdoptionSpeed"].to_numpy()
    groups = df["RescuerID"].to_numpy()
    print(f"Loaded {len(df):,} rows from {csv_path} | {df['RescuerID'].nunique():,} rescuers")

    oof = np.zeros((len(df), N_CLASSES))
    oof_lr = np.zeros((len(df), N_CLASSES))
    fold_id = np.full(len(df), -1)
    best_iters = []
    feature_names = None
    sgkf = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)

    for k, (tr, va) in enumerate(sgkf.split(df, y, groups)):
        fold_id[va] = k
        inner = GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=args.seed + k)
        fit_idx, es_idx = next(inner.split(tr, y[tr], groups[tr]))
        fit_idx, es_idx = tr[fit_idx], tr[es_idx]

        fb = FeatureBuilder(args.text_components, args.seed).fit(df.iloc[fit_idx])
        X_fit = fb.transform(df.iloc[fit_idx], training_rows=True)
        X_es, X_va = fb.transform(df.iloc[es_idx]), fb.transform(df.iloc[va])
        feature_names = list(X_fit.columns)

        booster = train_lgb(X_fit, y[fit_idx], X_es, y[es_idx], fb.categorical_features,
                            args.seed + k)
        best_iters.append(booster.best_iteration)
        oof[va] = booster.predict(X_va, num_iteration=booster.best_iteration)

        # Baseline: logistic regression on tabular features only (no text)
        tab_cols = [c for c in feature_names
                    if not c.startswith(("desc_svd", "img_")) and c != "text_score"]
        lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        lr.fit(pd.concat([X_fit, X_es])[tab_cols], y[np.r_[fit_idx, es_idx]])
        oof_lr[va] = lr.predict_proba(X_va[tab_cols])

        fold_qwk = qwk(y[va], apply_cutoffs(expected_class_index(oof[va]), DEFAULT_CUTOFFS))
        print(f"  fold {k}: best_iter={booster.best_iteration:4d}  "
              f"QWK(default cutoffs)={fold_qwk:.4f}")

    # Cross-fitted cutoffs: fold k's cutoffs are tuned on the other folds only.
    def crossfit_pred(proba):
        ec = expected_class_index(proba)
        pred = np.zeros(len(df), dtype=int)
        for k in range(args.folds):
            m = fold_id == k
            c = tune_cutoffs(ec[~m], y[~m])
            pred[m] = apply_cutoffs(ec[m], c)
        return pred

    pred_lgb = crossfit_pred(oof)
    pred_lr = crossfit_pred(oof_lr)
    majority = int(np.bincount(y).argmax())

    metrics = {
        "lightgbm": {
            "qwk_crossfit_cutoffs": round(qwk(y, pred_lgb), 4),
            "qwk_default_cutoffs": round(qwk(y, apply_cutoffs(expected_class_index(oof),
                                                              DEFAULT_CUTOFFS)), 4),
            "accuracy": round(float(accuracy_score(y, pred_lgb)), 4),
            "log_loss": round(float(log_loss(y, oof, labels=list(range(N_CLASSES)))), 4),
        },
        "baseline_logreg_tabular": {
            "qwk_crossfit_cutoffs": round(qwk(y, pred_lr), 4),
            "accuracy": round(float(accuracy_score(y, pred_lr)), 4),
            "log_loss": round(float(log_loss(y, oof_lr, labels=list(range(N_CLASSES)))), 4),
        },
        "baseline_majority_class": {
            "class": majority,
            "qwk": 0.0,
            "accuracy": round(float((y == majority).mean()), 4),
        },
        "confusion_matrix_lightgbm": confusion_matrix(y, pred_lgb,
                                                      labels=list(range(N_CLASSES))).tolist(),
        "segments_lightgbm": segment_report(df, pred_lgb),
    }

    # Final model on all rows
    final_rounds = max(50, int(np.mean(best_iters) * 1.1))
    fb = FeatureBuilder(args.text_components, args.seed).fit(df)
    X_all = fb.transform(df, training_rows=True)[feature_names]
    final = train_lgb(X_all, y, None, None, fb.categorical_features, args.seed,
                      rounds=final_rounds)
    cutoffs = tune_cutoffs(expected_class_index(oof), y)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    final.save_model(str(args.out_dir / "model.txt"))
    fb.drop_training_scores()  # row-level training data: never ship it with the model
    joblib.dump(fb, args.out_dir / "features.joblib")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    data_hash = file_sha256(csv_path)
    meta = {
        "model_version": f"los-{stamp}-{data_hash[:8]}",
        "trained_at_utc": stamp,
        "train_file_sha256_16": data_hash,
        "n_rows": int(len(df)),
        "n_rescuers": int(df["RescuerID"].nunique()),
        "class_distribution": np.bincount(y, minlength=N_CLASSES).tolist(),
        "feature_names": feature_names,
        "categorical_features": fb.categorical_features,
        "cutoffs": cutoffs,
        "num_boost_round": final_rounds,
        "fold_best_iterations": best_iters,
        "params": LGB_PARAMS,
        "cv": {"scheme": f"StratifiedGroupKFold(n_splits={args.folds}) by RescuerID",
               **metrics},
        "versions": {"lightgbm": lgb.__version__, "sklearn": sklearn.__version__,
                     "pandas": pd.__version__},
    }
    with open(args.out_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    # Out-of-fold predictions for error analysis in the notebook (derived from
    # competition data: keep out of any public repo or image).
    oof_df = pd.DataFrame(oof, columns=[f"p{k}" for k in range(N_CLASSES)])
    oof_df.insert(0, "PetID", df.get("PetID", pd.Series(range(len(df)))))
    oof_df["fold"], oof_df["y"], oof_df["pred"] = fold_id, y, pred_lgb
    oof_df.to_csv(args.out_dir / "oof_predictions.csv", index=False)

    m = metrics
    print("\nCross-validated results (grouped by rescuer)")
    print(f"  LightGBM        QWK {m['lightgbm']['qwk_crossfit_cutoffs']:.4f}  "
          f"acc {m['lightgbm']['accuracy']:.3f}  logloss {m['lightgbm']['log_loss']:.4f}")
    print(f"  LogReg baseline QWK {m['baseline_logreg_tabular']['qwk_crossfit_cutoffs']:.4f}  "
          f"acc {m['baseline_logreg_tabular']['accuracy']:.3f}  "
          f"logloss {m['baseline_logreg_tabular']['log_loss']:.4f}")
    print(f"  Majority class  QWK 0.0000  acc {m['baseline_majority_class']['accuracy']:.3f}")
    print(f"\nWrote {meta['model_version']} to {args.out_dir} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
