import numpy as np
import pytest

from ml import synth
from ml.features import FeatureBuilder


@pytest.fixture(scope="module")
def fitted():
    df = synth.make(800, seed=3)
    return df, FeatureBuilder(8).fit(df)


def test_training_rows_get_out_of_fold_text_scores(fitted):
    df, fb = fitted
    oof = fb.transform(df, training_rows=True)["text_score"].to_numpy()
    in_sample = fb.transform(df)["text_score"].to_numpy()
    y = df["AdoptionSpeed"].to_numpy()
    # In-sample scores fit the labels better than honest out-of-fold ones.
    assert np.corrcoef(in_sample, y)[0, 1] > np.corrcoef(oof, y)[0, 1]
    assert not np.allclose(oof, in_sample)


def test_training_rows_flag_rejects_other_rows(fitted):
    df, fb = fitted
    with pytest.raises(ValueError):
        fb.transform(df.iloc[:10], training_rows=True)


def test_new_features_present_and_finite(fitted):
    df, fb = fitted
    X = fb.transform(df.iloc[:20])
    for c in ("breed1_freq", "age_vs_breed_median", "pure_breed", "desc_urgent_words",
              "not_sure_count", "fee_per_month_age", "text_score"):
        assert c in X and np.isfinite(X[c]).all()
