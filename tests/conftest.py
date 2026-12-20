from pathlib import Path

import pandas as pd
import pytest

from train_pipeline import build_pipeline, split_by_snapshot


@pytest.fixture
def listings():
    return pd.read_csv(Path(__file__).with_name("listings_sample.csv"))


@pytest.fixture
def splits(listings):
    return split_by_snapshot(listings)


@pytest.fixture
def london_model(splits):
    X, y = splits["train"]
    model = build_pipeline(X)
    model.set_params(model__max_iter=5, model__min_samples_leaf=1)
    return model.fit(X, y)
