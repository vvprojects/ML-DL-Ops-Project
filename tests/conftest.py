import numpy as np
import pandas as pd
import pytest

from train_pipeline import build_pipeline


@pytest.fixture
def training_data():
    X = pd.DataFrame({"beds": [1, 2, np.nan, 4], "room_type": ["A", "B", "A", "B"]})
    return X, [80, 140, 100, 220]


@pytest.fixture
def fitted(training_data):
    X, y = training_data
    model = build_pipeline(X).set_params(model__max_iter=3, model__min_samples_leaf=1)
    return model.fit(X, y)


@pytest.fixture
def sample():
    return pd.DataFrame({"beds": [np.nan, 3], "room_type": ["new", "A"]})
