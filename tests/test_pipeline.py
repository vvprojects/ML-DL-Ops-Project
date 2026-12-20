import pickle

import numpy as np

from train_pipeline import build_pipeline, save_model


def test_transform_and_predict(fitted, sample):
    values = fitted.named_steps["preprocess"].transform(sample)
    np.testing.assert_allclose(values, [[0, 0, 2], [1, 0, 3]])

    predictions = fitted.predict(sample)
    assert predictions.shape == (2,)
    assert np.isfinite(predictions).all()


def test_native_encoding(training_data, sample):
    X, y = training_data
    model = build_pipeline(X, encoding="native")
    model.set_params(model__max_iter=3, model__min_samples_leaf=1)
    model.fit(X, y)

    values = model.named_steps["preprocess"].transform(sample)
    assert np.isnan(values[0, 0])
    predictions = model.predict(sample)
    assert predictions.shape == (2,)
    assert np.isfinite(predictions).all()


def test_pickle_roundtrip(fitted, sample, tmp_path):
    path = tmp_path / "model.pkl"
    save_model(fitted, path)
    with path.open("rb") as file:
        restored = pickle.load(file)
    np.testing.assert_allclose(restored.predict(sample), fitted.predict(sample))
