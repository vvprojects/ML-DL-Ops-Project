import pickle
from io import BytesIO
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import app as service
from train_pipeline import build_pipeline, read_s3_csv, save_model, split_snapshot_rows


def test_read_s3_csv():
    body = BytesIO(b"listing_id,price\n1,120\n")
    with patch("train_pipeline.boto3.client") as client:
        client.return_value.get_object.return_value = {"Body": body}
        frame = read_s3_csv("bucket", "data.csv")
        client.return_value.get_object.assert_called_once_with(Bucket="bucket", Key="data.csv")
    assert frame.to_dict("records") == [{"listing_id": 1, "price": 120}]


def test_first_snapshot_per_listing():
    rows = [(f"2026-{month:02d}-01", i, 100) for month, ids in [
        (9, [1, 3, 5, 6]), (3, [1, 2, 2]), (6, [1, 3, 4])
    ] for i in ids]
    frame = pd.DataFrame(rows, columns=["snapshot_date", "listing_id", "price"])
    splits = split_snapshot_rows(frame)
    assert {name: data.listing_id.tolist() for name, data in splits.items()} == {
        "train": [1, 2], "validation": [3, 4], "test": [5, 6]
    }


@pytest.fixture
def fitted():
    X = pd.DataFrame({"beds": [1, 2, np.nan, 4], "room_type": ["A", "B", "A", "B"]})
    model = build_pipeline(X).set_params(model__max_iter=3, model__min_samples_leaf=1)
    return model.fit(X, [80, 140, 100, 220])


@pytest.fixture
def sample():
    return pd.DataFrame({"beds": [np.nan, 3], "room_type": ["new", "A"]})


def test_transform_and_predict(fitted, sample):
    values = fitted.named_steps["preprocess"].transform(sample)
    assert values.shape == (2, 3)
    assert np.isfinite(values).all()
    assert fitted.predict(sample).shape == (2,)


def test_pickle_roundtrip(fitted, sample, tmp_path):
    path = tmp_path / "model.pkl"
    save_model(fitted, path)
    with path.open("rb") as file:
        restored = pickle.load(file)
    np.testing.assert_allclose(restored.predict(sample), fitted.predict(sample))


def test_predict_api(fitted, tmp_path, monkeypatch):
    path = tmp_path / "model.pkl"
    save_model(fitted, path)
    monkeypatch.setattr(service, "MODEL_PATH", path)
    rows = [{"beds": 2, "room_type": "A"}, {"beds": 4, "room_type": "new"}]
    with TestClient(service.app) as client:
        response = client.post("/predict", json={"instances": rows})
        assert response.status_code == 200
        expected = fitted.predict(pd.DataFrame(rows))
        assert response.json()["predictions"] == [round(float(x), 2) for x in expected]
        assert client.post("/predict", json={"instances": [{}]}).status_code == 422
