import json

import pytest
from fastapi.testclient import TestClient

from api import app as service
from train_pipeline import save_model


@pytest.fixture
def london_client(london_model, tmp_path, monkeypatch):
    path = tmp_path / "london.pkl"
    save_model(london_model, path)
    monkeypatch.setattr(service, "MODEL_PATH", path)
    with TestClient(service.app) as client:
        yield client


def test_batch_predictions(london_client, london_model, splits):
    X, _ = splits["test"]
    # Меняем порядок полей JSON. Пропуски в JSON передаются как null.
    rows = json.loads(X.iloc[:, ::-1].to_json(orient="records"))
    response = london_client.post("/predict", json={"instances": rows})
    assert response.status_code == 200
    expected = [round(float(p), 2) for p in london_model.predict(X)]
    assert response.json()["predictions"] == expected


def test_missing_district(london_client, splits):
    X, _ = splits["test"]
    rows = json.loads(X.drop(columns="neighbourhood_cleansed").to_json(orient="records"))
    response = london_client.post("/predict", json={"instances": rows})
    assert response.status_code == 422
    assert "neighbourhood_cleansed" in response.json()["detail"]
