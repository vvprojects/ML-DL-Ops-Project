import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import app as service
from train_pipeline import save_model


@pytest.fixture
def client(fitted, tmp_path, monkeypatch):
    path = tmp_path / "model.pkl"
    save_model(fitted, path)
    monkeypatch.setattr(service, "MODEL_PATH", path)
    with TestClient(service.app) as test_client:
        yield test_client


def test_predict_api(client, fitted):
    rows = [{"beds": 2, "room_type": "A"}, {"beds": 4, "room_type": "new"}]
    response = client.post("/predict", json={"instances": rows})

    assert response.status_code == 200
    expected = fitted.predict(pd.DataFrame(rows))
    assert response.json()["predictions"] == [round(float(x), 2) for x in expected]


@pytest.mark.parametrize("rows", [[], [{}]], ids=["empty_batch", "missing_features"])
def test_predict_api_invalid_input(client, rows):
    response = client.post("/predict", json={"instances": rows})
    assert response.status_code == 422
