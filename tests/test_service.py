"""Tests for the FastAPI prediction service."""
from fastapi.testclient import TestClient
import numpy as np

from predict_service import app


def test_health_endpoint():
    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_predict_endpoint_with_dummy_model():
    # install a trivial model so requests succeed
    from sklearn.linear_model import LinearRegression
    app.state.model = LinearRegression()
    # fit to a single sample with 5 features (our default lookback)
    app.state.model.fit(np.zeros((1, 5)), [0])

    client = TestClient(app)
    payload = {"recent_closes": [100, 101, 102, 103, 104]}
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    data = r.json()
    assert "predicted_close" in data
    assert isinstance(data["predicted_close"], float)


if __name__ == "__main__":
    import pytest

    pytest.main(["-q"])
