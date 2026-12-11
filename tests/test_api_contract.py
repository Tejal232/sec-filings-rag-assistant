"""API contract: health without index; 503s with machine-readable reason."""

from __future__ import annotations

import pytest

from secrag.api.app import create_app
from secrag.config import Settings
from secrag.pipeline import Pipeline


@pytest.fixture()
def client(tmp_path):
    fastapi_testclient = pytest.importorskip("fastapi.testclient")
    settings = Settings(index_dir=tmp_path / "indexes", data_dir=tmp_path / "data")
    app = create_app(settings=settings, pipeline=Pipeline.from_settings(settings))
    return fastapi_testclient.TestClient(app)


def test_health_returns_ok_without_index(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["index_ready"] is False


def test_ask_returns_503_with_hint_before_index(client):
    resp = client.post("/v1/ask", json={"question": "What was FY2024 net sales?"})
    assert resp.status_code == 503
    detail = resp.json()["detail"]
    assert detail["error"] == "index_not_built"
    assert "ingest" in detail["hint"]


def test_search_returns_503_before_index(client):
    assert client.post("/v1/search", json={"question": "goodwill impairment"}).status_code == 503


def test_rejects_too_short_question(client):
    assert client.post("/v1/ask", json={"question": "hi"}).status_code == 422
