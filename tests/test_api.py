import os
from unittest.mock import patch

import django
import pytest

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "OnlineLawyer.settings")
django.setup()

from django.conf import settings  # noqa: E402

if "testserver" not in settings.ALLOWED_HOSTS:       # хост тестового клиента Django
    settings.ALLOWED_HOSTS.append("testserver")

from rest_framework.test import APIClient  # noqa: E402

from api import metrics as metrics_module  # noqa: E402
from api.metrics import Metrics  # noqa: E402
from pipeline import PipelineResult  # noqa: E402

API_KEY = "test-key"


@pytest.fixture(autouse=True)
def fresh_state(monkeypatch):
    monkeypatch.setenv("API_KEY", API_KEY)
    fresh = Metrics()
    monkeypatch.setattr(metrics_module, "metrics", fresh)
    monkeypatch.setattr("api.views.metrics", fresh)
    from django.core.cache import cache
    cache.clear()  # сбрасываем счётчики throttling
    return fresh


@pytest.fixture
def client():
    return APIClient()


def fake_result(question="вопрос"):
    return PipelineResult(
        question=question, verdict="Вердикт", risks="Риски", review="ok",
        sources=[{"title": "Трудовой кодекс", "articles": ["100"], "score": 0.7, "doc_key": None}],
        passed=True, attempts=1,
        timings={"conversation": 0.0, "analyze": 1.0, "verdict": 2.0, "risks": 1.0, "review": 1.0, "total": 5.0},
    )


def test_ask_requires_api_key(client):
    resp = client.post("/api/ask", {"question": "Меня уволили"}, format="json")
    assert resp.status_code == 403


def test_ask_rejects_wrong_api_key(client):
    resp = client.post("/api/ask", {"question": "Меня уволили"}, format="json", HTTP_X_API_KEY="bad")
    assert resp.status_code == 403


def test_ask_validates_question(client):
    resp = client.post("/api/ask", {"question": "?"}, format="json", HTTP_X_API_KEY=API_KEY)
    assert resp.status_code == 400


def test_ask_returns_answer_and_updates_metrics(client, fresh_state):
    with patch("api.views.runner.run", side_effect=lambda coro, timeout=None: (coro.close(), fake_result())[1]):
        resp = client.post("/api/ask", {"question": "Меня уволили"}, format="json", HTTP_X_API_KEY=API_KEY)

    assert resp.status_code == 200
    body = resp.json()
    assert body["verdict"] == "Вердикт"
    assert body["review_passed"] is True
    assert body["sources"][0]["title"] == "Трудовой кодекс"
    assert "doc_key" not in body["sources"][0]

    snap = fresh_state.snapshot()
    assert snap["requests_total"] == 1
    assert snap["latency_seconds"]["p50"] == 5.0
    assert snap["quality"]["retrieval_score_avg"] == pytest.approx(0.7)


def test_ask_pipeline_error_returns_500(client, fresh_state):
    def boom(coro, timeout=None):
        coro.close()
        raise RuntimeError("Gemini недоступен")

    with patch("api.views.runner.run", side_effect=boom):
        resp = client.post("/api/ask", {"question": "Меня уволили"}, format="json", HTTP_X_API_KEY=API_KEY)

    assert resp.status_code == 500
    assert "Gemini" not in resp.json()["detail"]      # детали ошибки наружу не отдаём
    assert fresh_state.snapshot()["errors_total"] == 1


def test_health(client, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    resp = client.get("/api/health")
    assert resp.json()["checks"]["api_key_configured"] is True
    assert resp.status_code in (200, 503)


def test_metrics_json_and_prometheus(client):
    assert "requests_total" in client.get("/api/metrics").json()
    resp = client.get("/api/metrics/prometheus")
    assert resp.status_code == 200
    assert b"onlinelawyer_requests_total 0" in resp.content


def test_drift_detected_when_retrieval_degrades(monkeypatch):
    monkeypatch.setattr("api.metrics.RETRIEVAL_BASELINE", "0.70")
    m = Metrics()
    for _ in range(10):
        r = fake_result()
        r.sources[0]["score"] = 0.55
        m.start_request()
        m.finish_request(r)
    drift = m.snapshot()["drift"]
    assert drift["drift_detected"] is True
    assert drift["retrieval_score_recent"] == pytest.approx(0.55)
