"""REST API юридического консультанта.

POST /api/ask      — вопрос -> вердикт, риски, источники (заголовок X-API-Key обязателен)
GET  /api/health   — проверка готовности сервиса
GET  /api/metrics  — метрики мониторинга (JSON)
GET  /api/metrics/prometheus — те же метрики в формате Prometheus
"""
import hmac
import logging
import os
from pathlib import Path

from django.http import HttpResponse
from rest_framework import serializers, status
from rest_framework.permissions import BasePermission
from rest_framework.response import Response
from rest_framework.throttling import AnonRateThrottle
from rest_framework.views import APIView

from agents import format_sources
from api import runner
from api.metrics import metrics
from pipeline import run_pipeline

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PIPELINE_TIMEOUT = float(os.getenv("PIPELINE_TIMEOUT", "600"))


class HasApiKey(BasePermission):
    """Доступ только с ключом из переменной окружения API_KEY (заголовок X-API-Key)."""

    message = "Неверный или отсутствующий X-API-Key"

    def has_permission(self, request, view):
        expected = os.getenv("API_KEY")
        provided = request.headers.get("X-API-Key", "")
        return bool(expected) and hmac.compare_digest(provided.encode(), expected.encode())


class AskThrottle(AnonRateThrottle):
    # Каждый запрос — 5–15 обращений к Gemini, поэтому ограничиваем частоту
    rate = os.getenv("API_ASK_RATE", "10/min")


class AskSerializer(serializers.Serializer):
    question = serializers.CharField(min_length=5, max_length=4000, trim_whitespace=True)


class AskView(APIView):
    authentication_classes = []
    permission_classes = [HasApiKey]
    throttle_classes = [AskThrottle]

    def post(self, request):
        serializer = AskSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        question = serializer.validated_data["question"]

        metrics.start_request()
        try:
            result = runner.run(run_pipeline(question), timeout=PIPELINE_TIMEOUT)
        except Exception:
            metrics.finish_request(error=True)
            logger.exception("Ошибка конвейера агентов")
            return Response(
                {"detail": "Ошибка при обработке запроса"},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )
        metrics.finish_request(result)

        return Response({
            "verdict": result.verdict,
            "risks": result.risks,
            "sources": [
                {k: v for k, v in s.items() if k in ("title", "articles", "url", "score")}
                for s in result.sources
            ],
            "sources_text": format_sources(result.sources),
            "review_passed": result.passed,
            "attempts": result.attempts,
            "timings": {k: round(v, 3) for k, v in result.timings.items()},
            "disclaimer": "Ответ сформирован ИИ, носит справочный характер и не заменяет консультацию юриста.",
        })


class HealthView(APIView):
    authentication_classes = []
    permission_classes = []

    def get(self, request):
        checks = {
            "vector_index": (PROJECT_ROOT / "vector_index" / "docstore.json").exists(),
            "gemini_api_key": bool(os.getenv("GEMINI_API_KEY")),
            "api_key_configured": bool(os.getenv("API_KEY")),
        }
        ok = all(checks.values())
        return Response(
            {
                "status": "ok" if ok else "degraded",
                "checks": checks,
                "embedding_backend": os.getenv("EMBED_BACKEND", "torch"),
            },
            status=status.HTTP_200_OK if ok else status.HTTP_503_SERVICE_UNAVAILABLE,
        )


class MetricsView(APIView):
    authentication_classes = []
    permission_classes = []

    def get(self, request):
        return Response(metrics.snapshot())


def prometheus_metrics(request):
    return HttpResponse(metrics.prometheus(), content_type="text/plain; version=0.0.4")
