from django.urls import path

from api.views import AskView, HealthView, MetricsView, prometheus_metrics

urlpatterns = [
    path("ask", AskView.as_view(), name="api-ask"),
    path("health", HealthView.as_view(), name="api-health"),
    path("metrics", MetricsView.as_view(), name="api-metrics"),
    path("metrics/prometheus", prometheus_metrics, name="api-metrics-prometheus"),
]
