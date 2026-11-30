"""Мониторинг сервиса: задержка, число запросов и ошибок, ресурсы процесса и дрейф качества поиска.

Метрики хранятся в памяти процесса (скользящее окно последних запросов) и отдаются
через GET /api/metrics (JSON) и GET /api/metrics/prometheus (формат Prometheus).

Дрейф: в LLM-системе с RAG сама модель не переобучается, но может деградировать качество
поиска (новые типы вопросов, устаревшая база законов). Поэтому отслеживается средняя
близость найденных фрагментов к запросу (retrieval score) и доля ответов, прошедших
проверку. Если среднее по последним запросам упало ниже эталона на DRIFT_THRESHOLD,
выставляется флаг drift_detected.
"""
from __future__ import annotations

import os
import threading
import time
from collections import deque
from statistics import mean

import psutil

WINDOW = 200                         # сколько последних запросов учитывать
DRIFT_WINDOW = 20                    # по скольким последним запросам считать дрейф
DRIFT_THRESHOLD = float(os.getenv("DRIFT_THRESHOLD", "0.05"))
# Эталонная средняя близость поиска; измерена бенчмарком (benchmarks/results/pipeline.json)
RETRIEVAL_BASELINE = os.getenv("RETRIEVAL_SCORE_BASELINE")


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    idx = min(len(values) - 1, max(0, round(q / 100 * (len(values) - 1))))
    return values[idx]


class Metrics:
    def __init__(self):
        self._lock = threading.Lock()
        self.started_at = time.time()
        self.requests_total = 0
        self.errors_total = 0
        self.in_progress = 0
        self.latency: deque[float] = deque(maxlen=WINDOW)
        self.stage_latency: dict[str, deque[float]] = {}
        self.retrieval_scores: deque[float] = deque(maxlen=WINDOW)
        self.review_passed: deque[bool] = deque(maxlen=WINDOW)
        self.attempts: deque[int] = deque(maxlen=WINDOW)
        self._process = psutil.Process()
        self._process.cpu_percent(None)  # первый вызов «заводит» счётчик CPU

    def start_request(self) -> None:
        with self._lock:
            self.requests_total += 1
            self.in_progress += 1

    def finish_request(self, result=None, error: bool = False) -> None:
        with self._lock:
            self.in_progress -= 1
            if error or result is None:
                self.errors_total += 1
                return
            self.latency.append(result.timings["total"])
            for stage, seconds in result.timings.items():
                if stage != "total":
                    self.stage_latency.setdefault(stage, deque(maxlen=WINDOW)).append(seconds)
            if result.retrieval_score is not None:
                self.retrieval_scores.append(result.retrieval_score)
            self.review_passed.append(result.passed)
            self.attempts.append(result.attempts)

    def _drift(self) -> dict:
        recent = list(self.retrieval_scores)[-DRIFT_WINDOW:]
        if RETRIEVAL_BASELINE is not None:
            baseline = float(RETRIEVAL_BASELINE)
        elif len(self.retrieval_scores) >= 2 * DRIFT_WINDOW:
            baseline = mean(list(self.retrieval_scores)[:DRIFT_WINDOW])  # первые запросы как эталон
        else:
            baseline = None
        recent_mean = mean(recent) if recent else None
        detected = (
            baseline is not None and recent_mean is not None
            and len(recent) >= min(DRIFT_WINDOW, 5)
            and baseline - recent_mean > DRIFT_THRESHOLD
        )
        return {
            "retrieval_score_baseline": baseline,
            "retrieval_score_recent": recent_mean,
            "threshold": DRIFT_THRESHOLD,
            "drift_detected": detected,
        }

    def snapshot(self) -> dict:
        with self._lock:
            lat = list(self.latency)
            mem = self._process.memory_info()
            return {
                "uptime_seconds": round(time.time() - self.started_at, 1),
                "requests_total": self.requests_total,
                "errors_total": self.errors_total,
                "in_progress": self.in_progress,
                "latency_seconds": {
                    "count": len(lat),
                    "avg": mean(lat) if lat else None,
                    "p50": _percentile(lat, 50),
                    "p95": _percentile(lat, 95),
                    "max": max(lat) if lat else None,
                },
                "stage_latency_avg_seconds": {s: mean(v) for s, v in self.stage_latency.items() if v},
                "quality": {
                    "review_pass_rate": mean(self.review_passed) if self.review_passed else None,
                    "avg_attempts": mean(self.attempts) if self.attempts else None,
                    "retrieval_score_avg": mean(self.retrieval_scores) if self.retrieval_scores else None,
                },
                "drift": self._drift(),
                "resources": {
                    "process_rss_mb": round(mem.rss / 2**20, 1),
                    "process_cpu_percent": self._process.cpu_percent(None),
                    "process_threads": self._process.num_threads(),
                    "system_memory_percent": psutil.virtual_memory().percent,
                    "cpu_count": psutil.cpu_count(),
                },
                "embedding_backend": os.getenv("EMBED_BACKEND", "torch"),
            }

    def prometheus(self) -> str:
        s = self.snapshot()
        lines = [
            "# TYPE onlinelawyer_requests_total counter",
            f"onlinelawyer_requests_total {s['requests_total']}",
            "# TYPE onlinelawyer_errors_total counter",
            f"onlinelawyer_errors_total {s['errors_total']}",
            "# TYPE onlinelawyer_in_progress gauge",
            f"onlinelawyer_in_progress {s['in_progress']}",
            "# TYPE onlinelawyer_latency_seconds summary",
        ]
        for q in ("p50", "p95"):
            if s["latency_seconds"][q] is not None:
                lines.append(
                    f'onlinelawyer_latency_seconds{{quantile="0.{q[1:]}"}} {s["latency_seconds"][q]:.3f}'
                )
        lines.append("# TYPE onlinelawyer_stage_latency_seconds gauge")
        for stage, v in s["stage_latency_avg_seconds"].items():
            lines.append(f'onlinelawyer_stage_latency_seconds{{stage="{stage}"}} {v:.3f}')
        for key, value in s["quality"].items():
            if value is not None:
                lines += [f"# TYPE onlinelawyer_{key} gauge", f"onlinelawyer_{key} {float(value):.4f}"]
        lines += [
            "# TYPE onlinelawyer_drift_detected gauge",
            f"onlinelawyer_drift_detected {int(s['drift']['drift_detected'])}",
            "# TYPE onlinelawyer_process_rss_megabytes gauge",
            f"onlinelawyer_process_rss_megabytes {s['resources']['process_rss_mb']}",
            "# TYPE onlinelawyer_process_cpu_percent gauge",
            f"onlinelawyer_process_cpu_percent {s['resources']['process_cpu_percent']}",
        ]
        return "\n".join(lines) + "\n"


metrics = Metrics()
