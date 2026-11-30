"""Конвейер обработки юридического вопроса: аналитик -> юрист (RAG + веб) -> оценщик рисков -> проверяющий.

Один и тот же конвейер используют Telegram-бот, REST API и бенчмарки.
Для каждого этапа замеряется время выполнения (секунды) — это нужно для мониторинга
(/api/metrics) и анализа производительности.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import agents

MAX_ATTEMPTS = 3   # сколько раз перегенерировать вердикт, если проверяющий его не пропустил


@dataclass
class PipelineResult:
    question: str
    verdict: str = ""
    risks: str = ""
    review: str = ""
    sources: list[dict] = field(default_factory=list)
    passed: bool = False
    attempts: int = 0
    # Время этапов, с. Для verdict/risks/review — сумма по всем попыткам.
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def retrieval_score(self) -> float | None:
        """Максимальная близость найденных фрагментов законодательства к запросу."""
        scores = [s["score"] for s in self.sources if s.get("score") is not None]
        return max(scores) if scores else None

    def to_dict(self) -> dict:
        data = asdict(self)
        data["retrieval_score"] = self.retrieval_score
        return data


async def run_pipeline(question: str, max_attempts: int = MAX_ATTEMPTS) -> PipelineResult:
    result = PipelineResult(question=question)
    timings = result.timings
    for stage in ("conversation", "analyze", "verdict", "risks", "review"):
        timings[stage] = 0.0
    start = time.perf_counter()

    async def timed(stage, coro):
        t0 = time.perf_counter()
        try:
            return await coro
        finally:
            timings[stage] += time.perf_counter() - t0

    conv = await timed("conversation", agents.conversation(question))
    summary = await timed("analyze", agents.analyze(conv))

    while not result.passed and result.attempts < max_attempts:
        result.attempts += 1
        result.verdict, result.sources = await timed(
            "verdict", agents.pass_a_verdict_with_sources(summary)
        )
        result.risks = await timed("risks", agents.risk_estimate_and_forecast(summary, result.verdict))
        result.review, result.passed = await timed("review", agents.review_func(result.verdict, result.risks))

    result.verdict = agents.clean_text(result.verdict)
    result.risks = agents.clean_text(result.risks)
    timings["total"] = time.perf_counter() - start
    return result
