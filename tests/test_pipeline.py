from unittest.mock import AsyncMock, patch

import pytest

import pipeline

pytestmark = pytest.mark.asyncio


def patch_agents(review_results):
    return patch.multiple(
        "agents",
        conversation=AsyncMock(return_value=[{"role": "user", "content": "вопрос"}]),
        analyze=AsyncMock(return_value="выжимка"),
        pass_a_verdict_with_sources=AsyncMock(
            return_value=("**Вердикт**", [{"title": "ТК РУз", "articles": ["100"], "score": 0.71}])
        ),
        risk_estimate_and_forecast=AsyncMock(return_value="Риски"),
        review_func=AsyncMock(side_effect=review_results),
    )


async def test_pipeline_passes_first_attempt():
    with patch_agents([("ok", True)]):
        result = await pipeline.run_pipeline("Меня уволили")

    assert result.passed is True
    assert result.attempts == 1
    assert result.verdict == "Вердикт"          # Markdown убран clean_text
    assert result.retrieval_score == pytest.approx(0.71)
    assert set(result.timings) == {"conversation", "analyze", "verdict", "risks", "review", "total"}


async def test_pipeline_retries_until_review_passes():
    with patch_agents([("плохо", False), ("ok", True)]):
        result = await pipeline.run_pipeline("Меня уволили")

    assert result.passed is True
    assert result.attempts == 2


async def test_pipeline_stops_after_max_attempts():
    with patch_agents([("плохо", False)] * 3):
        result = await pipeline.run_pipeline("Меня уволили")

    assert result.passed is False
    assert result.attempts == pipeline.MAX_ATTEMPTS
