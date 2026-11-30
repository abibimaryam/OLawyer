"""Сбор времени внутри конвейера: вызовы LLM (Gemini), векторный поиск по индексу, веб-поиск."""
from __future__ import annotations

import time
from contextlib import contextmanager
from unittest.mock import patch

from llama_index.core.instrumentation import get_dispatcher
from llama_index.core.instrumentation.event_handlers import BaseEventHandler
from llama_index.core.instrumentation.events.llm import (
    LLMChatEndEvent,
    LLMChatStartEvent,
    LLMCompletionEndEvent,
    LLMCompletionStartEvent,
)

import agents


class LLMCounter(BaseEventHandler):
    """Считает вызовы LLM и суммарное время ожидания ответа модели."""

    calls: int = 0
    seconds: float = 0.0
    starts: dict = {}

    @classmethod
    def class_name(cls) -> str:
        return "LLMCounter"

    def handle(self, event, **kwargs) -> None:
        if isinstance(event, (LLMChatStartEvent, LLMCompletionStartEvent)):
            self.calls += 1
            self.starts[event.span_id] = time.perf_counter()
        elif isinstance(event, (LLMChatEndEvent, LLMCompletionEndEvent)):
            t0 = self.starts.pop(event.span_id, None)
            if t0 is not None:
                self.seconds += time.perf_counter() - t0

    def reset(self) -> None:
        self.calls, self.seconds, self.starts = 0, 0.0, {}


_counter = LLMCounter()
get_dispatcher().add_event_handler(_counter)


class Probe:
    def __init__(self):
        self.retrieval_seconds = 0.0     # эмбеддинг запроса + векторный поиск
        self.retrieval_calls = 0
        self.web_seconds = 0.0
        self.web_calls = 0

    @property
    def llm_calls(self) -> int:
        return _counter.calls

    @property
    def llm_seconds(self) -> float:
        return _counter.seconds


@contextmanager
def probe():
    """Внутри блока замеряет LLM, векторный поиск и веб-поиск."""
    _counter.reset()
    p = Probe()
    engine = agents.init_query_engine()
    original_retrieve = engine.aretrieve
    original_web = agents._web_search

    async def timed_retrieve(*args, **kwargs):
        t = time.perf_counter()
        try:
            return await original_retrieve(*args, **kwargs)
        finally:
            p.retrieval_seconds += time.perf_counter() - t
            p.retrieval_calls += 1

    async def timed_web(*args, **kwargs):
        t = time.perf_counter()
        try:
            return await original_web(*args, **kwargs)
        finally:
            p.web_seconds += time.perf_counter() - t
            p.web_calls += 1

    engine.aretrieve = timed_retrieve
    try:
        with patch.object(agents, "_web_search", timed_web):
            yield p
    finally:
        engine.aretrieve = original_retrieve
