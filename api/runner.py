"""Фоновый цикл событий asyncio для вызова асинхронного конвейера агентов из синхронных view Django.

Все запросы выполняются в одном долгоживущем цикле, поэтому клиенты Gemini и модель
эмбеддингов (кэшируются через lru_cache) переиспользуются между запросами.
"""
import asyncio
import threading

_loop: asyncio.AbstractEventLoop | None = None
_lock = threading.Lock()


def _get_loop() -> asyncio.AbstractEventLoop:
    global _loop
    with _lock:
        if _loop is None:
            _loop = asyncio.new_event_loop()
            threading.Thread(target=_loop.run_forever, name="pipeline-loop", daemon=True).start()
        return _loop


def run(coro, timeout: float | None = None):
    """Выполняет корутину в фоновом цикле и ждёт результат (блокирует текущий поток)."""
    return asyncio.run_coroutine_threadsafe(coro, _get_loop()).result(timeout)
