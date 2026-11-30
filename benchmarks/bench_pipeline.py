"""Замер полного конвейера агентов на реальных вопросах (обращается к Gemini API, тратит квоту).

Для каждого вопроса: время этапов (аналитик, юрист, оценщик рисков, проверяющий), число попыток,
число вызовов LLM и время ожидания Gemini, время векторного поиска и веб-поиска.
Отдельно замеряется «холодный старт» — загрузка модели эмбеддингов и индекса.

Запуск:  python benchmarks/bench_pipeline.py [--pause 20]
Результаты: benchmarks/results/pipeline.json, pipeline.md, pipeline_stages.png
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.chdir(ROOT)  # agents.init_query_engine ищет ./vector_index

import agents  # noqa: E402
from instrumentation import probe  # noqa: E402
from pipeline import run_pipeline  # noqa: E402
from questions import PIPELINE_QUESTIONS  # noqa: E402

RESULTS = ROOT / "benchmarks" / "results"
STAGES = [("analyze", "Аналитик"), ("verdict", "Юрист (RAG + веб)"), ("risks", "Оценщик рисков"), ("review", "Проверяющий")]


async def bench(pause: float) -> dict:
    t = time.perf_counter()
    agents.init_query_engine()
    cold_start = time.perf_counter() - t
    print(f"Холодный старт (модель эмбеддингов + индекс): {cold_start:.1f} с", flush=True)

    runs = []
    for i, q in enumerate(PIPELINE_QUESTIONS, 1):
        with probe() as p:
            result = await run_pipeline(q)
        run = {
            "question": q,
            "timings": result.timings,
            "attempts": result.attempts,
            "review_passed": result.passed,
            "retrieval_score": result.retrieval_score,
            "sources": len(result.sources),
            "verdict_words": len(result.verdict.split()),
            "llm_calls": p.llm_calls,
            "llm_seconds": p.llm_seconds,
            "retrieval_calls": p.retrieval_calls,
            "retrieval_seconds": p.retrieval_seconds,
            "web_calls": p.web_calls,
            "web_seconds": p.web_seconds,
            "error": result.verdict.startswith("Ошибка"),
            "verdict": result.verdict,
        }
        runs.append(run)
        print(
            f"[{i}/{len(PIPELINE_QUESTIONS)}] {result.timings['total']:.1f} с, попыток {result.attempts}, "
            f"LLM {p.llm_calls} вызовов / {p.llm_seconds:.1f} с, поиск {p.retrieval_seconds:.2f} с, "
            f"веб {p.web_seconds:.1f} с, проверка: {result.passed}",
            flush=True,
        )
        if i < len(PIPELINE_QUESTIONS):
            await asyncio.sleep(pause)   # лимит запросов в минуту у Gemini API
    return {"cold_start_seconds": cold_start, "embedding_backend": os.getenv("EMBED_BACKEND", "torch"),
            "llm_model": os.getenv("GEMINI_MODEL", "gemini-2.5-flash"), "runs": runs}


def summarize(data: dict) -> dict:
    runs = [r for r in data["runs"] if not r["error"]]
    total = [r["timings"]["total"] for r in runs]

    def avg(key):
        return statistics.mean(key(r) for r in runs)

    return {
        "questions": len(data["runs"]),
        "errors": len(data["runs"]) - len(runs),
        "total_mean": statistics.mean(total),
        "total_median": statistics.median(total),
        "total_min": min(total),
        "total_max": max(total),
        "stage_mean": {s: avg(lambda r, s=s: r["timings"][s]) for s, _ in STAGES},
        "llm_calls_mean": avg(lambda r: r["llm_calls"]),
        "llm_seconds_mean": avg(lambda r: r["llm_seconds"]),
        "llm_share": avg(lambda r: r["llm_seconds"]) / statistics.mean(total),
        "retrieval_seconds_mean": avg(lambda r: r["retrieval_seconds"]),
        "retrieval_calls_mean": avg(lambda r: r["retrieval_calls"]),
        "web_seconds_mean": avg(lambda r: r["web_seconds"]),
        "attempts_mean": avg(lambda r: r["attempts"]),
        "review_pass_rate": avg(lambda r: r["review_passed"]),
        "retrieval_score_mean": statistics.mean(r["retrieval_score"] for r in runs if r["retrieval_score"] is not None)
        if any(r["retrieval_score"] is not None for r in runs) else None,
        "throughput_questions_per_hour_sequential": 3600 / statistics.mean(total),
    }


def report(data: dict) -> None:
    s = data["summary"]
    lines = [
        f"LLM: {data['llm_model']}, эмбеддинги: {data['embedding_backend']}, вопросов: {s['questions']}, ошибок: {s['errors']}",
        f"Холодный старт (загрузка модели эмбеддингов и индекса): {data['cold_start_seconds']:.1f} с",
        "",
        "| № | Время, с | Аналитик | Юрист | Риски | Проверка | Попыток | Вызовов LLM | Время LLM, с | Поиск по индексу, с | Веб-поиск, с | Проверка пройдена |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for i, r in enumerate(data["runs"], 1):
        t = r["timings"]
        lines.append(
            f"| {i} | {t['total']:.1f} | {t['analyze']:.1f} | {t['verdict']:.1f} | {t['risks']:.1f} | {t['review']:.1f} | "
            f"{r['attempts']} | {r['llm_calls']} | {r['llm_seconds']:.1f} | {r['retrieval_seconds']:.2f} | "
            f"{r['web_seconds']:.1f} | {'да' if r['review_passed'] else 'нет'} |"
        )
    lines += [
        "",
        f"Среднее время ответа: {s['total_mean']:.1f} с (медиана {s['total_median']:.1f}, мин {s['total_min']:.1f}, макс {s['total_max']:.1f}).",
        f"Доля ожидания Gemini: {s['llm_share'] * 100:.0f}% ({s['llm_calls_mean']:.1f} вызовов LLM на вопрос).",
        f"Векторный поиск: {s['retrieval_seconds_mean']:.2f} с на вопрос ({s['retrieval_calls_mean']:.1f} обращений), "
        f"веб-поиск: {s['web_seconds_mean']:.1f} с.",
        f"Проверку прошли с первой попытки или после повторов: {s['review_pass_rate'] * 100:.0f}%, среднее число попыток {s['attempts_mean']:.2f}.",
        f"Средняя близость найденных фрагментов (retrieval score): {s['retrieval_score_mean']:.3f}"
        if s["retrieval_score_mean"] is not None else "",
        f"Пропускная способность при последовательной обработке: ~{s['throughput_questions_per_hour_sequential']:.0f} вопросов/час на один процесс.",
    ]
    (RESULTS / "pipeline.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def chart(data: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = data["runs"]
    labels = [f"Q{i}" for i in range(1, len(runs) + 1)]
    colors = ["#4c78a8", "#f58518", "#54a24b", "#b279a2"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [3, 2]})

    bottom = [0.0] * len(runs)
    for (stage, name), color in zip(STAGES, colors):
        vals = [r["timings"][stage] for r in runs]
        axes[0].bar(labels, vals, bottom=bottom, label=name, color=color)
        bottom = [b + v for b, v in zip(bottom, vals)]
    axes[0].set_ylabel("секунды")
    axes[0].set_title("Время обработки вопроса по этапам")
    axes[0].legend(fontsize=8)
    axes[0].spines[["top", "right"]].set_visible(False)

    s = data["summary"]
    other = max(0.0, s["total_mean"] - s["llm_seconds_mean"] - s["retrieval_seconds_mean"] - s["web_seconds_mean"])
    parts = [("Ожидание Gemini", s["llm_seconds_mean"]), ("Векторный поиск", s["retrieval_seconds_mean"]),
             ("Веб-поиск", s["web_seconds_mean"]), ("Прочее", other)]
    parts = [(n, v) for n, v in parts if v > 0]
    axes[1].pie([v for _, v in parts], labels=[f"{n}\n{v:.1f} с" for n, v in parts],
                colors=["#e45756", "#4c78a8", "#72b7b2", "#bab0ac"][:len(parts)], autopct="%1.0f%%",
                textprops={"fontsize": 8})
    axes[1].set_title("Из чего складывается среднее время ответа")
    fig.tight_layout()
    fig.savefig(RESULTS / "pipeline_stages.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pause", type=float, default=20, help="пауза между вопросами, с")
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    data = asyncio.run(bench(args.pause))
    data["summary"] = summarize(data)
    (RESULTS / "pipeline.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    report(data)
    chart(data)
    print((RESULTS / "pipeline.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
