"""Бенчмарк модели эмбеддингов на CPU: PyTorch vs ONNX Runtime FP32 vs ONNX Runtime INT8.

Замеряет для каждой версии модели (в отдельном процессе, чтобы память не смешивалась):
  * размер модели на диске, время загрузки, прирост памяти процесса (RSS);
  * задержку одного запроса (batch=1): среднее, p50, p95;
  * пропускную способность на реальных фрагментах законов из индекса (текстов/с);
  * качество: косинус с эталоном PyTorch и совпадение top-k при поиске по индексу;
  * время векторного поиска по индексу (LlamaIndex SimpleVectorStore).

Запуск (из корня проекта):
    python benchmarks/bench_embeddings.py
Результаты: benchmarks/results/embeddings.json, embeddings.md и графики *.png
"""
from __future__ import annotations

import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from questions import QUERIES  # noqa: E402

RESULTS = ROOT / "benchmarks" / "results"
BACKENDS = ["torch", "onnx", "onnx-int8"]
LABELS = {"torch": "PyTorch FP32", "onnx": "ONNX Runtime FP32", "onnx-int8": "ONNX Runtime INT8"}
N_CHUNKS = 48          # фрагментов законов для замера пропускной способности
BATCH = 8
WARMUP = 3


def load_chunks(n: int) -> list[str]:
    data = json.loads((ROOT / "vector_index" / "docstore.json").read_text(encoding="utf-8"))
    nodes = data["docstore/data"]
    texts = [v["__data__"]["text"] for v in nodes.values() if v["__data__"].get("text")]
    step = max(1, len(texts) // n)
    return texts[::step][:n]


def model_size_mb(backend: str) -> float:
    import embeddings_onnx as eo

    if backend == "torch":
        weights = list(eo.HF_CACHE_DIR.rglob("model.safetensors")) + list(eo.HF_CACHE_DIR.rglob("pytorch_model.bin"))
        return max(f.stat().st_size for f in weights) / 2**20   # файл весов
    return eo.onnx_path(quantized=backend == "onnx-int8").stat().st_size / 2**20


# ---------- замер одной версии модели (выполняется в дочернем процессе) ----------

def worker(backend: str, out_file: Path) -> None:
    import psutil

    import embeddings_onnx as eo

    proc = psutil.Process()
    rss0 = proc.memory_info().rss
    t0 = time.perf_counter()
    if backend == "torch":
        model = eo.build_embed_model("torch")
        encode = lambda texts: np.array(model._get_text_embeddings(texts))  # noqa: E731
    else:
        embedder = eo.OnnxEmbedder(quantized=backend == "onnx-int8")
        encode = embedder.encode
    load_s = time.perf_counter() - t0
    rss_loaded = proc.memory_info().rss

    for q in QUERIES[:WARMUP]:
        encode([q])

    lat = []
    query_vecs = []
    for q in QUERIES:
        t = time.perf_counter()
        query_vecs.append(encode([q])[0])
        lat.append((time.perf_counter() - t) * 1000)

    chunks = load_chunks(N_CHUNKS)
    t = time.perf_counter()
    for i in range(0, len(chunks), BATCH):
        encode(chunks[i:i + BATCH])
    thr_s = time.perf_counter() - t

    lat_sorted = sorted(lat)
    result = {
        "backend": backend,
        "model_size_mb": model_size_mb(backend),
        "load_seconds": load_s,
        "rss_after_load_mb": (rss_loaded - rss0) / 2**20,
        "rss_peak_mb": proc.memory_info().rss / 2**20,
        "latency_ms": {
            "mean": statistics.mean(lat),
            "p50": statistics.median(lat),
            "p95": lat_sorted[int(0.95 * (len(lat_sorted) - 1))],
            "min": lat_sorted[0],
        },
        "throughput_texts_per_s": len(chunks) / thr_s,
        "throughput_chunks": len(chunks),
        "throughput_batch": BATCH,
    }
    np.save(out_file.with_suffix(".npy"), np.array(query_vecs))
    out_file.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------- сравнение качества поиска ----------

def retrieval_eval(query_vecs: dict[str, np.ndarray]) -> dict:
    from llama_index.core.vector_stores import SimpleVectorStore
    from llama_index.core.vector_stores.types import VectorStoreQuery

    t = time.perf_counter()
    store = SimpleVectorStore.from_persist_path(str(ROOT / "vector_index" / "default__vector_store.json"))
    load_s = time.perf_counter() - t
    n_vectors = len(store.data.embedding_dict)

    def topk(vec, k):
        res = store.query(VectorStoreQuery(query_embedding=vec.tolist(), similarity_top_k=k))
        return res.ids, res.similarities

    # Время векторного поиска (top-2, как в query engine агента-юриста)
    times = []
    for v in query_vecs["torch"]:
        t = time.perf_counter()
        topk(v, 2)
        times.append((time.perf_counter() - t) * 1000)

    ref = {k: [topk(v, k)[0] for v in query_vecs["torch"]] for k in (2, 5)}
    quality = {}
    for backend, vecs in query_vecs.items():
        cos = (vecs * query_vecs["torch"]).sum(axis=1)
        overlap = {}
        for k in (2, 5):
            hits = [len(set(topk(v, k)[0]) & set(r)) / k for v, r in zip(vecs, ref[k])]
            overlap[f"top{k}_overlap"] = statistics.mean(hits)
        top1_scores = [topk(v, 1)[1][0] for v in vecs]
        quality[backend] = {
            "cosine_vs_torch_mean": float(cos.mean()),
            "cosine_vs_torch_min": float(cos.min()),
            "top1_similarity_mean": float(statistics.mean(top1_scores)),
            **overlap,
        }
    return {
        "index_vectors": n_vectors,
        "index_load_seconds": load_s,
        "search_ms_mean": statistics.mean(times),
        "search_ms_p95": sorted(times)[int(0.95 * (len(times) - 1))],
        "quality": quality,
    }


def cpu_info() -> dict:
    import psutil

    name = platform.processor()
    if sys.platform == "win32":
        try:
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                capture_output=True, text=True, timeout=30,
            ).stdout.strip()
            name = out or name
        except Exception:
            pass
    return {
        "cpu": name,
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "os": platform.platform(),
        "python": platform.python_version(),
    }


def make_charts(results: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [LABELS[b] for b in BACKENDS]
    runs = results["backends"]
    colors = ["#8c8c8c", "#4c78a8", "#2f9e44"]

    def bar(ax, values, title, unit, fmt="{:.0f}"):
        bars = ax.bar(names, values, color=colors)
        ax.set_title(title)
        ax.set_ylabel(unit)
        ax.bar_label(bars, labels=[fmt.format(v) for v in values], padding=2)
        ax.tick_params(axis="x", labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    bar(axes[0, 0], [runs[b]["latency_ms"]["p50"] for b in BACKENDS], "Задержка запроса (p50, batch=1)", "мс")
    bar(axes[0, 1], [runs[b]["throughput_texts_per_s"] for b in BACKENDS],
        f"Пропускная способность (фрагменты законов, batch={BATCH})", "текстов/с", "{:.1f}")
    bar(axes[1, 0], [runs[b]["model_size_mb"] for b in BACKENDS], "Размер модели на диске", "МБ")
    bar(axes[1, 1], [runs[b]["rss_peak_mb"] for b in BACKENDS], "Память процесса после прогона (RSS)", "МБ")
    fig.suptitle(f"Модель эмбеддингов sbert_large_mt_nlu_ru на CPU: {results['system']['cpu']}", fontsize=11)
    fig.tight_layout()
    fig.savefig(RESULTS / "embeddings_benchmark.png", dpi=150)
    plt.close(fig)

    q = results["retrieval"]["quality"]
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(BACKENDS))
    for i, (key, label) in enumerate([("top2_overlap", "совпадение top-2"), ("top5_overlap", "совпадение top-5")]):
        vals = [q[b][key] * 100 for b in BACKENDS]
        bars = ax.bar(x + (i - 0.5) * 0.35, vals, 0.35, label=label, color=["#4c78a8", "#f58518"][i])
        ax.bar_label(bars, labels=[f"{v:.0f}%" for v in vals], padding=2, fontsize=8)
    ax.set_xticks(x, names, fontsize=8)
    ax.set_ylim(0, 110)
    ax.set_ylabel("% документов, совпадающих с PyTorch")
    ax.set_title("Качество поиска по индексу законов после оптимизации")
    ax.legend(loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(RESULTS / "retrieval_quality.png", dpi=150)
    plt.close(fig)


def write_markdown(results: dict) -> None:
    runs, q = results["backends"], results["retrieval"]["quality"]
    base = runs["torch"]
    lines = [
        f"Система: {results['system']['cpu']}, {results['system']['physical_cores']} физ. ядер, "
        f"{results['system']['ram_gb']} ГБ RAM, {results['system']['os']}",
        "",
        "| Показатель | " + " | ".join(LABELS[b] for b in BACKENDS) + " |",
        "|---|" + "---|" * len(BACKENDS),
    ]

    def row(title, fn, fmt):
        lines.append(f"| {title} | " + " | ".join(fmt.format(fn(b)) for b in BACKENDS) + " |")

    row("Размер модели, МБ", lambda b: runs[b]["model_size_mb"], "{:.0f}")
    row("Время загрузки, с", lambda b: runs[b]["load_seconds"], "{:.1f}")
    # Память после прогона: PyTorch отображает веса safetensors в память лениво,
    # поэтому RSS сразу после загрузки занижен; после инференса веса уже в памяти.
    row("Память процесса после прогона (RSS), МБ", lambda b: runs[b]["rss_peak_mb"], "{:.0f}")
    row("Задержка p50, мс", lambda b: runs[b]["latency_ms"]["p50"], "{:.1f}")
    row("Задержка p95, мс", lambda b: runs[b]["latency_ms"]["p95"], "{:.1f}")
    row("Пропускная способность, текстов/с", lambda b: runs[b]["throughput_texts_per_s"], "{:.2f}")
    row("Ускорение p50 к PyTorch", lambda b: base["latency_ms"]["p50"] / runs[b]["latency_ms"]["p50"], "×{:.2f}")
    row("Ускорение пропускной способности", lambda b: runs[b]["throughput_texts_per_s"] / base["throughput_texts_per_s"], "×{:.2f}")
    row("Косинус с PyTorch (среднее)", lambda b: q[b]["cosine_vs_torch_mean"], "{:.4f}")
    row("Совпадение top-2 с PyTorch", lambda b: q[b]["top2_overlap"] * 100, "{:.0f}%")
    row("Совпадение top-5 с PyTorch", lambda b: q[b]["top5_overlap"] * 100, "{:.0f}%")
    r = results["retrieval"]
    lines += [
        "",
        f"Векторный поиск (SimpleVectorStore, {r['index_vectors']} векторов, top-2): "
        f"{r['search_ms_mean']:.1f} мс в среднем, p95 {r['search_ms_p95']:.1f} мс; "
        f"загрузка индекса {r['index_load_seconds']:.1f} с.",
    ]
    (RESULTS / "embeddings.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    if sys.argv[1:] == ["--report-only"]:          # перестроить таблицу и графики из embeddings.json
        results = json.loads((RESULTS / "embeddings.json").read_text(encoding="utf-8"))
        write_markdown(results)
        make_charts(results)
        print((RESULTS / "embeddings.md").read_text(encoding="utf-8"))
        return
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        backend = sys.argv[2]
        worker(backend, RESULTS / f"_worker_{backend}.json")
        return

    RESULTS.mkdir(parents=True, exist_ok=True)
    results = {"system": cpu_info(), "queries": len(QUERIES), "backends": {}}
    vecs = {}
    for backend in BACKENDS:
        print(f"== {LABELS[backend]} ...", flush=True)
        env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
        subprocess.run([sys.executable, __file__, "--worker", backend], check=True, env=env)
        tmp = RESULTS / f"_worker_{backend}.json"
        results["backends"][backend] = json.loads(tmp.read_text(encoding="utf-8"))
        vecs[backend] = np.load(tmp.with_suffix(".npy"))
        tmp.unlink()
        tmp.with_suffix(".npy").unlink()
        print(json.dumps(results["backends"][backend], ensure_ascii=False), flush=True)

    print("== Качество поиска по индексу ...", flush=True)
    results["retrieval"] = retrieval_eval(vecs)
    (RESULTS / "embeddings.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(results)
    make_charts(results)
    print((RESULTS / "embeddings.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
