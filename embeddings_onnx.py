"""Оптимизированная модель эмбеддингов на ONNX Runtime.

Модель sberbank-ai/sbert_large_mt_nlu_ru (BERT-large, 1024-мерные векторы) экспортируется
из PyTorch в ONNX и квантуется в INT8 (динамическое квантование весов). Векторы считаются
так же, как в SentenceTransformer: среднее по токенам (mean pooling) + L2-нормализация,
поэтому ONNX-модель совместима с уже построенным индексом в ./vector_index.

Использование:
    python embeddings_onnx.py export      # экспорт FP32 + квантование INT8 (один раз)

В агентах модель выбирается переменной окружения EMBED_BACKEND:
    torch      — исходная модель PyTorch (по умолчанию)
    onnx       — ONNX Runtime FP32
    onnx-int8  — ONNX Runtime INT8
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from llama_index.core.base.embeddings.base import BaseEmbedding
from pydantic import PrivateAttr

MODEL_NAME = "sberbank-ai/sbert_large_mt_nlu_ru"
HF_CACHE_DIR = Path.home() / ".my_models" / "sbert_large_mt_nlu_ru"
ONNX_DIR = Path(os.getenv("ONNX_MODEL_DIR", Path.home() / ".my_models" / "sbert_onnx"))
FP32_FILE = "model_fp32.onnx"
INT8_FILE = "model_int8.onnx"
MAX_LENGTH = 512


def onnx_path(quantized: bool) -> Path:
    return ONNX_DIR / (INT8_FILE if quantized else FP32_FILE)


def export(out_dir: Path = ONNX_DIR, opset: int = 17) -> None:
    """PyTorch -> ONNX FP32 -> ONNX INT8. Токенизатор сохраняется рядом с моделью."""
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import AutoModel, AutoTokenizer

    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, cache_dir=str(HF_CACHE_DIR))
    model = AutoModel.from_pretrained(MODEL_NAME, cache_dir=str(HF_CACHE_DIR)).eval()
    tokenizer.save_pretrained(out_dir)

    sample = tokenizer(["пример текста для экспорта"], return_tensors="pt")
    fp32 = out_dir / FP32_FILE
    t0 = time.perf_counter()
    with torch.no_grad():
        torch.onnx.export(
            model,
            (sample["input_ids"], sample["attention_mask"], sample["token_type_ids"]),
            str(fp32),
            input_names=["input_ids", "attention_mask", "token_type_ids"],
            output_names=["last_hidden_state"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "seq"},
                "attention_mask": {0: "batch", 1: "seq"},
                "token_type_ids": {0: "batch", 1: "seq"},
                "last_hidden_state": {0: "batch", 1: "seq"},
            },
            opset_version=opset,
            do_constant_folding=True,
        )
    print(f"FP32: {fp32} ({fp32.stat().st_size / 2**20:.0f} МБ, {time.perf_counter() - t0:.0f} с)")

    int8 = out_dir / INT8_FILE
    t0 = time.perf_counter()
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8)
    print(f"INT8: {int8} ({int8.stat().st_size / 2**20:.0f} МБ, {time.perf_counter() - t0:.0f} с)")


class OnnxEmbedder:
    """Считает эмбеддинги через ONNX Runtime (без PyTorch)."""

    def __init__(self, quantized: bool = True, model_dir: Path = ONNX_DIR, threads: int | None = None):
        import onnxruntime as ort
        from transformers import AutoTokenizer

        path = model_dir / (INT8_FILE if quantized else FP32_FILE)
        if not path.exists():
            raise FileNotFoundError(
                f"Нет ONNX-модели {path}. Сначала выполните: python embeddings_onnx.py export"
            )
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if threads:
            opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self.input_names = {i.name for i in self.session.get_inputs()}
        self.quantized = quantized

    def encode(self, texts: list[str]) -> np.ndarray:
        enc = self.tokenizer(
            texts, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="np"
        )
        feeds = {k: v.astype(np.int64) for k, v in enc.items() if k in self.input_names}
        hidden = self.session.run(None, feeds)[0]                     # (batch, seq, 1024)
        mask = enc["attention_mask"][..., None].astype(np.float32)
        pooled = (hidden * mask).sum(axis=1) / np.clip(mask.sum(axis=1), 1e-9, None)
        return pooled / np.linalg.norm(pooled, axis=1, keepdims=True)


class OnnxEmbedding(BaseEmbedding):
    """Адаптер OnnxEmbedder для LlamaIndex (подставляется в Settings.embed_model)."""

    quantized: bool = True
    _embedder: Any = PrivateAttr()

    def __init__(self, quantized: bool = True, **kwargs: Any):
        super().__init__(
            model_name=f"{MODEL_NAME} (onnx-{'int8' if quantized else 'fp32'})",
            quantized=quantized,
            **kwargs,
        )
        self._embedder = OnnxEmbedder(quantized=quantized)

    @classmethod
    def class_name(cls) -> str:
        return "OnnxEmbedding"

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._embedder.encode([query])[0].tolist()

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._embedder.encode([text])[0].tolist()

    def _get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        return self._embedder.encode(texts).tolist()

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._get_query_embedding(query)

    async def _aget_text_embedding(self, text: str) -> list[float]:
        return self._get_text_embedding(text)


def build_embed_model(backend: str | None = None) -> BaseEmbedding:
    """Модель эмбеддингов по EMBED_BACKEND: torch | onnx | onnx-int8."""
    backend = (backend or os.getenv("EMBED_BACKEND", "torch")).lower()
    if backend == "onnx":
        return OnnxEmbedding(quantized=False)
    if backend in ("onnx-int8", "int8"):
        return OnnxEmbedding(quantized=True)
    if backend != "torch":
        raise ValueError(f"Неизвестный EMBED_BACKEND={backend!r}: ожидается torch, onnx или onnx-int8")

    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return HuggingFaceEmbedding(model_name=MODEL_NAME, cache_folder=str(HF_CACHE_DIR), device="cpu")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["export"])
    parser.add_argument("--out", type=Path, default=ONNX_DIR)
    args = parser.parse_args()
    export(args.out)
