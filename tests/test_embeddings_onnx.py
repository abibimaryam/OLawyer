"""Проверка ONNX-модели эмбеддингов. Требует экспортированную модель (python embeddings_onnx.py export),
поэтому в CI пропускается; локально сверяет ONNX с PyTorch."""
import numpy as np
import pytest

import embeddings_onnx

pytestmark = pytest.mark.skipif(
    not embeddings_onnx.onnx_path(quantized=True).exists(),
    reason="ONNX-модель не экспортирована",
)

TEXTS = ["Меня уволили без предупреждения", "Статья 100. Расторжение трудового договора"]


def test_onnx_vectors_are_normalized():
    vecs = embeddings_onnx.OnnxEmbedder(quantized=True).encode(TEXTS)
    assert vecs.shape == (2, 1024)
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-4)


def test_int8_close_to_fp32():
    fp32 = embeddings_onnx.OnnxEmbedder(quantized=False).encode(TEXTS)
    int8 = embeddings_onnx.OnnxEmbedder(quantized=True).encode(TEXTS)
    assert ((fp32 * int8).sum(axis=1) > 0.98).all()


def test_build_embed_model_rejects_unknown_backend():
    with pytest.raises(ValueError):
        embeddings_onnx.build_embed_model("tpu")
