"""向量库 embedding 注入测试：确保不会回落到 Chroma 默认 ONNX embedding。"""
import pytest


def test_embedding_function_is_dashscope_and_accepted_by_chroma(monkeypatch):
    import chromadb.api.types as chroma_types

    import qa_agent.vectorstore as vectorstore

    embedding_function = vectorstore._get_embedding_function()

    # 1) 必须是项目自己的 DashScope 包装，而不是 DefaultEmbeddingFunction
    assert type(embedding_function).__name__ == "DashScopeEmbeddingFunction"
    assert isinstance(embedding_function, chroma_types.EmbeddingFunction)
    # 2) Chroma 的校验函数必须接受它（否则 get_or_create_collection 会回落到默认 ONNX）
    chroma_types.validate_embedding_function(embedding_function)
    assert embedding_function.name() == "dashscope"


def test_embedding_function_routes_to_dashscope_batch(monkeypatch):
    import qa_agent.vectorstore as vectorstore

    calls = {}

    def fake_embed_batch(texts, batch_size=25):
        calls["texts"] = list(texts)
        calls["batch_size"] = batch_size
        return [[0.1, 0.2, 0.3] for _ in texts]

    monkeypatch.setattr(vectorstore, "_embed_batch", fake_embed_batch)
    embedding_function = vectorstore._get_embedding_function()

    result = embedding_function(["片段一", "片段二"])

    # chromadb 的 EmbeddingFunction 基类会把结果转成 numpy 数组
    import numpy as np

    assert calls["texts"] == ["片段一", "片段二"]
    assert np.allclose(
        np.asarray(result), [[0.1, 0.2, 0.3], [0.1, 0.2, 0.3]]
    )


def test_module_does_not_import_chromadb_at_import_time():
    """qa_agent.vectorstore 延迟导入 chromadb，避免 import 期初始化 ONNX。"""
    import subprocess
    import sys
    from pathlib import Path

    project_dir = Path(__file__).resolve().parents[1]
    code = (
        "import sys, qa_agent.vectorstore; "
        "print('chromadb' in sys.modules)"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=project_dir,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "False"
