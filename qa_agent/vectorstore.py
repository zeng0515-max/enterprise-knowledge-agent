"""向量数据库模块：PDF解析、文本分块、Chroma存储与检索"""
import os
import time
from typing import List

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
import chromadb
import dashscope

load_dotenv(override=True)

CHROMA_PERSIST_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "chroma_db")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-v2")
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY") or os.getenv("OPENAI_API_KEY", "")
dashscope.api_key = DASHSCOPE_API_KEY

# 全局缓存，避免每次检索都重新加载 Chroma
_collection_cache = None


def _embed_batch(texts: List[str], batch_size: int = 25) -> List[List[float]]:
    """使用DashScope SDK批量生成embedding（带重试机制）"""
    all_embeddings = []
    max_retries = 2
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        for attempt in range(max_retries + 1):
            try:
                resp = dashscope.TextEmbedding.call(
                    model=EMBEDDING_MODEL,
                    input=batch,
                )
                if resp.status_code != 200:
                    raise RuntimeError("Embedding API调用失败")
                # 按原始顺序排序
                items = sorted(resp.output["embeddings"], key=lambda x: x["text_index"])
                all_embeddings.extend([item["embedding"] for item in items])
                break
            except Exception:
                if attempt == max_retries:
                    raise RuntimeError("Embedding API调用失败，请稍后重试")
                time.sleep(1)  # 等待1秒后重试
    return all_embeddings


def _embed_query(text: str) -> List[float]:
    """使用DashScope SDK生成单条embedding（带重试机制）"""
    max_retries = 2
    for attempt in range(max_retries + 1):
        try:
            resp = dashscope.TextEmbedding.call(
                model=EMBEDDING_MODEL,
                input=text,
            )
            if resp.status_code != 200:
                raise RuntimeError("Embedding API调用失败")
            return resp.output["embeddings"][0]["embedding"]
        except Exception:
            if attempt == max_retries:
                raise RuntimeError("Embedding API调用失败，请稍后重试")
            time.sleep(1)  # 等待1秒后重试
    raise RuntimeError("Embedding API调用失败：未知错误")


def load_pdf(pdf_path: str) -> List[Document]:
    """加载PDF文件"""
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF文件不存在: {pdf_path}")
    loader = PyPDFLoader(pdf_path)
    return loader.load()


def split_documents(
    documents: List[Document],
    chunk_size: int = 500,
    chunk_overlap: int = 80,
) -> List[Document]:
    """自定义文本分块规则，优化检索匹配精度"""
    separators = ["\n\n", "\n", "。", "！", "？", ".", " ", ""]
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=separators,
        length_function=len,
    )
    return splitter.split_documents(documents)


def build_vectorstore(
    pdf_dir: str,
    chunk_size: int = 500,
    chunk_overlap: int = 80,
):
    """从PDF目录构建Chroma向量数据库（重建时先清空旧数据）"""
    if not os.path.isdir(pdf_dir):
        raise FileNotFoundError(f"PDF目录不存在: {pdf_dir}")

    all_docs = []
    for fname in os.listdir(pdf_dir):
        if fname.lower().endswith(".pdf"):
            docs = load_pdf(os.path.join(pdf_dir, fname))
            for doc in docs:
                doc.metadata["source_file"] = fname
            all_docs.extend(docs)

    if not all_docs:
        raise FileNotFoundError(f"目录中没有PDF文件: {pdf_dir}")

    chunks = split_documents(all_docs, chunk_size, chunk_overlap)

    # 过滤空内容
    chunks = [c for c in chunks if c.page_content and c.page_content.strip()]

    if not chunks:
        raise ValueError("PDF文件中没有可提取的文本内容")

    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)

    # 删除旧集合，确保没有残留数据
    try:
        client.delete_collection("knowledge_base")
    except Exception:
        pass

    collection = client.get_or_create_collection(
        name="knowledge_base",
        metadata={"hnsw:space": "cosine"},
    )

    texts = [c.page_content for c in chunks]
    metadatas = [c.metadata for c in chunks]
    ids = [f"chunk_{i}" for i in range(len(chunks))]

    embeddings = _embed_batch(texts)

    collection.upsert(
        ids=ids,
        documents=texts,
        metadatas=metadatas,
        embeddings=embeddings,
    )

    # 更新缓存
    global _collection_cache
    _collection_cache = collection

    return collection


def load_vectorstore():
    """加载已有的向量数据库（带缓存，首次使用未构建时返回None）"""
    global _collection_cache
    if _collection_cache is not None:
        return _collection_cache
    if not os.path.exists(CHROMA_PERSIST_DIR):
        return None
    try:
        client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
        # 列出已有集合，避免 collection 不存在时报错
        existing = [c.name for c in client.list_collections()]
        if "knowledge_base" not in existing:
            return None
        _collection_cache = client.get_collection("knowledge_base")
        return _collection_cache
    except Exception:
        return None


def invalidate_cache():
    """清除向量数据库缓存（重建知识库后调用）"""
    global _collection_cache
    _collection_cache = None


def search_documents(query: str, k: int = 4) -> List[Document]:
    """检索相关文档"""
    collection = load_vectorstore()
    if collection is None:
        return []

    query_embedding = _embed_query(query)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=k,
    )

    docs = []
    if results["documents"] and results["documents"][0]:
        for i, doc_text in enumerate(results["documents"][0]):
            metadata = results["metadatas"][0][i] if results["metadatas"] else {}
            docs.append(Document(page_content=doc_text, metadata=metadata))

    return docs
