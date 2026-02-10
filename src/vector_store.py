from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import List

from .logger import logger
from .models import Document


def _safe_json_load(value: str) -> dict:
    try:
        return json.loads(value)
    except Exception:
        return {"raw": value}


class SimpleVectorStore:
    """JSON-backed vector store used as a lightweight fallback."""

    def __init__(self, persist_dir: str, collection_name: str):
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.persist_dir / f"{collection_name}.json"
        self._items: List[dict] = []
        if self.path.exists():
            try:
                self._items = json.loads(self.path.read_text())
            except Exception as exc:
                logger.warning("Failed to load simple vector store: %s", exc)
                self._items = []

    def add(self, docs: List[Document], embeddings: List[List[float]]) -> int:
        if not docs:
            return 0
        for doc, embedding in zip(docs, embeddings):
            self._items.append(
                {
                    "id": uuid.uuid4().hex,
                    "text": doc.text,
                    "metadata": doc.metadata,
                    "embedding": embedding,
                }
            )
        try:
            self.path.write_text(json.dumps(self._items))
        except Exception as exc:
            logger.warning("Failed to persist simple vector store: %s", exc)
        return len(docs)

    def search(self, query_embedding: List[float], k: int) -> List[Document]:
        scored = []
        for item in self._items:
            embedding = item.get("embedding", [])
            score = 0.0
            for a, b in zip(query_embedding, embedding):
                score += a * b
            scored.append((score, item))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [Document(text=item["text"], metadata=item.get("metadata", {})) for _, item in scored[:k]]

    def all_documents(self) -> List[Document]:
        return [Document(text=item["text"], metadata=item.get("metadata", {})) for item in self._items]


class MilvusVectorStore:
    """Milvus-backed vector store."""

    def __init__(self, collection_name: str, host: str, port: str):
        self.collection_name = collection_name
        self.host = host
        self.port = port
        self._collection = None
        self._connect()

    def _connect(self) -> None:
        try:
            from pymilvus import connections

            connections.connect(alias="default", host=self.host, port=self.port)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to connect to Milvus at {self.host}:{self.port}: {exc}"
            ) from exc

    def _ensure_collection(self, dim: int) -> None:
        from pymilvus import Collection, CollectionSchema, DataType, FieldSchema, utility

        if utility.has_collection(self.collection_name):
            self._collection = Collection(self.collection_name)
            return

        id_field = FieldSchema(
            name="id", dtype=DataType.VARCHAR, is_primary=True, auto_id=False, max_length=64
        )
        embedding_field = FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=dim)
        text_field = FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535)
        meta_field = FieldSchema(name="metadata", dtype=DataType.VARCHAR, max_length=65535)

        schema = CollectionSchema(
            fields=[id_field, embedding_field, text_field, meta_field],
            description="Agentic RAG collection",
        )
        self._collection = Collection(self.collection_name, schema)
        self._collection.create_index(
            field_name="embedding",
            index_params={
                "index_type": "HNSW",
                "metric_type": "IP",
                "params": {"M": 16, "efConstruction": 200},
            },
        )

    def add(self, docs: List[Document], embeddings: List[List[float]]) -> int:
        if not docs:
            return 0
        dim = len(embeddings[0])
        if self._collection is None:
            self._ensure_collection(dim)
        ids = [uuid.uuid4().hex for _ in docs]
        texts = [d.text for d in docs]
        metadatas = [json.dumps(d.metadata) for d in docs]
        self._collection.insert([ids, embeddings, texts, metadatas])
        return len(docs)

    def search(self, query_embedding: List[float], k: int) -> List[Document]:
        if self._collection is None:
            return []
        self._collection.load()
        results = self._collection.search(
            data=[query_embedding],
            anns_field="embedding",
            param={"metric_type": "IP", "params": {"ef": 64}},
            limit=k,
            output_fields=["text", "metadata"],
        )
        docs: List[Document] = []
        for hits in results:
            for hit in hits:
                text = hit.entity.get("text") if hasattr(hit, "entity") else hit.get("text")
                meta_raw = (
                    hit.entity.get("metadata") if hasattr(hit, "entity") else hit.get("metadata")
                )
                metadata = _safe_json_load(meta_raw) if isinstance(meta_raw, str) else {}
                docs.append(Document(text=text or "", metadata=metadata))
        return docs

    def all_documents(self) -> List[Document]:
        if self._collection is None:
            return []
        try:
            self._collection.load()
            results = self._collection.query(
                expr="id != ''",
                output_fields=["text", "metadata"],
                limit=16384,
            )
            docs: List[Document] = []
            for row in results:
                text = row.get("text", "")
                meta_raw = row.get("metadata", "")
                metadata = _safe_json_load(meta_raw) if isinstance(meta_raw, str) else {}
                docs.append(Document(text=text, metadata=metadata))
            return docs
        except Exception as exc:
            logger.warning("Failed to query Milvus documents: %s", exc)
            return []


class VectorStore:
    """Facade that selects a backend based on configuration."""

    def __init__(
        self,
        persist_dir: str,
        collection_name: str,
        backend: str = "milvus",
        milvus_host: str = "127.0.0.1",
        milvus_port: str = "19530",
    ):
        backend = (backend or "milvus").lower().strip()
        self.backend = backend

        if backend == "simple":
            self._store = SimpleVectorStore(persist_dir, collection_name)
            return
        if backend == "milvus":
            target = collection_name or "agentic_rag"
            self._store = MilvusVectorStore(target, milvus_host, milvus_port)
            return

        logger.warning("Unknown backend '%s'; falling back to simple store.", backend)
        self.backend = "simple"
        self._store = SimpleVectorStore(persist_dir, collection_name)

    def add(self, docs: List[Document], embeddings: List[List[float]]) -> int:
        return self._store.add(docs, embeddings)

    def search(self, query_embedding: List[float], k: int) -> List[Document]:
        return self._store.search(query_embedding, k)

    def all_documents(self) -> List[Document]:
        if hasattr(self._store, "all_documents"):
            return self._store.all_documents()  # type: ignore[attr-defined]
        return []
