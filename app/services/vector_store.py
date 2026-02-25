"""
Vector Store Service
Supports FAISS (default) and ChromaDB with medical provenance metadata.
"""
from __future__ import annotations

import pickle
import shutil
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Tuple

import numpy as np
from loguru import logger

from app.core.config import settings
from app.services.embedding_service import MedicalEmbeddingModel
from app.services.pdf_service import DocumentChunk


# ── Abstract Interface ─────────────────────────────────────────────────────────

class BaseVectorStore(ABC):
    @abstractmethod
    def add_chunks(self, chunks: List[DocumentChunk]) -> None: ...

    @abstractmethod
    def similarity_search(self, query: str, top_k: int) -> List[Tuple[DocumentChunk, float]]: ...

    @abstractmethod
    def save(self) -> None: ...

    @abstractmethod
    def load(self) -> bool: ...

    @abstractmethod
    def count(self) -> int: ...

    @abstractmethod
    def reset(self) -> None: ...


# ── FAISS ──────────────────────────────────────────────────────────────────────

class FAISSMedicalStore(BaseVectorStore):
    """
    FAISS IndexFlatIP (inner product = cosine similarity on normalised vectors).
    All metadata stored alongside the index in a pickle sidecar.
    """

    def __init__(self, store_path: str):
        import faiss
        self._faiss = faiss
        self._path = Path(store_path)
        self._path.mkdir(parents=True, exist_ok=True)
        self._index_file = self._path / "medical.index"
        self._meta_file = self._path / "metadata.pkl"
        self._embedder = MedicalEmbeddingModel.get_instance()
        self._index = None
        self._chunks: List[DocumentChunk] = []

    # ── Internal ──

    def _init_index(self, dim: int):
        self._index = self._faiss.IndexFlatIP(dim)
        logger.debug(f"FAISS index initialised  dim={dim}")

    # ── Public API ──

    def add_chunks(self, chunks: List[DocumentChunk]) -> None:
        if not chunks:
            return

        texts = [c.content for c in chunks]
        embeddings = self._embedder.encode(texts)

        if self._index is None:
            self._init_index(embeddings.shape[1])

        self._index.add(embeddings)
        self._chunks.extend(chunks)
        self.save()
        logger.success(f"FAISS: +{len(chunks)} chunks  total={self._index.ntotal}")

    def similarity_search(self, query: str, top_k: int = 5) -> List[Tuple[DocumentChunk, float]]:
        if self._index is None or self._index.ntotal == 0:
            raise RuntimeError(
                "Vector store is empty. Ingest PDFs first via POST /upload or POST /ingest."
            )

        q_emb = self._embedder.encode([query])
        k = min(top_k, self._index.ntotal)
        scores, indices = self._index.search(q_emb, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self._chunks):
                continue
            results.append((self._chunks[idx], float(score)))

        return results

    def save(self) -> None:
        self._faiss.write_index(self._index, str(self._index_file))
        with open(self._meta_file, "wb") as f:
            pickle.dump(self._chunks, f)

    def load(self) -> bool:
        if not self._index_file.exists() or not self._meta_file.exists():
            return False
        self._index = self._faiss.read_index(str(self._index_file))
        with open(self._meta_file, "rb") as f:
            self._chunks = pickle.load(f)
        logger.info(f"FAISS index loaded: {self._index.ntotal} vectors")
        return True

    def count(self) -> int:
        return self._index.ntotal if self._index else 0

    def reset(self) -> None:
        self._index = None
        self._chunks = []
        if self._index_file.exists():
            self._index_file.unlink()
        if self._meta_file.exists():
            self._meta_file.unlink()
        logger.info("FAISS store reset")


# ── ChromaDB ───────────────────────────────────────────────────────────────────

class ChromaMedicalStore(BaseVectorStore):
    """
    Persistent ChromaDB store — good alternative when you want
    metadata filtering (e.g., filter by source_file or page_number).
    """

    def __init__(self, store_path: str, collection: str):
        import chromadb
        self._client = chromadb.PersistentClient(path=store_path)
        self._embedder = MedicalEmbeddingModel.get_instance()
        self._col = self._client.get_or_create_collection(
            name=collection,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(f"ChromaDB collection '{collection}' ready  count={self._col.count()}")

    def add_chunks(self, chunks: List[DocumentChunk]) -> None:
        if not chunks:
            return

        texts = [c.content for c in chunks]
        embeddings = self._embedder.encode(texts).tolist()
        ids = [f"{c.source_file}__p{c.page_number}__c{c.chunk_index}" for c in chunks]
        metadatas = [c.metadata for c in chunks]

        self._col.add(documents=texts, embeddings=embeddings, ids=ids, metadatas=metadatas)
        logger.success(f"Chroma: +{len(chunks)} chunks  total={self._col.count()}")

    def similarity_search(self, query: str, top_k: int = 5) -> List[Tuple[DocumentChunk, float]]:
        if self._col.count() == 0:
            raise RuntimeError("Vector store is empty. Ingest PDFs first.")

        q_emb = self._embedder.encode([query]).tolist()
        result = self._col.query(
            query_embeddings=q_emb,
            n_results=min(top_k, self._col.count()),
        )

        output = []
        for doc, meta, dist in zip(
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
        ):
            chunk = DocumentChunk(
                content=doc,
                source_file=meta.get("source_file", "unknown"),
                page_number=meta.get("page_number", 0),
                chunk_index=meta.get("chunk_index", 0),
                metadata=meta,
            )
            output.append((chunk, float(1.0 - dist)))   # distance → similarity

        return output

    def save(self) -> None:
        pass  # auto-persisted

    def load(self) -> bool:
        return self._col.count() > 0

    def count(self) -> int:
        return self._col.count()

    def reset(self) -> None:
        self._col.delete(ids=self._col.get()["ids"])
        logger.info("ChromaDB collection cleared")


# ── Factory ────────────────────────────────────────────────────────────────────

_store_singleton: BaseVectorStore | None = None


def get_vector_store() -> BaseVectorStore:
    global _store_singleton
    if _store_singleton is not None:
        return _store_singleton

    if settings.vector_store == "faiss":
        store = FAISSMedicalStore(settings.vector_store_path)
        store.load()
    elif settings.vector_store == "chroma":
        store = ChromaMedicalStore(
            store_path=settings.vector_store_path,
            collection=settings.chroma_collection,
        )
    else:
        raise ValueError(f"Unknown vector store: {settings.vector_store}")

    _store_singleton = store
    return store


def reset_store_singleton() -> None:
    """Call when rebuilding the index from scratch."""
    global _store_singleton
    _store_singleton = None
