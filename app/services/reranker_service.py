"""
Reranker Service
Second-pass precision boost using a cross-encoder model.

Cross-encoders jointly encode (query, passage) pairs and produce a
relevance score — far more accurate than bi-encoder cosine similarity.

Model: cross-encoder/ms-marco-MiniLM-L-6-v2
  - Fast (~2ms per pair on CPU)
  - Strong passage relevance scoring
  - Widely validated on QA retrieval tasks
"""
from __future__ import annotations

from typing import List, Tuple, Optional

from loguru import logger

from app.core.config import settings
from app.services.pdf_service import DocumentChunk


class MedicalReranker:
    _instance: Optional["MedicalReranker"] = None

    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder
        logger.info(f"Loading reranker: {model_name}")
        self.model = CrossEncoder(model_name)
        self.model_name = model_name
        logger.success(f"Reranker ready: {model_name}")

    @classmethod
    def get_instance(cls) -> "MedicalReranker":
        if cls._instance is None:
            cls._instance = cls(settings.hf_reranker_model)
        return cls._instance

    def rerank(
        self,
        query: str,
        candidates: List[Tuple[DocumentChunk, float]],
        top_k: int,
    ) -> List[Tuple[DocumentChunk, float, float]]:
        """
        Rerank (chunk, retrieval_score) pairs using the cross-encoder.

        Returns: List of (chunk, retrieval_score, rerank_score) sorted by rerank_score DESC.
        """
        if not candidates:
            return []

        pairs = [(query, chunk.content) for chunk, _ in candidates]
        rerank_scores = self.model.predict(pairs)

        # Combine into triples and sort by rerank score
        triples = [
            (chunk, ret_score, float(rr_score))
            for (chunk, ret_score), rr_score in zip(candidates, rerank_scores)
        ]
        triples.sort(key=lambda x: x[2], reverse=True)

        logger.debug(
            f"Reranked {len(candidates)} → {top_k} chunks  "
            f"top_score={triples[0][2]:.4f}"
        )
        return triples[:top_k]
