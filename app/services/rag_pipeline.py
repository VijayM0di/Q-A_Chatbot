"""
RAG Pipeline Orchestrator
Full flow: Ingest PDFs → Embed → Store → Retrieve → Rerank → Generate

Architecture:
  1. PDF extraction (pdfplumber/PyMuPDF/PyPDF2) + medical text cleaning
  2. Sliding-window chunking (400 words, 80 overlap)
  3. Dense embedding (abhinand/MedEmbed-base-v0.1 → 768-dim vectors)
  4. FAISS / ChromaDB vector store with cosine similarity
  5. Top-K retrieval (default: 10 candidates)
  6. Cross-encoder reranking → top-5 precision passages
  7. BioMistral-7B / OpenBioLLM via HF Inference API (or local pipeline)
"""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import List, Optional, Tuple

from loguru import logger

from app.core.config import settings
from app.models.schemas import (
    AskRequest, AskResponse, IngestRequest, IngestResponse, SourceReference,
)
from app.services.pdf_service import MedicalPDFPreprocessor, DocumentChunk
from app.services.vector_store import BaseVectorStore, get_vector_store, reset_store_singleton
from app.services.embedding_service import MedicalEmbeddingModel
from app.services.reranker_service import MedicalReranker
from app.services.llm_service import get_llm, BaseMedicalLLM


class MedicalRAGPipeline:
    """
    Central pipeline — one instance shared across all requests.
    All heavy models are loaded lazily on first use.
    """

    def __init__(self):
        self._preprocessor = MedicalPDFPreprocessor(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        logger.info(
            "MedicalRAGPipeline initialised\n"
            f"  Embedding  : {settings.hf_embedding_model}\n"
            f"  Reranker   : {settings.hf_reranker_model} "
            f"(enabled={settings.enable_reranking})\n"
            f"  LLM        : {settings.hf_llm_model} [{settings.hf_inference_mode}]\n"
            f"  Vector DB  : {settings.vector_store}"
        )

    # ── Lazy Accessors ─────────────────────────────────────────────────────────

    def _store(self) -> BaseVectorStore:
        return get_vector_store()

    def _llm(self) -> BaseMedicalLLM:
        return get_llm()

    # ── Ingestion ──────────────────────────────────────────────────────────────

    def ingest_directory(self, pdf_dir: str, rebuild: bool = False) -> IngestResponse:
        """Process all PDFs in a directory and index them."""
        if rebuild:
            self._store().reset()
            reset_store_singleton()
            logger.info("Vector store wiped for rebuild")

        chunks = self._preprocessor.process_directory(pdf_dir)
        if not chunks:
            return IngestResponse(
                message="No PDFs found or no extractable text in directory.",
                files_processed=0,
                total_chunks=0,
                vector_store_type=settings.vector_store,
                embedding_model=settings.hf_embedding_model,
            )

        self._store().add_chunks(chunks)
        unique_files = len({c.source_file for c in chunks})

        return IngestResponse(
            message=f"Ingested {unique_files} file(s) → {len(chunks)} chunks indexed.",
            files_processed=unique_files,
            total_chunks=len(chunks),
            vector_store_type=settings.vector_store,
            embedding_model=settings.hf_embedding_model,
        )

    def ingest_single_pdf(self, pdf_path: str) -> IngestResponse:
        """Ingest one uploaded PDF."""
        chunks = self._preprocessor.process_pdf(pdf_path)
        if not chunks:
            return IngestResponse(
                message=f"No extractable text in {Path(pdf_path).name}.",
                files_processed=0,
                total_chunks=0,
                vector_store_type=settings.vector_store,
                embedding_model=settings.hf_embedding_model,
            )

        self._store().add_chunks(chunks)

        return IngestResponse(
            message=f"'{Path(pdf_path).name}' ingested → {len(chunks)} chunks.",
            files_processed=1,
            total_chunks=len(chunks),
            vector_store_type=settings.vector_store,
            embedding_model=settings.hf_embedding_model,
        )

    # ── Retrieval ──────────────────────────────────────────────────────────────

    def retrieve(
        self, question: str, top_k_retrieve: int, top_k_final: int
    ) -> List[Tuple[DocumentChunk, float, Optional[float]]]:
        """
        Retrieve top_k_retrieve candidates, then rerank to top_k_final.
        Returns list of (chunk, retrieval_score, rerank_score_or_None).
        """
        # Step 1: Dense retrieval
        candidates = self._store().similarity_search(question, top_k=top_k_retrieve)
        logger.debug(f"Retrieved {len(candidates)} candidates")

        if not candidates:
            return []

        # Step 2: Rerank (optional)
        if settings.enable_reranking and len(candidates) > 1:
            reranker = MedicalReranker.get_instance()
            triples = reranker.rerank(question, candidates, top_k=top_k_final)
            return triples  # (chunk, ret_score, rerank_score)
        else:
            # No reranking — just truncate and add None rerank score
            return [
                (chunk, score, None)
                for chunk, score in candidates[:top_k_final]
            ]

    # ── Answer Generation ──────────────────────────────────────────────────────

    def ask(self, request: AskRequest) -> AskResponse:
        """Full RAG pipeline: retrieve → rerank → generate."""
        logger.info(f"Question: '{request.question[:90]}'")

        top_k_retrieve = settings.top_k_retrieve
        top_k_final = request.top_k or settings.top_k_rerank

        # 1. Retrieve + rerank
        triples = self.retrieve(request.question, top_k_retrieve, top_k_final)

        if not triples:
            return AskResponse(
                question=request.question,
                answer=(
                    "No relevant information found in the indexed documents. "
                    "Please upload and ingest your medical PDFs first."
                ),
                sources=[],
                llm_model=settings.hf_llm_model,
                embedding_model=settings.hf_embedding_model,
                reranking_enabled=settings.enable_reranking,
                retrieved_chunks=0,
            )

        # 2. Build context for LLM (chunk, score pairs)
        context_for_llm: List[Tuple[DocumentChunk, float]] = [
            (chunk, rerank_score if rerank_score is not None else ret_score)
            for chunk, ret_score, rerank_score in triples
        ]

        # 3. Generate answer
        llm = self._llm()
        answer = llm.generate(request.question, context_for_llm)

        # 4. Build source references
        sources = [
            SourceReference(
                content=chunk.content,
                source_file=chunk.source_file,
                page_number=chunk.page_number,
                chunk_index=chunk.chunk_index,
                similarity_score=round(ret_score, 4),
                rerank_score=round(rerank_score, 4) if rerank_score is not None else None,
            )
            for chunk, ret_score, rerank_score in triples
        ]

        logger.success(
            f"Answer generated  |  model={llm.model_id}  |  sources={len(sources)}"
        )

        return AskResponse(
            question=request.question,
            answer=answer,
            sources=sources,
            llm_model=llm.model_id,
            embedding_model=MedicalEmbeddingModel.get_instance().model_name,
            reranking_enabled=settings.enable_reranking,
            retrieved_chunks=len(sources),
        )

    def get_indexed_count(self) -> int:
        try:
            return self._store().count()
        except Exception:
            return 0


# ── Singleton ──────────────────────────────────────────────────────────────────

_pipeline_singleton: Optional[MedicalRAGPipeline] = None


def get_pipeline() -> MedicalRAGPipeline:
    global _pipeline_singleton
    if _pipeline_singleton is None:
        _pipeline_singleton = MedicalRAGPipeline()
    return _pipeline_singleton
