from __future__ import annotations
from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import datetime


# ── Requests ───────────────────────────────────────────────────────────────────

class AskRequest(BaseModel):
    question: str = Field(
        ..., min_length=5, max_length=1500,
        description="Medical question to answer from the indexed documents",
    )
    top_k: Optional[int] = Field(
        None, ge=1, le=20,
        description="Override default number of retrieved context chunks",
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "question": "What are the symptoms and treatment options for Type 2 Diabetes?",
                    "top_k": 5,
                },
                {
                    "question": "What drug interactions are listed for Metformin?",
                },
            ]
        }
    }


class IngestRequest(BaseModel):
    rebuild_index: bool = Field(
        False,
        description="If true, wipe the existing vector index and rebuild from scratch",
    )


# ── Responses ──────────────────────────────────────────────────────────────────

class SourceReference(BaseModel):
    content: str = Field(..., description="The retrieved text passage")
    source_file: str = Field(..., description="Source PDF filename")
    page_number: int = Field(..., description="Page number in source document")
    chunk_index: int = Field(..., description="Chunk index within the page")
    similarity_score: float = Field(..., description="Initial retrieval score (0–1)")
    rerank_score: Optional[float] = Field(None, description="Reranker score (if reranking enabled)")


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: List[SourceReference]
    llm_model: str
    embedding_model: str
    reranking_enabled: bool
    retrieved_chunks: int
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class IngestResponse(BaseModel):
    message: str
    files_processed: int
    total_chunks: int
    vector_store_type: str
    embedding_model: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class HealthResponse(BaseModel):
    status: str
    app_name: str
    version: str
    llm_model: str
    llm_inference_mode: str
    embedding_model: str
    reranker_model: str
    reranking_enabled: bool
    vector_store_type: str
    indexed_vectors: int
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class DocumentListResponse(BaseModel):
    files: List[dict]
    total_files: int
    indexed_vectors: int


class ErrorDetail(BaseModel):
    error: str
    detail: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)
