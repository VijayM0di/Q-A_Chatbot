"""
FastAPI API Routes
POST /ask          — RAG question answering
POST /upload       — Upload + ingest a single PDF
POST /ingest       — Ingest all PDFs from data directory
GET  /health       — System health + model info
GET  /documents    — List uploaded files
DELETE /reset      — Wipe and rebuild the vector index
"""
from __future__ import annotations

import shutil
from pathlib import Path

from fastapi import APIRouter, HTTPException, UploadFile, File, status
from loguru import logger

from app.core.config import settings
from app.models.schemas import (
    AskRequest, AskResponse,
    IngestRequest, IngestResponse,
    HealthResponse, DocumentListResponse, ErrorDetail,
)
from app.services.rag_pipeline import get_pipeline

router = APIRouter()


# ── Health ─────────────────────────────────────────────────────────────────────

@router.get(
    "/health",
    response_model=HealthResponse,
    tags=["System"],
    summary="System health and model information",
)
async def health():
    """Returns current model configuration and indexed vector count."""
    pipeline = get_pipeline()
    return HealthResponse(
        status="healthy",
        app_name=settings.app_name,
        version=settings.app_version,
        llm_model=settings.hf_llm_model,
        llm_inference_mode=settings.hf_inference_mode,
        embedding_model=settings.hf_embedding_model,
        reranker_model=settings.hf_reranker_model,
        reranking_enabled=settings.enable_reranking,
        vector_store_type=settings.vector_store,
        indexed_vectors=pipeline.get_indexed_count(),
    )


# ── Ask (Main RAG Endpoint) ────────────────────────────────────────────────────

@router.post(
    "/ask",
    response_model=AskResponse,
    tags=["RAG"],
    summary="Ask a medical question — returns answer + source references",
    responses={
        400: {"model": ErrorDetail, "description": "No documents indexed"},
        500: {"model": ErrorDetail, "description": "LLM or retrieval error"},
    },
)
async def ask(request: AskRequest):
    """
    ## Medical RAG Endpoint

    ### Pipeline
    1. Embeds the question using **MedEmbed-base** (medical-tuned BERT)
    2. Retrieves top-10 similar chunks via **FAISS cosine similarity**
    3. Reranks using **cross-encoder/ms-marco-MiniLM-L-6-v2** → top-5
    4. Constructs a medical prompt and generates answer via **BioMistral-7B**
    5. Returns answer + full source provenance (file, page, score)

    ### Example
    ```json
    {
        "question": "What are the contraindications for Metformin in renal impairment?",
        "top_k": 5
    }
    ```
    """
    pipeline = get_pipeline()

    if pipeline.get_indexed_count() == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "No documents indexed. Upload PDFs via POST /upload "
                "or place them in data/pdfs/ and call POST /ingest."
            ),
        )

    try:
        return pipeline.ask(request)
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except Exception as exc:
        logger.error(f"/ask failed: {exc}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal error: {exc}",
        )


# ── Upload PDF ─────────────────────────────────────────────────────────────────

@router.post(
    "/upload",
    response_model=IngestResponse,
    tags=["Ingestion"],
    summary="Upload and immediately ingest a PDF file",
)
async def upload_pdf(file: UploadFile = File(..., description="Medical PDF document")):
    """
    Upload a PDF and immediately process + embed it into the vector store.
    Subsequent `/ask` calls will include this document as a context source.
    """
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF files are accepted.",
        )

    upload_dir = Path(settings.pdf_upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest = upload_dir / file.filename

    try:
        with open(dest, "wb") as buf:
            shutil.copyfileobj(file.file, buf)
        size_kb = dest.stat().st_size / 1024
        logger.info(f"Saved upload: {file.filename}  ({size_kb:.1f} KB)")
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to save file: {exc}",
        )

    try:
        result = get_pipeline().ingest_single_pdf(str(dest))
        return result
    except Exception as exc:
        logger.error(f"Ingestion failed for {file.filename}: {exc}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ingestion failed: {exc}",
        )


# ── Batch Ingest ───────────────────────────────────────────────────────────────

@router.post(
    "/ingest",
    response_model=IngestResponse,
    tags=["Ingestion"],
    summary="Ingest all PDFs from the configured data directory",
)
async def ingest(request: IngestRequest = IngestRequest()):
    """
    Process every `.pdf` file in `data/pdfs/` (or your configured PDF_UPLOAD_DIR).

    Set `rebuild_index: true` to wipe and rebuild the entire vector store from scratch.
    This is useful after replacing or deleting source documents.
    """
    try:
        return get_pipeline().ingest_directory(
            pdf_dir=settings.pdf_upload_dir,
            rebuild=request.rebuild_index,
        )
    except Exception as exc:
        logger.error(f"/ingest failed: {exc}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ingestion error: {exc}",
        )


# ── List Documents ─────────────────────────────────────────────────────────────

@router.get(
    "/documents",
    response_model=DocumentListResponse,
    tags=["Ingestion"],
    summary="List all uploaded PDF files",
)
async def list_documents():
    upload_dir = Path(settings.pdf_upload_dir)
    files = []
    if upload_dir.exists():
        for f in sorted(upload_dir.glob("*.pdf")):
            files.append({
                "filename": f.name,
                "size_kb": round(f.stat().st_size / 1024, 1),
            })
    return DocumentListResponse(
        files=files,
        total_files=len(files),
        indexed_vectors=get_pipeline().get_indexed_count(),
    )


# ── Reset Index ────────────────────────────────────────────────────────────────

@router.delete(
    "/reset",
    tags=["System"],
    summary="Wipe the vector index (keeps uploaded PDFs)",
)
async def reset_index():
    """
    Deletes all embeddings from the vector store.
    Uploaded PDFs in `data/pdfs/` are preserved — call `/ingest` to re-index.
    """
    from app.services.vector_store import reset_store_singleton
    try:
        store = get_pipeline()._store()
        store.reset()
        reset_store_singleton()
        return {"message": "Vector index cleared. Call POST /ingest to rebuild."}
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        )
