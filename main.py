"""
Medical RAG API — Main Application
FastAPI app with lifespan startup/shutdown, CORS, and Swagger docs.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
# from loguru import logger

from app.core.config import settings
# from app.core.logging import setup_logging
from app.api.routes import router


# ── Lifespan (startup / shutdown) ─────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    # ── Startup ──
    # setup_logging()

    # logger.info("=" * 60)
    # logger.info(f"  {settings.app_name}  v{settings.app_version}")
    # logger.info("=" * 60)
    # logger.info(f"  LLM Model       : {settings.hf_llm_model}")
    # logger.info(f"  Inference Mode  : {settings.hf_inference_mode}")
    # logger.info(f"  Embedding Model : {settings.hf_embedding_model}")
    # logger.info(f"  Reranker        : {settings.hf_reranker_model} (enabled={settings.enable_reranking})")
    # logger.info(f"  Vector Store    : {settings.vector_store.upper()}")
    # logger.info(f"  Chunk Size      : {settings.chunk_size} words (overlap={settings.chunk_overlap})")
    # logger.info(f"  Top-K Retrieve  : {settings.top_k_retrieve}  →  Rerank to: {settings.top_k_rerank}")
    # logger.info("=" * 60)

    # Ensure required directories exist
    for d in [settings.pdf_upload_dir, settings.vector_store_path, "logs"]:
        Path(d).mkdir(parents=True, exist_ok=True)

    # Pre-load vector store (checks for existing index)
    from app.services.rag_pipeline import get_pipeline
    pipeline = get_pipeline()
    count = pipeline.get_indexed_count()

    # if count > 0:
    #     logger.success(f"  Vector store loaded: {count:,} chunks indexed ✓")
    # else:
    #     logger.warning("  Vector store is empty.")
    #     logger.warning("  → Upload PDFs via POST /api/v1/upload")
    #     logger.warning("  → Or place PDFs in data/pdfs/ and call POST /api/v1/ingest")

    yield  # ── Application running ──

    # ── Shutdown ──
    # logger.info("Medical RAG API shutting down...")


# ── App Factory ────────────────────────────────────────────────────────────────

def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="""
## 🏥 Medical RAG API

**Retrieval-Augmented Generation for Medical PDF Documents**

Powered by domain-specific HuggingFace models:

| Component | Model | Purpose |
|---|---|---|
| 🔍 Embeddings | `abhinand/MedEmbed-base-v0.1` | Medical retrieval (#1 on MTEB medical benchmarks) |
| 🔁 Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Precision reranking of top candidates |
| 🧠 LLM | `BioMistral/BioMistral-7B` | Medical answer generation (PubMed-pretrained) |
| 💾 Vector DB | FAISS / ChromaDB | Dense similarity search |

### Workflow
1. **Ingest**: `POST /api/v1/upload` (single PDF) or `POST /api/v1/ingest` (batch)
2. **Query**: `POST /api/v1/ask` with your medical question
3. **Receive**: Grounded answer + source references with page numbers and similarity scores

### Example Question
```json
POST /api/v1/ask
{
    "question": "What are the contraindications for Metformin in patients with renal impairment?"
}
```
        """,
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # ── CORS ──
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
        allow_credentials=True,
    )

    # ── Routes ──
    app.include_router(router, prefix="/api/v1")

    # ── Root ──
    @app.get("/", include_in_schema=False)
    async def root():
        return JSONResponse({
            "service": settings.app_name,
            "version": settings.app_version,
            "docs": "/docs",
            "health": "/api/v1/health",
            "endpoints": {
                "upload": "POST /api/v1/upload",
                "ingest": "POST /api/v1/ingest",
                "ask": "POST /api/v1/ask",
                "documents": "GET /api/v1/documents",
            },
        })

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=settings.debug,
        log_level="debug" if settings.debug else "info",
    )
