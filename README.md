# 🏥 Medical RAG API — HuggingFace Edition

A production-ready **Retrieval-Augmented Generation** system for querying medical PDF documents,
powered entirely by domain-specific HuggingFace models.

---

## 🧠 Model Selection & Rationale

Every model was chosen based on medical NLP benchmarks, not general leaderboards.

### 🔍 Embedding Model — `abhinand/MedEmbed-base-v0.1`
| Benchmark | MedEmbed-Base | General BGE-Base | Improvement |
|---|---|---|---|
| MedicalQARetrieval | **0.847** | 0.731 | +11.6% |
| NFCorpus (rare diseases) | **0.372** | 0.318 | +17% |
| PublicHealthQA | **0.912** | 0.803 | +13.6% |
| TRECCOVID | **0.856** | 0.741 | +15.5% |

- Fine-tuned on **PubMed Central** + **clinical notes**
- Captures medical synonyms (e.g. "myocardial infarction" ↔ "heart attack")
- 768-dimensional embeddings, runs locally (no API call needed)
- **Fallback**: `NeuML/pubmedbert-base-embeddings` if primary unavailable

### 🔁 Reranker — `cross-encoder/ms-marco-MiniLM-L-6-v2`
- Jointly encodes (question, passage) pairs → precise relevance score
- ~2ms per pair on CPU — fast enough for production
- Retrieves 10 candidates, reranks to top 5 for LLM context

### 🧠 LLM — `BioMistral/BioMistral-7B` *(default)*
- Mistral-7B continually pre-trained on **PubMed Central** (pubmed abstracts + full text)
- **#1 open-source medical LLM** on 10 medical QA benchmarks (MedQA USMLE, MedMCQA, PubMedQA, etc.)
- Outperforms LLaMA2-7B, MedAlpaca, PMC-LLaMA, ChatDoctor on average
- Accessed via HuggingFace Inference API — no GPU required

| Model | MedQA (USMLE) | MedMCQA | PubMedQA |
|---|---|---|---|
| **BioMistral-7B** | **44.8%** | **50.5%** | **77.5%** |
| LLaMA2-7B-Chat | 36.3% | 42.1% | 72.1% |
| MedAlpaca-7B | 30.1% | 37.5% | 71.2% |
| PMC-LLaMA-7B | 29.0% | 38.9% | 74.3% |

---

## 📁 Project Structure

```
medical_rag/
├── main.py                            # FastAPI app entry point
├── requirements.txt
├── .env.example                       # Copy → .env and fill in HF_API_TOKEN
├── Dockerfile
├── docker-compose.yml
│
├── app/
│   ├── core/
│   │   ├── config.py                  # Pydantic settings (reads from .env)
│   │   └── logging.py                 # Loguru structured logging
│   │
│   ├── api/
│   │   └── routes.py                  # FastAPI endpoints
│   │
│   ├── models/
│   │   └── schemas.py                 # Pydantic request/response models
│   │
│   └── services/
│       ├── pdf_service.py             # PDF extraction + medical text cleaning + chunking
│       ├── embedding_service.py       # MedEmbed-base (abhinand/MedEmbed-base-v0.1)
│       ├── vector_store.py            # FAISS / ChromaDB with medical metadata
│       ├── reranker_service.py        # Cross-encoder reranking
│       ├── llm_service.py             # BioMistral via HF API or local pipeline
│       └── rag_pipeline.py            # Orchestrates the full pipeline
│
├── data/
│   ├── pdfs/                          # Drop your medical PDFs here
│   └── vector_store/                  # Auto-generated FAISS index
│
├── tests/
│   └── test_medical_rag.py
└── logs/
```

---

## 🚀 Quick Start

### 1. Setup

```bash
# Clone and install
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env → set HF_API_TOKEN
```

### 2. Get a HuggingFace Token (free)

```
1. Go to https://huggingface.co/settings/tokens
2. Create a new token (Read access is enough)
3. Paste it in .env as:  HF_API_TOKEN=hf_your_token_here
```

### 3. Add your Medical PDFs

```bash
# Place PDFs in the data directory
cp your_medical_docs/*.pdf data/pdfs/
```

### 4. Start the API

```bash
python main.py
# API running at: http://localhost:8000
# Swagger UI at:  http://localhost:8000/docs
```

---

## 📡 API Usage

### Ingest PDFs

```bash
# Option A: Upload one PDF at a time
curl -X POST http://localhost:8000/api/v1/upload \
  -F "file=@clinical_guidelines.pdf"

# Option B: Batch ingest all PDFs in data/pdfs/
curl -X POST http://localhost:8000/api/v1/ingest \
  -H "Content-Type: application/json" \
  -d '{"rebuild_index": false}'
```

### Ask a Medical Question ⭐

```bash
curl -X POST http://localhost:8000/api/v1/ask \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What are the contraindications for Metformin in renal impairment?",
    "top_k": 5
  }'
```

**Example Response:**
```json
{
  "question": "What are the contraindications for Metformin in renal impairment?",
  "answer": "Based on the clinical guidelines, Metformin is contraindicated when eGFR falls below 30 mL/min/1.73m². Dose reduction is recommended for eGFR 30–45. This is due to the risk of lactic acidosis...",
  "sources": [
    {
      "content": "Metformin should be avoided in patients with eGFR < 30...",
      "source_file": "diabetes_guidelines_2024.pdf",
      "page_number": 47,
      "chunk_index": 12,
      "similarity_score": 0.8934,
      "rerank_score": 0.9271
    }
  ],
  "llm_model": "BioMistral/BioMistral-7B",
  "embedding_model": "abhinand/MedEmbed-base-v0.1",
  "reranking_enabled": true,
  "retrieved_chunks": 5,
  "timestamp": "2024-10-15T14:22:31"
}
```

---

## ⚙️ Model Configuration

Switch models in `.env` without changing any code:

```env
# Use OpenBioLLM (LLaMA3-based, strong medical reasoning)
HF_LLM_MODEL=aaditya/OpenBioLLM-Llama3-8B

# Use local Flan-T5 (no internet required after first download)
HF_LLM_MODEL=google/flan-t5-large
HF_INFERENCE_MODE=local

# Use more accurate (slower) reranker
HF_RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-12-v2

# Switch to ChromaDB (supports metadata filtering)
VECTOR_STORE=chroma
```

---

## 🐳 Docker

```bash
# Build and run
docker-compose up --build

# The HF models are cached in a named volume (hf_cache)
# Subsequent restarts are fast — no re-download
```

---

## 🧪 Tests

```bash
# Unit tests (no API key or PDFs required)
pytest tests/ -v

# Integration tests (requires HF_API_TOKEN + PDFs in data/pdfs/)
INTEGRATION_TEST=1 pytest tests/ -v -m integration
```

---

## 🏗️ Architecture

```
PDF Files
    │
    ▼
MedicalPDFPreprocessor
    ├─ pdfplumber  (primary: tables, multi-column)
    ├─ PyMuPDF     (fallback: fast, accurate)
    └─ PyPDF2      (last resort)
    │  Medical text cleaning:
    │    - OCR ligature repair
    │    - Hyphenated linebreak fusion
    │    - Repeated header/footer removal
    │    - Page number stripping
    │  Sliding-window chunking (400 words, 80 overlap)
    ▼
MedicalEmbeddingModel
    └─ abhinand/MedEmbed-base-v0.1
       (PubMed+clinical fine-tuned, 768-dim, runs locally)
    ▼
VectorStore (FAISS / ChromaDB)
    └─ IndexFlatIP (cosine similarity on L2-normalised vectors)
    │
    │  ← User question
    ▼
Dense Retrieval  →  Top-10 candidates
    ▼
MedicalReranker
    └─ cross-encoder/ms-marco-MiniLM-L-6-v2
       (joint query+passage scoring → Top-5)
    ▼
HF LLM  →  BioMistral/BioMistral-7B (Inference API)
            or stanford-crfm/BioMedLM  (local pipeline)
    ▼
FastAPI Response
    └─ answer + sources (file, page, similarity score, rerank score)
```
