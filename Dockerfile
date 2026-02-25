FROM python:3.11-slim

WORKDIR /app

# System deps
RUN apt-get update && apt-get install -y \
    build-essential \
    libffi-dev \
    libssl-dev \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download the medical embedding model at build time
# (avoids cold-start delays in production)
RUN python -c "from sentence_transformers import SentenceTransformer; \
    SentenceTransformer('abhinand/MedEmbed-base-v0.1')" || \
    python -c "from sentence_transformers import SentenceTransformer; \
    SentenceTransformer('NeuML/pubmedbert-base-embeddings')"

# Pre-download the reranker
RUN python -c "from sentence_transformers import CrossEncoder; \
    CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"

COPY . .

# Required dirs
RUN mkdir -p data/pdfs data/vector_store logs

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
