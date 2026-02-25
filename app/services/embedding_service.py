"""
HuggingFace Embedding Service
Uses medical-specialised sentence-transformer models for dense retrieval.

Primary  : abhinand/MedEmbed-base-v0.1  (best medical retrieval MTEB scores)
Fallback : NeuML/pubmedbert-base-embeddings (PubMed-trained BERT)
"""
from __future__ import annotations

from typing import List, Optional
import numpy as np
from loguru import logger
from sentence_transformers import SentenceTransformer

from app.core.config import settings


class MedicalEmbeddingModel:
    """
    Singleton wrapper around sentence-transformers for medical text.

    Model notes:
    - abhinand/MedEmbed-base-v0.1
        Fine-tuned on clinical notes + PubMed Central.
        Outperforms general BGE-base by 10%+ on MedicalQARetrieval,
        NFCorpus, PublicHealthQA, and TRECCOVID benchmarks.
    - NeuML/pubmedbert-base-embeddings
        PubMedBERT continually pre-trained + sentence-transformer fine-tuning.
        768-dim, strong on biomedical semantic similarity.
    """

    _instance: Optional["MedicalEmbeddingModel"] = None

    def __init__(self, model_name: str):
        logger.info(f"Loading medical embedding model: {model_name}")
        self.model_name = model_name
        try:
            self.model = SentenceTransformer(
                model_name,
                token=settings.hf_api_token or None,
            )
            self.dim = self.model.get_sentence_embedding_dimension()
            logger.success(f"Embedding model ready: {model_name}  dim={self.dim}")
        except Exception as exc:
            # Graceful fallback
            fallback = "NeuML/pubmedbert-base-embeddings"
            logger.warning(
                f"Failed to load {model_name}: {exc}\n"
                f"  → Falling back to {fallback}"
            )
            self.model = SentenceTransformer(fallback)
            self.model_name = fallback
            self.dim = self.model.get_sentence_embedding_dimension()
            logger.success(f"Fallback embedding model ready: {fallback}  dim={self.dim}")

    @classmethod
    def get_instance(cls) -> "MedicalEmbeddingModel":
        if cls._instance is None:
            cls._instance = cls(settings.hf_embedding_model)
        return cls._instance

    def encode(self, texts: List[str], batch_size: int = 64) -> np.ndarray:
        """Encode a list of texts to L2-normalised embeddings."""
        if not texts:
            return np.empty((0, self.dim), dtype="float32")

        logger.debug(f"Encoding {len(texts)} texts  (batch_size={batch_size})")
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=len(texts) > 200,
            normalize_embeddings=True,   # cosine-ready
            convert_to_numpy=True,
        )
        return embeddings.astype("float32")
