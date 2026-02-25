from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field
from typing import Literal


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # App
    app_name: str = "Medical RAG API"
    app_version: str = "2.0.0"
    debug: bool = False

    # HuggingFace Auth
    hf_api_token: str = ""

    # LLM
    hf_llm_model: str = "BioMistral/BioMistral-7B"
    hf_inference_mode: Literal["api", "local"] = "api"

    # LLM generation params
    llm_max_new_tokens: int = 512
    llm_temperature: float = 0.1
    llm_repetition_penalty: float = 1.15

    # Embeddings
    hf_embedding_model: str = "abhinand/MedEmbed-base-v0.1"

    # Reranker
    hf_reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    enable_reranking: bool = True

    # Vector Store
    vector_store: Literal["faiss", "chroma"] = "faiss"
    vector_store_path: str = "./data/vector_store"
    chroma_collection: str = "medical_docs"

    # Chunking
    chunk_size: int = 400
    chunk_overlap: int = 80
    top_k_retrieve: int = 10
    top_k_rerank: int = 5

    # Upload
    pdf_upload_dir: str = "./data/pdfs"


# Singleton
settings = Settings()
