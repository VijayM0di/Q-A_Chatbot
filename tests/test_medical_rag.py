"""
Medical RAG API — Test Suite
Run unit tests:        pytest tests/ -v
Run integration tests: pytest tests/ -v -m integration
"""
from __future__ import annotations

import pytest
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

from app.services.pdf_service import MedicalPDFPreprocessor, DocumentChunk
from app.models.schemas import AskRequest, IngestRequest


# ── PDF Preprocessor ───────────────────────────────────────────────────────────

class TestMedicalPDFPreprocessor:
    def setup_method(self):
        self.pp = MedicalPDFPreprocessor(chunk_size=50, chunk_overlap=10)

    def test_clean_text_collapses_whitespace(self):
        result = self.pp.clean_text("Hello   World\n\n\n\nFoo   Bar")
        assert "   " not in result
        assert "\n\n\n" not in result

    def test_clean_text_fixes_hyphenated_linebreaks(self):
        result = self.pp.clean_text("treat-\nment")
        assert "treatment" in result

    def test_clean_text_removes_standalone_page_numbers(self):
        result = self.pp.clean_text("Some text\n\n42\n\nMore text")
        lines = [ln.strip() for ln in result.split("\n")]
        assert "42" not in lines

    def test_clean_text_removes_repeated_headers(self):
        # Simulate a page header repeated many times
        text = "Journal of Medicine\n" * 5 + "Actual content here"
        result = self.pp.clean_text(text)
        # Should have filtered out repetitions
        assert result.count("Journal of Medicine") < 5

    def test_chunk_text_basic(self):
        words = ["word" + str(i) for i in range(200)]
        text = " ".join(words)
        chunks = self.pp.chunk_text(text, "test.pdf", page_number=1)
        assert len(chunks) > 1
        assert all(isinstance(c, DocumentChunk) for c in chunks)
        assert all(c.source_file == "test.pdf" for c in chunks)
        assert all(c.page_number == 1 for c in chunks)

    def test_chunk_text_overlap(self):
        words = ["word" + str(i) for i in range(200)]
        text = " ".join(words)
        chunks = self.pp.chunk_text(text, "test.pdf", 1)
        if len(chunks) >= 2:
            words0 = set(chunks[0].content.split())
            words1 = set(chunks[1].content.split())
            assert len(words0 & words1) > 0  # chunks share words due to overlap

    def test_chunk_text_skips_tiny_text(self):
        chunks = self.pp.chunk_text("Too short", "x.pdf", 1)
        assert chunks == []

    def test_process_nonexistent_pdf_raises(self):
        with pytest.raises(FileNotFoundError):
            self.pp.process_pdf("/nonexistent/file.pdf")

    def test_process_empty_directory(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            chunks = self.pp.process_directory(tmpdir)
            assert chunks == []


# ── Schemas ────────────────────────────────────────────────────────────────────

class TestSchemas:
    def test_ask_request_valid(self):
        req = AskRequest(question="What are the symptoms of pneumonia?")
        assert req.question == "What are the symptoms of pneumonia?"
        assert req.top_k is None

    def test_ask_request_with_top_k(self):
        req = AskRequest(question="Describe hypertension treatment", top_k=3)
        assert req.top_k == 3

    def test_ask_request_question_too_short(self):
        with pytest.raises(Exception):
            AskRequest(question="Hi")

    def test_ask_request_top_k_out_of_range(self):
        with pytest.raises(Exception):
            AskRequest(question="What is diabetes?", top_k=0)
        with pytest.raises(Exception):
            AskRequest(question="What is diabetes?", top_k=99)

    def test_ingest_request_defaults(self):
        req = IngestRequest()
        assert req.rebuild_index is False

    def test_ingest_request_rebuild(self):
        req = IngestRequest(rebuild_index=True)
        assert req.rebuild_index is True


# ── RAG Pipeline ───────────────────────────────────────────────────────────────

class TestRAGPipelineLogic:
    def test_empty_store_returns_zero(self):
        from app.services.rag_pipeline import MedicalRAGPipeline
        pipeline = MedicalRAGPipeline()

        mock_store = MagicMock()
        mock_store.count.return_value = 0

        with patch.object(pipeline, "_store", return_value=mock_store):
            assert pipeline.get_indexed_count() == 0

    def test_ask_with_empty_store_returns_helpful_message(self):
        from app.services.rag_pipeline import MedicalRAGPipeline
        pipeline = MedicalRAGPipeline()

        with patch.object(pipeline, "retrieve", return_value=[]):
            req = AskRequest(question="What is the dosage for aspirin?")
            resp = pipeline.ask(req)
            assert resp.retrieved_chunks == 0
            assert "No relevant information" in resp.answer

    def test_ingest_empty_directory(self):
        from app.services.rag_pipeline import MedicalRAGPipeline
        pipeline = MedicalRAGPipeline()

        with tempfile.TemporaryDirectory() as tmpdir:
            result = pipeline.ingest_directory(tmpdir)
            assert result.files_processed == 0

    def test_source_reference_fields(self):
        from app.models.schemas import SourceReference
        src = SourceReference(
            content="Metformin is contraindicated in eGFR < 30",
            source_file="drug_guide.pdf",
            page_number=42,
            chunk_index=3,
            similarity_score=0.87,
            rerank_score=0.92,
        )
        assert src.source_file == "drug_guide.pdf"
        assert src.rerank_score == 0.92


# ── Embedding Service ──────────────────────────────────────────────────────────

class TestEmbeddingServiceMocked:
    def test_encode_returns_correct_shape(self):
        from app.services.embedding_service import MedicalEmbeddingModel
        mock_model = MagicMock()
        mock_model.encode.return_value = __import__("numpy").zeros((3, 768), dtype="float32")
        mock_model.get_sentence_embedding_dimension.return_value = 768

        instance = MedicalEmbeddingModel.__new__(MedicalEmbeddingModel)
        instance.model = mock_model
        instance.model_name = "test-model"
        instance.dim = 768

        texts = ["fever", "hypertension", "diabetes"]
        embeddings = instance.encode(texts)
        assert embeddings.shape == (3, 768)

    def test_encode_empty_list(self):
        import numpy as np
        from app.services.embedding_service import MedicalEmbeddingModel
        instance = MedicalEmbeddingModel.__new__(MedicalEmbeddingModel)
        instance.dim = 768

        result = instance.encode([])
        assert result.shape[0] == 0


# ── Integration Tests (requires actual PDFs + HF token) ───────────────────────

@pytest.mark.integration
class TestFullPipeline:
    """
    Set env var INTEGRATION_TEST=1 and HF_API_TOKEN to run these.
    Requires PDF files in data/pdfs/.
    """

    def test_ingest_and_ask(self):
        import os
        if not os.getenv("INTEGRATION_TEST"):
            pytest.skip("Set INTEGRATION_TEST=1 to run")

        from app.services.rag_pipeline import MedicalRAGPipeline
        pipeline = MedicalRAGPipeline()

        pdf_dir = Path("data/pdfs")
        if not list(pdf_dir.glob("*.pdf")):
            pytest.skip("No PDFs in data/pdfs/")

        ingest_result = pipeline.ingest_directory(str(pdf_dir))
        assert ingest_result.files_processed > 0
        assert ingest_result.total_chunks > 0

        req = AskRequest(question="What medical conditions or drugs are described?")
        resp = pipeline.ask(req)
        assert len(resp.answer) > 20
        assert len(resp.sources) > 0
        assert all(s.similarity_score > 0 for s in resp.sources)
