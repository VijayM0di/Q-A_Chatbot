"""
PDF Preprocessing Service
Handles multi-backend extraction (pdfplumber → PyMuPDF → PyPDF2),
medical-aware text cleaning, and sliding-window chunking.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Any

from loguru import logger


@dataclass
class DocumentChunk:
    """A single text chunk with full provenance metadata."""
    content: str
    source_file: str
    page_number: int
    chunk_index: int
    metadata: Dict[str, Any] = field(default_factory=dict)


class MedicalPDFPreprocessor:
    """
    Multi-backend PDF text extractor optimised for medical documents.

    Extraction backends tried in order:
      1. pdfplumber  — best for complex layouts, tables, multi-column
      2. PyMuPDF     — fastest, excellent for standard PDFs
      3. PyPDF2      — fallback
    """

    # Medical abbreviations we should NOT split on (. would break sentences)
    _MEDICAL_ABBREVS = re.compile(
        r"\b(Dr|Mr|Mrs|Ms|Prof|Fig|et al|i\.e|e\.g|vs|approx|dept|"
        r"mg|mL|mmHg|bpm|mcg|µg|IU|mEq|mmol|kg|cm|mm)\."
    )

    def __init__(self, chunk_size: int = 400, chunk_overlap: int = 80):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._backend = self._detect_backend()
        logger.info(
            f"MedicalPDFPreprocessor ready | backend={self._backend} "
            f"| chunk={chunk_size} words | overlap={chunk_overlap} words"
        )

    # ── Backend Detection ──────────────────────────────────────────────────────

    @staticmethod
    def _detect_backend() -> str:
        try:
            import pdfplumber  # noqa
            return "pdfplumber"
        except ImportError:
            pass
        try:
            import fitz  # noqa (PyMuPDF)
            return "pymupdf"
        except ImportError:
            pass
        return "pypdf2"

    # ── Extraction ─────────────────────────────────────────────────────────────

    def extract_pages(self, pdf_path: str) -> List[Dict[str, Any]]:
        """Return list of {page_number, text, source_file} dicts."""
        path = Path(pdf_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        logger.info(f"Extracting: {path.name}  [{self._backend}]")

        if self._backend == "pdfplumber":
            return self._extract_pdfplumber(path)
        elif self._backend == "pymupdf":
            return self._extract_pymupdf(path)
        else:
            return self._extract_pypdf2(path)

    def _extract_pdfplumber(self, path: Path) -> List[Dict]:
        import pdfplumber
        pages = []
        with pdfplumber.open(str(path)) as pdf:
            for i, page in enumerate(pdf.pages, start=1):
                text = page.extract_text(x_tolerance=2, y_tolerance=2) or ""
                # Also extract tables as text
                for table in page.extract_tables() or []:
                    for row in table:
                        row_text = " | ".join(str(c) for c in row if c)
                        text += "\n" + row_text
                pages.append({
                    "page_number": i,
                    "text": text,
                    "source_file": path.name,
                })
        return pages

    def _extract_pymupdf(self, path: Path) -> List[Dict]:
        import fitz
        pages = []
        with fitz.open(str(path)) as doc:
            for i, page in enumerate(doc, start=1):
                text = page.get_text("text") or ""
                pages.append({
                    "page_number": i,
                    "text": text,
                    "source_file": path.name,
                })
        return pages

    def _extract_pypdf2(self, path: Path) -> List[Dict]:
        import PyPDF2
        pages = []
        with open(str(path), "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for i, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                pages.append({
                    "page_number": i,
                    "text": text,
                    "source_file": path.name,
                })
        return pages

    # ── Medical Text Cleaning ──────────────────────────────────────────────────

    def clean_text(self, raw: str) -> str:
        """
        Medical-aware text cleaning:
        - Preserves dosage notation (e.g. "10 mg/day")
        - Preserves lab values (e.g. "HbA1c: 7.2%")
        - Removes OCR noise, ligatures, excessive whitespace
        """
        # Fix common OCR ligatures
        for src, dst in [("ﬁ", "fi"), ("ﬂ", "fl"), ("ﬀ", "ff"), ("ﬃ", "ffi")]:
            raw = raw.replace(src, dst)

        # Remove non-ASCII except medical symbols
        raw = re.sub(r"[^\x20-\x7E\n°µ±≤≥×÷]", " ", raw)

        # Remove standalone page numbers
        raw = re.sub(r"(?m)^\s*\d{1,4}\s*$", "", raw)

        # Remove repetitive header/footer lines (same text ≥3 times)
        lines = raw.split("\n")
        from collections import Counter
        line_counts = Counter(ln.strip() for ln in lines if ln.strip())
        noise = {ln for ln, cnt in line_counts.items() if cnt >= 3 and len(ln) < 80}
        lines = [ln for ln in lines if ln.strip() not in noise]
        raw = "\n".join(lines)

        # Collapse multiple blank lines
        raw = re.sub(r"\n{3,}", "\n\n", raw)

        # Fix hyphenated line breaks common in PDFs: "treat-\nment" → "treatment"
        raw = re.sub(r"(\w)-\n(\w)", r"\1\2", raw)

        # Normalize spaces
        raw = re.sub(r"[ \t]{2,}", " ", raw)

        return raw.strip()

    # ── Sliding-Window Chunking ────────────────────────────────────────────────

    def chunk_text(
        self,
        text: str,
        source_file: str,
        page_number: int,
        start_chunk_idx: int = 0,
    ) -> List[DocumentChunk]:
        """
        Sliding-window word-level chunking.
        Ensures each chunk has meaningful medical content (min 40 words).
        """
        words = text.split()
        if len(words) < 10:
            return []

        chunks: List[DocumentChunk] = []
        step = max(1, self.chunk_size - self.chunk_overlap)
        chunk_idx = start_chunk_idx

        for start in range(0, len(words), step):
            chunk_words = words[start : start + self.chunk_size]
            if len(chunk_words) < 40:
                # Merge tiny trailing chunk into the previous one
                if chunks:
                    prev = chunks[-1]
                    merged = prev.content + " " + " ".join(chunk_words)
                    chunks[-1] = DocumentChunk(
                        content=merged,
                        source_file=prev.source_file,
                        page_number=prev.page_number,
                        chunk_index=prev.chunk_index,
                        metadata={**prev.metadata, "word_count": len(merged.split())},
                    )
                break

            content = " ".join(chunk_words)
            chunks.append(
                DocumentChunk(
                    content=content,
                    source_file=source_file,
                    page_number=page_number,
                    chunk_index=chunk_idx,
                    metadata={
                        "source_file": source_file,
                        "page_number": page_number,
                        "chunk_index": chunk_idx,
                        "word_count": len(chunk_words),
                        "char_count": len(content),
                    },
                )
            )
            chunk_idx += 1

        return chunks

    # ── Full Pipeline ──────────────────────────────────────────────────────────

    def process_pdf(self, pdf_path: str) -> List[DocumentChunk]:
        """Extract → Clean → Chunk a single PDF."""
        pages = self.extract_pages(pdf_path)
        all_chunks: List[DocumentChunk] = []
        running_idx = 0

        for page in pages:
            cleaned = self.clean_text(page["text"])
            if not cleaned:
                continue
            chunks = self.chunk_text(
                cleaned,
                source_file=page["source_file"],
                page_number=page["page_number"],
                start_chunk_idx=running_idx,
            )
            running_idx += len(chunks)
            all_chunks.extend(chunks)

        logger.success(
            f"Processed {Path(pdf_path).name}: "
            f"{len(pages)} pages → {len(all_chunks)} chunks"
        )
        return all_chunks

    def process_directory(self, directory: str) -> List[DocumentChunk]:
        """Process all PDFs in a directory."""
        pdf_dir = Path(directory)
        pdf_files = sorted(pdf_dir.glob("*.pdf"))

        if not pdf_files:
            logger.warning(f"No PDFs found in: {directory}")
            return []

        logger.info(f"Processing {len(pdf_files)} PDF(s) from: {directory}")
        all_chunks: List[DocumentChunk] = []

        for pdf_file in pdf_files:
            try:
                chunks = self.process_pdf(str(pdf_file))
                all_chunks.extend(chunks)
            except Exception as exc:
                logger.error(f"Skipping {pdf_file.name}: {exc}")

        logger.success(
            f"Directory processed: {len(pdf_files)} files → {len(all_chunks)} total chunks"
        )
        return all_chunks
