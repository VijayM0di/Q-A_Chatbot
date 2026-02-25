"""
HuggingFace LLM Service
Supports two inference modes:
  1. api   — HuggingFace Inference API (cloud, recommended)
  2. local — transformers pipeline (runs locally, downloads weights)

Recommended Medical Models
──────────────────────────
BioMistral/BioMistral-7B           [API mode]
  • Mistral-7B continually pre-trained on PubMed Central
  • #1 open-source medical LLM on 10 medical QA benchmarks (2024)
  • Outperforms LLaMA2-7B, MedAlpaca, PMC-LLaMA on MedQA, MedMCQA

aaditya/OpenBioLLM-Llama3-8B       [API mode]
  • LLaMA-3 8B fine-tuned on medical instruction datasets
  • Strong zero-shot medical reasoning

stanford-crfm/BioMedLM             [local mode, 2.7B]
  • GPT2-style, trained exclusively on PubMed abstracts + full-text
  • Runs on CPU in ~6 GB RAM, no GPU required

google/flan-t5-large               [local mode, 780M]
  • Instruction-tuned T5, excellent for RAG where context is provided
  • Runs on CPU in ~3 GB RAM
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Tuple

from loguru import logger

from app.core.config import settings
from app.services.pdf_service import DocumentChunk


# ── Medical Prompt Builder ─────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are MedRAG, a precise medical AI assistant.
Your answers are grounded ONLY in the provided document context.
Rules:
- Never fabricate medical information not present in the context.
- If the context is insufficient, say: "The provided documents do not contain enough information to answer this question."
- Quote or cite specific sections where relevant.
- Use clinical terminology appropriately.
- Structure complex answers with clear sections.
"""

def build_medical_prompt(
    question: str,
    context_chunks: List[Tuple[DocumentChunk, float]],
) -> str:
    """Build a RAG prompt optimised for medical LLMs."""
    context_parts = []
    for i, (chunk, score) in enumerate(context_chunks, start=1):
        context_parts.append(
            f"[DOCUMENT {i}]\n"
            f"Source: {chunk.source_file}  |  Page: {chunk.page_number}  |  Relevance: {score:.3f}\n"
            f"{chunk.content.strip()}"
        )

    context = "\n\n" + ("─" * 60) + "\n\n".join(context_parts)

    # BioMistral / Mistral-style instruction template
    return (
        f"<s>[INST] {SYSTEM_PROMPT}\n\n"
        f"MEDICAL DOCUMENT CONTEXT:\n{context}\n\n"
        f"QUESTION: {question}\n\n"
        f"Provide a thorough, clinically accurate answer based on the context above. [/INST]"
    )


def build_t5_prompt(
    question: str,
    context_chunks: List[Tuple[DocumentChunk, float]],
) -> str:
    """Compact prompt for T5-style (encoder-decoder) models."""
    ctx = "\n".join(
        f"[{i}] (Page {c.page_number}, {c.source_file}): {c.content[:300]}"
        for i, (c, _) in enumerate(context_chunks, 1)
    )
    return (
        f"Answer the medical question using the context.\n"
        f"Context: {ctx}\n"
        f"Question: {question}\n"
        f"Answer:"
    )


# ── Abstract Base ──────────────────────────────────────────────────────────────

class BaseMedicalLLM(ABC):
    @abstractmethod
    def generate(self, question: str, context: List[Tuple[DocumentChunk, float]]) -> str: ...

    @property
    @abstractmethod
    def model_id(self) -> str: ...


# ── HF Inference API Mode ──────────────────────────────────────────────────────

class HFInferenceAPILLM(BaseMedicalLLM):
    """
    Uses HuggingFace's hosted Inference API.
    Best for production — no local GPU required.
    Free tier: rate-limited. HF PRO: higher limits.
    """

    def __init__(self):
        from huggingface_hub import InferenceClient
        self._model = settings.hf_llm_model
        if not settings.hf_api_token:
            logger.warning(
                "HF_API_TOKEN not set — using anonymous Inference API (heavy rate limits). "
                "Get a free token at https://huggingface.co/settings/tokens"
            )
        self._client = InferenceClient(
            model=self._model,
            token=settings.hf_api_token or None,
            timeout=120,
        )
        logger.success(f"HF Inference API ready  model={self._model}")

    @property
    def model_id(self) -> str:
        return self._model

    def generate(self, question: str, context: List[Tuple[DocumentChunk, float]]) -> str:
        prompt = build_medical_prompt(question, context)
        try:
            # Try chat completions first (works for instruct models)
            response = self._client.chat_completion(
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"Context:\n{self._build_context_str(context)}\n\nQuestion: {question}"},
                ],
                max_tokens=settings.llm_max_new_tokens,
                temperature=settings.llm_temperature,
            )
            return response.choices[0].message.content.strip()
        except Exception:
            # Fallback to text_generation
            response = self._client.text_generation(
                prompt,
                max_new_tokens=settings.llm_max_new_tokens,
                temperature=settings.llm_temperature,
                repetition_penalty=settings.llm_repetition_penalty,
                do_sample=settings.llm_temperature > 0,
            )
            return self._clean_output(response, prompt)

    @staticmethod
    def _build_context_str(context: List[Tuple[DocumentChunk, float]]) -> str:
        return "\n\n".join(
            f"[Source {i}: {c.source_file}, page {c.page_number}]\n{c.content}"
            for i, (c, _) in enumerate(context, 1)
        )

    @staticmethod
    def _clean_output(text: str, prompt: str) -> str:
        """Strip the echoed prompt from generation output."""
        if text.startswith(prompt):
            text = text[len(prompt):]
        # Strip BioMistral [/INST] artifacts
        text = text.split("[/INST]")[-1]
        return text.strip()


# ── Local Pipeline Mode ────────────────────────────────────────────────────────

class HFLocalPipelineLLM(BaseMedicalLLM):
    """
    Runs the model locally via transformers pipeline.
    Suitable for: air-gapped environments, privacy-sensitive data.

    Recommended models for CPU/low-RAM:
    - google/flan-t5-large  (~3 GB RAM, fast)
    - stanford-crfm/BioMedLM (~6 GB RAM, better medical quality)
    """

    def __init__(self):
        import torch
        from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForCausalLM

        self._model_id = settings.hf_llm_model
        self._is_t5 = "t5" in self._model_id.lower() or "flan" in self._model_id.lower()

        device = 0 if torch.cuda.is_available() else -1
        logger.info(f"Loading local model: {self._model_id}  device={'GPU' if device==0 else 'CPU'}")

        task = "text2text-generation" if self._is_t5 else "text-generation"
        self._pipe = pipeline(
            task,
            model=self._model_id,
            token=settings.hf_api_token or None,
            device=device,
            torch_dtype=torch.float16 if device == 0 else torch.float32,
        )
        logger.success(f"Local pipeline ready: {self._model_id}")

    @property
    def model_id(self) -> str:
        return self._model_id

    def generate(self, question: str, context: List[Tuple[DocumentChunk, float]]) -> str:
        if self._is_t5:
            prompt = build_t5_prompt(question, context)
            out = self._pipe(
                prompt,
                max_new_tokens=settings.llm_max_new_tokens,
                do_sample=settings.llm_temperature > 0,
                temperature=settings.llm_temperature if settings.llm_temperature > 0 else None,
            )
            return out[0]["generated_text"].strip()
        else:
            prompt = build_medical_prompt(question, context)
            out = self._pipe(
                prompt,
                max_new_tokens=settings.llm_max_new_tokens,
                temperature=settings.llm_temperature,
                repetition_penalty=settings.llm_repetition_penalty,
                do_sample=settings.llm_temperature > 0,
                return_full_text=False,
            )
            return out[0]["generated_text"].strip()


# ── Factory / Singleton ────────────────────────────────────────────────────────

_llm_singleton: BaseMedicalLLM | None = None


def get_llm() -> BaseMedicalLLM:
    global _llm_singleton
    if _llm_singleton is not None:
        return _llm_singleton

    mode = settings.hf_inference_mode
    if mode == "api":
        _llm_singleton = HFInferenceAPILLM()
    elif mode == "local":
        _llm_singleton = HFLocalPipelineLLM()
    else:
        raise ValueError(f"Unknown inference mode: {mode}. Use 'api' or 'local'.")

    return _llm_singleton
