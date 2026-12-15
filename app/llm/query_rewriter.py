"""Conversational query rewriting, multi-query expansion, and contextual compression."""

from __future__ import annotations

import re

from app.core.exceptions import LLMConfigurationError, LLMProviderError
from app.core.logging import get_logger
from app.llm.base import BaseLLMClient
from app.retrieval.base import RetrievedChunk

logger = get_logger(__name__)

_PRONOUN_OR_FOLLOWUP_RE = re.compile(
    r"\b(it|its|they|their|them|this|that|these|those|he|she|above|former|latter|more details)\b",
    re.IGNORECASE,
)


def rewrite_conversational_query(
    question: str,
    history: list[dict[str, str]],
    llm_client: BaseLLMClient | None = None,
) -> str:
    """Rewrite a context-dependent follow-up question into a standalone search query."""
    clean_q = question.strip()
    if not history:
        return clean_q

    recent_user_turns = [t["content"] for t in history if t.get("role") == "user"][-3:]
    if not recent_user_turns:
        return clean_q

    if llm_client is not None:
        history_text = "\n".join(
            f"{t['role'].upper()}: {t['content']}" for t in history[-6:]
        )
        try:
            resp = llm_client.generate(
                system_prompt=(
                    "Rewrite the follow-up question into a self-contained search query using the "
                    "conversation history. Return ONLY the rewritten query with no commentary."
                ),
                user_prompt=f"Conversation:\n{history_text}\n\nFollow-up question: {clean_q}",
                temperature=0.0,
                max_tokens=128,
            )
            rewritten = resp.content.strip().strip('"')
            if rewritten:
                return rewritten
        except (LLMConfigurationError, LLMProviderError) as exc:
            logger.warning("LLM query rewrite skipped (%s); using heuristic fallback.", exc)

    # Heuristic fallback when question contains coreferences like "its", "it", "they"
    if _PRONOUN_OR_FOLLOWUP_RE.search(clean_q):
        anchor = recent_user_turns[-1].strip().rstrip("?")
        return f"{clean_q} (context: {anchor})"
    return clean_q


def generate_multi_queries(
    query: str,
    llm_client: BaseLLMClient | None = None,
    num_variants: int = 2,
) -> list[str]:
    """Generate alternative search query formulations for multi-query retrieval."""
    clean_q = query.strip()
    if not clean_q:
        return []

    if llm_client is not None:
        try:
            resp = llm_client.generate(
                system_prompt=(
                    f"Generate {num_variants} concise alternative search queries for retrieving "
                    "relevant technical passages for the user's question. Output one query per line."
                ),
                user_prompt=clean_q,
                temperature=0.2,
                max_tokens=160,
            )
            lines = [
                re.sub(r"^\d+[\).\s-]+", "", line).strip()
                for line in resp.content.splitlines()
                if line.strip()
            ]
            unique = [clean_q]
            for line in lines:
                if line and line not in unique:
                    unique.append(line)
                if len(unique) >= num_variants + 1:
                    break
            return unique
        except (LLMConfigurationError, LLMProviderError) as exc:
            logger.warning("Multi-query LLM expansion skipped (%s); using lexical variant.", exc)

    # Lightweight deterministic fallback variant (keyword-focused)
    keywords = [w for w in re.findall(r"[A-Za-z0-9_-]{3,}", clean_q) if w.lower() not in {
        "what", "when", "where", "which", "how", "does", "with", "from", "that", "this", "about"
    }]
    if len(keywords) >= 2:
        keyword_query = " ".join(keywords)
        if keyword_query.lower() != clean_q.lower():
            return [clean_q, keyword_query]
    return [clean_q]


def compress_retrieved_chunks(
    query: str,
    chunks: list[RetrievedChunk],
    *,
    max_sentences_per_chunk: int = 4,
) -> list[RetrievedChunk]:
    """Extractive contextual compression keeping the highest-overlap sentences per chunk."""
    query_terms = set(re.findall(r"[a-z0-9]+", query.lower()))
    if not query_terms or not chunks:
        return chunks

    compressed: list[RetrievedChunk] = []
    for chunk in chunks:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", chunk.content) if s.strip()]
        if len(sentences) <= max_sentences_per_chunk:
            compressed.append(chunk)
            continue

        scored_sentences = []
        for idx, sent in enumerate(sentences):
            sent_terms = set(re.findall(r"[a-z0-9]+", sent.lower()))
            overlap = len(query_terms & sent_terms)
            scored_sentences.append((idx, overlap, sent))

        top_indices = {
            idx
            for idx, _, _ in sorted(
                scored_sentences, key=lambda x: (x[1], -x[0]), reverse=True
            )[:max_sentences_per_chunk]
        }
        kept = [s for idx, s in enumerate(sentences) if idx in top_indices]
        chunk.content = " ".join(kept)
        compressed.append(chunk)
    return compressed
