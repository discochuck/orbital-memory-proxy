"""Backwards-compatible public facade for the Orbital Memory engine.

The implementation lives in modular submodules:
- `orbital_memory.text`     — normalization, stemming, term extraction, framing
- `orbital_memory.tokens`   — script-aware heuristic & optional backend `/tokenize`
- `orbital_memory.dense`    — optional OpenAI `/v1/embeddings` client
- `orbital_memory.store`    — SQLite WAL store, IC write gate, retirements, hybrid recall
- `orbital_memory.sessions` — reference-counted session pool, TTL/disk bounds, adaptive rewriting
"""
from __future__ import annotations

from orbital_memory.dense import EmbeddingClient, EmbeddingError
from orbital_memory.sessions import OrbitalSessionManager
from orbital_memory.store import OrbitalConfig, OrbitalMemoryStore, OrbitalRecord
from orbital_memory.text import (
    extract_entity_sig,
    extract_entity_terms,
    extract_payload_sig,
    extract_query_proper_terms,
    extract_stems,
    extract_terms,
    extract_text_from_content,
    group_convo_messages,
    light_stem,
    message_char_len,
    message_ingest_text,
    normalize_system_prompt_for_identity,
    prepend_text_to_message,
    sanitize_recall_text,
    split_long_document_message,
    truncate_preserving_ends,
)
from orbital_memory.tokens import (
    TokenCounter,
    estimate_json_tokens,
    estimate_messages_tokens,
    heuristic_tokens as estimate_tokens,
)

__all__ = [
    "EmbeddingClient",
    "EmbeddingError",
    "OrbitalConfig",
    "OrbitalMemoryStore",
    "OrbitalRecord",
    "OrbitalSessionManager",
    "TokenCounter",
    "estimate_json_tokens",
    "estimate_messages_tokens",
    "estimate_tokens",
    "extract_entity_sig",
    "extract_entity_terms",
    "extract_payload_sig",
    "extract_query_proper_terms",
    "extract_stems",
    "extract_terms",
    "extract_text_from_content",
    "group_convo_messages",
    "light_stem",
    "message_char_len",
    "message_ingest_text",
    "normalize_system_prompt_for_identity",
    "prepend_text_to_message",
    "sanitize_recall_text",
    "split_long_document_message",
    "truncate_preserving_ends",
]
