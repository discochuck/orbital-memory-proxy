"""Zero-GPU adaptive Orbital Memory & Recall engine and OpenAI-compatible proxy."""

from orbital_memory.dense import EmbeddingClient, EmbeddingError
from orbital_memory.sessions import OrbitalSessionManager
from orbital_memory.store import OrbitalConfig, OrbitalMemoryStore, OrbitalRecord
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
]
__version__ = "0.2.1"
