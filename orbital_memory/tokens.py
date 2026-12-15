"""Token counting: a conservative script-aware heuristic plus optional exact backend counts.

The heuristic never loads a model tokenizer. It assumes ~3.3 ASCII characters per token
(code and JSON are denser than English prose), ~1.6 characters per token for other
non-ASCII scripts, and 1.25 tokens per CJK / Hangul / Kana character, so it overestimates
rather than underestimates for most tokenizers.

When the upstream server exposes a tokenizer endpoint (llama.cpp `llama-server` and vLLM
both serve `POST /tokenize`), `TokenCounter.exact*` returns the backend's real count so the
proxy can verify its output fits the backend context window.
"""
from __future__ import annotations

import json
import math
import re
import threading
from typing import Any, Dict, Optional, Sequence
import urllib.error
import urllib.request

DEFAULT_ASCII_CHARS_PER_TOKEN = 3.3

# CJK Unified Ideographs, Hiragana/Katakana, Hangul, CJK symbols, full-width forms.
_WIDE_RE = re.compile(
    "[\u1100-\u11ff\u2e80-\u9fff\ua960-\ua97f\uac00-\ud7ff\uf900-\ufaff\ufe30-\ufe4f\uff00-\uffef]"
)

MESSAGE_OVERHEAD_TOKENS = 6
PRIMING_OVERHEAD_TOKENS = 3
TOOL_CALL_OVERHEAD_TOKENS = 8


def heuristic_tokens(text: str, ascii_chars_per_token: float = DEFAULT_ASCII_CHARS_PER_TOKEN) -> int:
    """Conservative token estimate for mixed-script text."""
    if not text:
        return 0
    cpt = max(float(ascii_chars_per_token), 1.0)
    if text.isascii():
        return max(1, math.ceil(len(text) / cpt))
    wide = len(_WIDE_RE.findall(text))
    non_ascii = sum(1 for ch in text if ord(ch) > 127)
    other = max(0, non_ascii - wide)
    ascii_n = len(text) - non_ascii
    return max(1, math.ceil(ascii_n / cpt + other / 1.6 + wide * 1.25))


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(item.get("text", ""))
            for item in content
            if isinstance(item, dict) and item.get("type") == "text"
        )
    return ""


def _tool_call_parts(msg: Dict[str, Any]) -> Sequence[str]:
    parts = []
    tcalls = msg.get("tool_calls")
    if isinstance(tcalls, list):
        for tc in tcalls:
            if isinstance(tc, dict):
                fn = tc.get("function") or {}
                parts.append(str(fn.get("name") or ""))
                parts.append(str(fn.get("arguments") or ""))
    return parts


def estimate_messages_tokens(
    messages: Sequence[Dict[str, Any]],
    ascii_chars_per_token: float = DEFAULT_ASCII_CHARS_PER_TOKEN,
) -> int:
    total = PRIMING_OVERHEAD_TOKENS
    for m in messages:
        total += MESSAGE_OVERHEAD_TOKENS
        total += heuristic_tokens(_content_text(m.get("content", "")), ascii_chars_per_token)
        parts = _tool_call_parts(m)
        for i in range(0, len(parts), 2):
            total += TOOL_CALL_OVERHEAD_TOKENS
            total += heuristic_tokens(parts[i], ascii_chars_per_token)
            total += heuristic_tokens(parts[i + 1], ascii_chars_per_token)
    return total


def estimate_json_tokens(obj: Any, ascii_chars_per_token: float = DEFAULT_ASCII_CHARS_PER_TOKEN) -> int:
    if not obj:
        return 0
    try:
        serialized = json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
    except Exception:
        serialized = str(obj)
    return heuristic_tokens(serialized, ascii_chars_per_token)


class TokenCounter:
    """Heuristic token estimates with optional exact counts from a backend `/tokenize` endpoint."""

    def __init__(
        self,
        ascii_chars_per_token: float = DEFAULT_ASCII_CHARS_PER_TOKEN,
        tokenize_base_url: Optional[str] = None,
        timeout: float = 5.0,
        max_exact_chars: int = 800_000,
    ):
        self.ascii_chars_per_token = float(ascii_chars_per_token)
        self.tokenize_base_url = tokenize_base_url.rstrip("/") if tokenize_base_url else None
        self.timeout = float(timeout)
        self.max_exact_chars = int(max_exact_chars)
        self._format: Optional[str] = None  # "llama" | "vllm" | "unsupported"
        self._lock = threading.Lock()
        self.exact_calls = 0

    # ---------- heuristic ----------
    def estimate(self, text: str) -> int:
        return heuristic_tokens(text, self.ascii_chars_per_token)

    def estimate_messages(self, messages: Sequence[Dict[str, Any]]) -> int:
        return estimate_messages_tokens(messages, self.ascii_chars_per_token)

    def estimate_json(self, obj: Any) -> int:
        return estimate_json_tokens(obj, self.ascii_chars_per_token)

    # ---------- exact ----------
    @property
    def has_exact(self) -> bool:
        return self.tokenize_base_url is not None and self._format != "unsupported"

    def _post(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        req = urllib.request.Request(
            f"{self.tokenize_base_url}/tokenize",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data if isinstance(data, dict) else {}

    @staticmethod
    def _parse_count(data: Dict[str, Any]) -> Optional[int]:
        if isinstance(data.get("count"), int):
            return int(data["count"])
        toks = data.get("tokens")
        if isinstance(toks, list):
            return len(toks)
        return None

    def exact(self, text: str, model: Optional[str] = None) -> Optional[int]:
        """Exact backend token count, or None when unavailable."""
        if not self.has_exact or len(text) > self.max_exact_chars:
            return None
        if not text:
            return 0
        attempts = []
        fmt = self._format
        if fmt in (None, "llama"):
            attempts.append(("llama", {"content": text, "add_special": False}))
        if fmt in (None, "vllm"):
            body: Dict[str, Any] = {"prompt": text, "add_special_tokens": False}
            if model:
                body["model"] = model
            attempts.append(("vllm", body))
        client_errors = 0
        for name, payload in attempts:
            try:
                count = self._parse_count(self._post(payload))
            except urllib.error.HTTPError as exc:
                if 400 <= exc.code < 500:
                    client_errors += 1
                continue
            except Exception:
                return None  # transient network error: fall back without disabling
            if count is not None:
                with self._lock:
                    self._format = name
                    self.exact_calls += 1
                return count
            client_errors += 1
        if client_errors == len(attempts) and fmt is None:
            with self._lock:
                self._format = "unsupported"
        return None

    def exact_messages(self, messages: Sequence[Dict[str, Any]], model: Optional[str] = None) -> Optional[int]:
        if not self.has_exact:
            return None
        pieces = []
        n_msgs = 0
        n_calls = 0
        for m in messages:
            n_msgs += 1
            pieces.append(_content_text(m.get("content", "")))
            parts = _tool_call_parts(m)
            n_calls += len(parts) // 2
            pieces.extend(parts)
        joined = "\n".join(p for p in pieces if p)
        count = self.exact(joined, model=model)
        if count is None:
            return None
        return count + PRIMING_OVERHEAD_TOKENS + MESSAGE_OVERHEAD_TOKENS * n_msgs + TOOL_CALL_OVERHEAD_TOKENS * n_calls

    def exact_json(self, obj: Any, model: Optional[str] = None) -> Optional[int]:
        if not obj:
            return 0
        try:
            serialized = json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
        except Exception:
            serialized = str(obj)
        return self.exact(serialized, model=model)
