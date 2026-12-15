"""Optional dense retrieval through any OpenAI-compatible `/v1/embeddings` server.

Pure standard library: vectors are stored as float32 `array('f')` buffers and compared with
cosine similarity. Intended for small local embedding models (for example `bge-small-en-v1.5`
served by `llama-server --embedding`), which recover paraphrased questions that share no
words with the stored text.
"""
from __future__ import annotations

from array import array
import json
import math
import operator
from typing import List, Optional, Sequence
import urllib.error
import urllib.request


class EmbeddingError(RuntimeError):
    pass


def normalize(values: Sequence[float]) -> array:
    vec = array("f", (float(v) for v in values))
    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0:
        for i in range(len(vec)):
            vec[i] /= norm
    return vec


def dot(a: array, b: array) -> float:
    return sum(map(operator.mul, a, b))


def pack(vec: array) -> bytes:
    return vec.tobytes()


def unpack(blob: bytes) -> array:
    vec = array("f")
    vec.frombytes(blob)
    return vec


class EmbeddingClient:
    def __init__(
        self,
        base_url: str,
        model: str = "",
        api_key: Optional[str] = None,
        timeout: float = 120.0,
        batch_size: int = 32,
    ):
        base = base_url.rstrip("/")
        self.endpoint = f"{base}/embeddings" if base.endswith("/v1") else f"{base}/v1/embeddings"
        self.model = model
        self.api_key = api_key
        self.timeout = float(timeout)
        self.batch_size = max(1, int(batch_size))

    def embed(self, texts: Sequence[str]) -> List[array]:
        out: List[array] = []
        for start in range(0, len(texts), self.batch_size):
            batch = [t if t.strip() else " " for t in texts[start : start + self.batch_size]]
            payload = {"input": batch}
            if self.model:
                payload["model"] = self.model
            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            req = urllib.request.Request(
                self.endpoint,
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
            except (urllib.error.URLError, OSError, ValueError) as exc:
                raise EmbeddingError(f"embedding request failed: {exc}") from exc
            rows = data.get("data") if isinstance(data, dict) else None
            if not isinstance(rows, list) or len(rows) != len(batch):
                raise EmbeddingError("embedding response had an unexpected shape")
            rows = sorted(rows, key=lambda r: r.get("index", 0) if isinstance(r, dict) else 0)
            for row in rows:
                emb = row.get("embedding") if isinstance(row, dict) else None
                if not isinstance(emb, list) or not emb:
                    raise EmbeddingError("embedding response missing vectors")
                out.append(normalize(emb))
        return out
