# orbital-memory-proxy

**Throw huge documents and marathon chats at your local LLM without blowing up VRAM or waiting a minute for every reply.**

A zero-dependency, adaptive **Orbital Memory & Recall** proxy for any OpenAI-compatible LLM server (`llama.cpp`, `vLLM`, `SGLang`, `Strata`, `TensorFold`, `Ollama`, `LM Studio`, `TabbyAPI`, etc.).

> **Credit & Paper Attribution**
>
> All props to **Curtis Siemens** for the original paper that inspired this project:
> ***Fixed Memory, Long Context: Semantic Gravity Fields for Unmodified Language Models*** — **[arXiv:2612.17084](https://arxiv.org/abs/2612.17084)** (Dec 2026).
>
> This repository implements an independent, zero-GPU **Tier-2 Orbital Memory & Recall** layer (§3.3–§3.5 of the paper) as a drop-in OpenAI-compatible HTTP/SSE proxy — motivated by our clean-room ablation showing that plain-text Tier-2 Orbital Recall matched or outperformed KV-cache rehydration while requiring zero engine modifications and freeing gigabytes of GPU KV-cache VRAM.

---

## What This Does (In Plain Terms)

If you run local models on an **8 GB, 12 GB, or 16 GB GPU**, turning up the context window to `64K–128K`:
- Eats **1.5–4+ GB of VRAM** just for KV cache (forcing a smaller quant or spilling layers onto slow system RAM).
- Makes **time-to-first-token crawl** whenever you paste a big log file, codebase, or long chat history.

`orbital-memory-proxy` sits quietly between your chat/coding app and whatever local server you already run — **pure Python stdlib, zero pip installs, zero embedding model, zero VRAM**:

- **Gets out of the way on normal chats:** While your conversation fits comfortably inside your model's native window, it passes everything straight through untouched so your server's KV prefix cache stays warm and fast.
- **Handles giant pastes & marathon sessions on disk:** When you paste a huge file or a chat approaches your backend's context limit, it indexes the important facts, code, configs, and details into a tiny local SQLite database on CPU (in milliseconds) and sends only the relevant snippets + recent turns to the GPU.
- **Tracks what changed over time:** If a price, config setting, password, or variable changes 30 turns later, it marks the old record as `SUPERSEDED` and highlights the `UPDATED` value — while still letting you ask what the *original* value was.
- **Protects small-context backends (including coding agents):** Checks your server's real context limit, accounts for `tools` JSON schemas and output reserve, never splits `tool_call` / `tool` message pairs, and prevents oversized turns from crashing a smaller `16K` local engine.
- **Lets you reclaim VRAM for bigger/faster models:** Because the proxy handles huge history on disk, you can shrink your backend `--ctx` from `128K` down to `16K–32K` and put those freed gigabytes toward keeping more layers/experts on your GPU or running a higher quant.
- **Drop-in A/B toggle:** Use `orbital/<model>` for adaptive Orbital Memory or `direct/<model>` for raw pass-through whenever you want to compare (or for holistic whole-document tasks like critiquing a novel's writing style).

---

## Why an Engine-Agnostic Proxy? (The SGF Ablation Finding)

In our clean-room 5-arm PyTorch ablation of [arXiv:2612.17084](https://arxiv.org/abs/2612.17084) on `google/gemma-4-E2B-it` (NVIDIA GeForce RTX 3060 12 GB, RULER 8-task suite + multi-turn fact updates), we isolated Tier-1 (fixed-memory pre-RoPE gist field) from Tier-2 (disk-backed Orbital Memory) and compared KV-cache rehydration (`sgf_full`) against injecting the exact same recalled records as plain prompt text (`sgf_prompt_recall`):

| Arm | 4K | 16K | 32K | 64K | 128K | 256K* | Resident KV (128K) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `full_kv` (standard KV cache) | 75.0% | 75.0% | 78.1% | 78.1% | 78.1% | OOM / >128K | 849.9 MB |
| `streaming` (equal-memory window) | 6.2% | 0.0% | 0.0% | 0.0% | 0.0% | — | 12.1 MB |
| `sgf_field_only` (Tier-1 field only) | 0.0% | 0.0% | 0.0% | 12.5% | 0.0% | 0.0% | 10.4 MB |
| `sgf_full` (Tier-1 + Tier-2 KV rehydration) | 81.2% | 78.1% | 78.1% | 65.6% | 78.1% | 65.6% | 11.7 MB |
| **`sgf_prompt_recall` (Tier-2 prompt text)** | **90.6%** | **78.1%** | **90.6%** | **90.6%** | **90.6%** | **90.6%** | **11.0 MB** |

*\*256K exceeds Gemma 4 E2B's 128K trained context length.*

**Takeaway:** Tier-2 Orbital Memory did virtually all of the exact recall work — and injecting recalled records directly into the prompt beat KV rehydration (`90.6%` vs `65.6%` at 256K), works with **any** unmodified inference engine, and lets VRAM-constrained GPUs shrink their backend `--ctx` (e.g. `128K → 16K–32K`) to keep more layers/experts resident in VRAM.

---

## Live Proxy Results (Targeted Lookup Benchmarks, Qwen4-35B-A3B on RTX 3060 12 GB)

Head-to-head comparison via `benchmarks/bench_orbital_vs_direct.py` (Direct pass-through vs. Orbital Memory). **Scope note:** These benchmarks measure **targeted factual, multi-hop, word-frequency, and code/log lookup** inside bulky inputs — they do **not** claim equivalence to native full-context attention on tasks requiring holistic whole-document comprehension, literary critique, or global synthesis.

| Workload | Accuracy (Direct / Orbital) | Direct Wall Time | Orbital Wall Time | Tokens Sent (Direct → Orbital) | Notes |
|---|---:|---:|---:|---:|---|
| Long-Doc 16K (6 tasks) | 100% / 100% | 6.34 s | **1.00 s** (6.3×) | 14,322 → 1,213 | ~44 ms proxy CPU |
| Long-Doc 32K (6 tasks) | 100% / 100% | 12.04 s | **1.11 s** (10.8×) | 28,547 → 1,209 | ~72 ms proxy CPU |
| Long-Doc 64K (6 tasks) | 100% / 100% | 23.70 s | **1.31 s** (18.1×) | 57,108 → 1,193 | ~127 ms proxy CPU |
| Long-Doc 128K (6 tasks) | 100% / 100% | 47.89 s | **1.72 s** (27.8×) | 114,243 → 1,212 | ~243 ms proxy CPU, ~4 KB SQLite |
| Code & Incident Logs (21K) | 100% / 100% | 0.63 s | **0.44 s** (1.4×) | 21,395 → 2,223 | Multi-file YAML/Py/logs + hotfix retirement |
| Short Multi-Turn (5K, 8 queries) | 100% / 100% | **0.62 s** | 0.88 s *(always-on)* | 5,117 → 784 | **Direct won** via warm KV prefix cache (5,114/5,118 cached) |

That last row motivated **adaptive native-context gating** in this release: multi-turn chats comfortably inside the backend's native KV window pass through **100% verbatim** so upstream KV prefix caching stays warm, while oversized single documents and long sessions approaching the backend context limit engage Orbital Memory automatically.

---

## Features

- **Zero dependencies:** Pure Python 3.10+ standard library + SQLite WAL (`PRAGMA journal_mode=WAL`).
- **Online statistical surprisal write gate:** Zero GPU prefill required; filters boilerplate in $O(1)$ while indexing high-information-content statements, variable assignments, config key/value lines, and code declarations.
- **Supersession & retirement tracking:** Automatically links updated variables, overridden config keys, and state-change statements (`UPDATED` / `SUPERSEDED`) without falsely retiring additive multi-value facts.
- **Morphological & multi-hop recall:** BM25+IDF exact postings, discounted lightweight English stem fallback for morphological variants, multi-hop entity/variable link expansion (§3.4), and optional whole-corpus word-frequency summary (§3.5).
- **Adaptive native-context gating:** Preserves upstream KV prefix caching on short/medium conversations; only compresses when a pasted document exceeds `--single-doc-trigger-tokens` or a session approaches `--adaptive-ratio` of the backend's effective input budget.
- **Hard backend token-budget enforcement:** Accounts for `tools` JSON schemas and `max_tokens` output reserve, progressively evicting older intact `assistant(tool_calls)` + `tool` groups so prompts never overflow smaller backend context windows (e.g., 16K).
- **Honest `/v1/models` reporting:** Auto-detects upstream context windows (via `/v1/models` metadata or `llama-server` `/props`) and reports the real native `context_window` alongside `"orbital_memory": true`.
- **Full SSE streaming & A/B bypass:** Stream chunks line-by-line with zero buffering delay, and bypass anytime with `direct/<model>` or `X-Orbital-Mode: off`.
- **Session isolation & fail-closed admin auth:** Full-content document/session hashing, turn-prefix fingerprint checks (prevents cross-chat collisions on identical greetings or edited/branched chats), per-caller auth namespacing, fail-closed `/v1/orbital/*` admin routes (`--admin-token`), optional `--api-key`, and no wildcard CORS on admin endpoints.

---

## Quickstart

Requires **Python 3.10+** (no third-party packages required):

```bash
# Run directly against llama-server / vLLM / Ollama / Strata / etc.
python3 -m orbital_memory \
  --upstream http://127.0.0.1:8080 \
  --port 18094 \
  --data-dir ./.orbital-memory-data
```

Or install in editable mode:

```bash
pip install -e .
orbital-memory-proxy --upstream llama=http://127.0.0.1:8080 --port 18094
```

### Security & Shared-Host Configuration

- **Admin routes fail closed by default:** `/v1/orbital/sessions`, `/v1/orbital/inspect`, and `/v1/orbital/reset` return `403` unless `--admin-token` / `ORBITAL_ADMIN_TOKEN` is set (or `--allow-unauthenticated-admin` is explicitly passed on a loopback host). Admin routes never emit CORS headers.
- **Session isolation:** Implicit sessions hash full system + early conversation turns and verify turn-prefix fingerprints on every request — unrelated chats with identical greetings (`"hi"`) or edited/branched chats automatically isolate into separate SQLite stores rather than bleeding memory. Single-document ephemeral stores hash the full document content.
- **Multi-caller auth & namespacing:** Pass `--api-key key1,key2` (`ORBITAL_API_KEY`) to require Bearer / `X-API-Key` auth on `/v1/chat/completions` and `/v1/models`. Each distinct key (or incoming `Authorization` / `X-Orbital-Namespace` header) gets its own cryptographic session namespace, isolating even identical explicit `X-Orbital-Session` names across callers.

```bash
orbital-memory-proxy \
  --upstream primary=http://127.0.0.1:8080 \
  --admin-token "$ORBITAL_ADMIN_TOKEN" \
  --api-key "$ORBITAL_API_KEY" \
  --backend-context 16384 \
  --output-reserve 1024 \
  --adaptive-ratio 0.65 \
  --single-doc-trigger-tokens 4096
```

All flags also have `ORBITAL_*` environment equivalents (`ORBITAL_HOST`, `ORBITAL_PORT`, `ORBITAL_UPSTREAM`, `ORBITAL_UPSTREAMS`, `ORBITAL_DATA_DIR`, `ORBITAL_BACKEND_CONTEXT`, `ORBITAL_FALLBACK_CONTEXT`, `ORBITAL_OUTPUT_RESERVE`, `ORBITAL_ADAPTIVE_RATIO`, `ORBITAL_SINGLE_DOC_TRIGGER_TOKENS`, `ORBITAL_MAX_RECALL`, `ORBITAL_MAX_RECALL_CHARS`, `ORBITAL_KEEP_RECENT`, `ORBITAL_PREFER_SUFFIX`, `ORBITAL_ADMIN_TOKEN`, `ORBITAL_ALLOW_UNAUTH_ADMIN`, `ORBITAL_API_KEY`, `ORBITAL_CORS_ORIGIN`).

---

## API & Controls

Point any OpenAI-compatible client at `http://127.0.0.1:18094/v1`:

| Model ID or Header | Behavior |
|---|---|
| `<model>` or `orbital/<model>` | Adaptive Orbital Memory (verbatim within native budget; compresses oversized docs / long sessions) |
| `direct/<model>` or `X-Orbital-Mode: off` | Raw transparent pass-through (ideal for A/B testing) |
| `X-Orbital-Mode: force` | Always engage Orbital Memory regardless of prompt length |
| `X-Orbital-Session: <id>` | Pin an explicit persistent SQLite session ID |
| `X-Orbital-Backend-Context: <tokens>` | Per-request backend native context window override |
| `X-Orbital-Max-Recall: <n>` | Override max recalled records for this request |

Inline JSON overrides are also supported via `"orbital": {"mode": "force", "session_id": "...", "backend_context": 16384, "max_recall": 12}` (stripped before forwarding upstream).

### Inspection & Telemetry Endpoints

- `GET /health` — Upstream reachability and discovered model count
- `GET /status` — Live compression telemetry and config (includes full `sessions` list only when authenticated with `X-Orbital-Admin-Token`)
- `GET /v1/models` — Discovered models (`<id>`, `orbital/<id>`, `direct/<id>`) with honest native `context_window`
- `GET /v1/orbital/sessions` *(admin token required)* — List SQLite sessions and disk/RAM footprint
- `GET /v1/orbital/inspect?session=<id>&q=<query>` *(admin token required)* — Inspect stored records or dry-run retrieval
- `POST /v1/orbital/reset` *(admin token required)* — Clear a session (`{"session": "<id>"}`) or all sessions (`{"all": true}`)

Every `/v1/chat/completions` response includes diagnostic headers (`X-Orbital-Active`, `X-Orbital-Reason`, `X-Orbital-Compression`, `X-Orbital-Est-Orig-Tokens`, `X-Orbital-Est-Sent-Tokens`, `X-Orbital-Backend-Context`, `X-Orbital-Budget-Enforced`, `X-Orbital-Proxy-Ms`, `X-Orbital-Recalled`).

---

## Running Tests & Benchmarks

```bash
# Unit + adaptive budget + live HTTP/SSE proxy integration tests
pytest -v

# Head-to-head benchmark against a running proxy + backend
python3 benchmarks/bench_orbital_vs_direct.py \
  --proxy-url http://127.0.0.1:18094 \
  --model your-model-id \
  --lengths 16K,32K,64K,128K
```

---

## Honest Limitations

- **Lexical + morphological retrieval (no dense embeddings):** Because the proxy runs zero-GPU with stdlib-only BM25+IDF and lightweight English stemming, queries with *zero* lexical/stem overlap against stored statements (pure conceptual paraphrases or cross-lingual queries) can miss relevant records.
- **Best fit vs. poor fit:** Orbital excels at bulky reference docs, logs, configs, codebases, needle/multi-hop lookups, and long agentic sessions on VRAM-limited GPUs. For tasks that genuinely require reading *every* sentence holistically (e.g., literary critique or full-document style rewriting), use `direct/<model>` on a native long-context backend.
- **Heuristic token estimation:** Token budgets use a conservative character-to-token ratio (`3.5 chars/tok`) rather than loading model-specific tokenizers. On unusually dense non-ASCII or pathological punctuation inputs, set `--output-reserve` slightly higher or pass `--backend-context` conservatively.

---

## License

MIT — see [LICENSE](LICENSE).
