# orbital-memory-proxy

**Throw huge documents and marathon chats at your local LLM without blowing up VRAM or waiting a minute for every reply.**

A zero-dependency, adaptive **Orbital Memory & Recall** proxy for any OpenAI-compatible LLM server (`llama.cpp`, `vLLM`, `SGLang`, `Strata`, `TensorFold`, `Ollama`, `LM Studio`, `TabbyAPI`, etc.).

> **Credit & Paper Attribution**
>
> All props to **Curtis Siemens** for the original paper that inspired this project:
> ***Fixed Memory, Long Context: Semantic Gravity Fields for Unmodified Language Models*** — **[arXiv:2612.17084](https://arxiv.org/abs/2612.17084)** (Dec 2026).
>
> This repository implements an independent, zero-GPU **Tier-2 Orbital Memory & Recall** layer (§3.3–§3.5 of the paper) as a drop-in OpenAI-compatible HTTP/SSE proxy — usable completely standalone with zero dependencies, or paired with any local `/v1/embeddings` server for semantic paraphrase recall.

---

## What This Does (In Plain Terms)

If you run local models on an **8 GB, 12 GB, or 16 GB GPU**, turning up the context window to `64K–128K`:
- Eats **1.5–4+ GB of VRAM** just for KV cache (forcing a smaller quant or spilling layers onto slow system RAM).
- Makes **time-to-first-token crawl** whenever you paste a big log file, codebase, or long chat history.

`orbital-memory-proxy` sits quietly between your chat/coding app and whatever local server you already run — **pure Python stdlib, zero pip installs, zero GPU memory required**:

- **Gets out of the way on normal chats:** While your conversation fits comfortably inside your model's native window, it passes everything straight through untouched so your server's KV prefix cache stays warm and fast.
- **Handles giant pastes & marathon sessions on disk:** When you paste a huge file (whether your question is at the **top** or the **bottom**) or a chat approaches your backend's context limit, it indexes statements into a private (`0700`) local SQLite database and sends only the relevant snippets + recent turns to the GPU.
- **Tracks what changed over time:** If a price, config setting, password, or variable changes 30 turns later, it marks the old record as `SUPERSEDED` and highlights the `UPDATED` value — while still letting you ask what the *original* value was.
- **Protects small-context backends & coding agents:** Checks your server's real context window, uses exact backend `/tokenize` counts when available (with a CJK-safe heuristic fallback), accounts for `tools` JSON schemas and `max_tokens` output reserve, never splits `tool_call`/`tool` pairs, and isolates recalled tool outputs inside an explicit `[UNTRUSTED TOOL DATA]` fence (or excludes them via `--recall-exclude-roles tool`).
- **Optional semantic fallback for paraphrases:** Pure keyword/stem recall misses questions that share zero words with the document. Point `--embedding-url` at any small CPU embedding server (e.g., 35 MB `bge-small-en-v1.5` via `llama-server --embedding -ngl 0`) to add hybrid semantic recall without touching GPU VRAM.
- **Drop-in A/B toggle:** Use `orbital/<model>` for adaptive Orbital Memory or `direct/<model>` for raw pass-through whenever you want full native context.

---

## Benchmarks (Current Code — Held-Out Realistic Retrieval at 64K Tokens)

Evaluated with [`benchmarks/bench_retrieval.py`](benchmarks/bench_retrieval.py) on the **held-out `test` split** ([`benchmarks/needles.py`](benchmarks/needles.py): 24 facts written before measurement, never used for tuning) embedded across **non-repetitive ~64K-token (~229 KB) real documents** (Python standard-library source code and Project Gutenberg novels), 3 random seeds × 24 facts = **72 trials per cell (432 trials total)** at a matched `2,600`-character recall budget.

Measured content-word overlap between statement and question: **Exact = 4.21 shared terms**, **Partial = 1.96**, **Paraphrase = 0.00 (100% zero overlap)**.

### Python Standard-Library Source Code (64K tokens, `question_last`, 95% Wilson CI)

| System | Exact (n=72) | Partial (n=72) | Paraphrase (n=72) | Overall (n=216) | Cold / Warm Latency | Compression |
|---|---:|---:|---:|---:|---:|---:|
| `truncate` *(head+tail only)* | 0.0% [0.0, 5.1] | 0.0% [0.0, 5.1] | 0.0% [0.0, 5.1] | 0.0% | 0.1 / 0.0 ms | 187.5× |
| `bm25_chunks` *(plain BM25 baseline)* | 100.0% [94.9, 100] | 97.2% [90.4, 99.2] | 0.0% [0.0, 5.1] | 65.7% | 13.5 / 0.2 ms | 106.5× |
| `orbital_sparse` *(default, stdlib only)* | 100.0% [94.9, 100] | 98.6% [92.5, 99.8] | 0.0% [0.0, 5.1] | 66.2% | 95.2 / 1.1 ms | 111.6× |
| **`orbital_hybrid`** *(`bge-small-en-v1.5` CPU)* | **100.0%** [94.9, 100] | **100.0%** [94.9, 100] | **72.2%** [61.0, 81.2] | **90.7%** | 5,502 / 15.3 ms | 78.4× |

### Project Gutenberg Prose (64K tokens, `question_last`, 95% Wilson CI)

| System | Exact (n=72) | Partial (n=72) | Paraphrase (n=72) | Overall (n=216) | Cold / Warm Latency | Compression |
|---|---:|---:|---:|---:|---:|---:|
| `truncate` *(head+tail only)* | 0.0% [0.0, 5.1] | 0.0% [0.0, 5.1] | 0.0% [0.0, 5.1] | 0.0% | 0.1 / 0.1 ms | 180.8× |
| `bm25_chunks` *(plain BM25 baseline)* | 100.0% [94.9, 100] | 98.6% [92.5, 99.8] | 1.4% [0.2, 7.5] | 66.7% | 16.7 / 0.2 ms | 78.7× |
| `orbital_sparse` *(default, stdlib only)* | 100.0% [94.9, 100] | 90.3% [81.3, 95.2] | 1.4% [0.2, 7.5] | 63.9% | 136.2 / 12.1 ms | 92.0× |
| **`orbital_hybrid`** *(`bge-small-en-v1.5` CPU)* | **100.0%** [94.9, 100] | **97.2%** [90.4, 99.2] | **48.6%** [37.4, 59.9] | **81.9%** | 5,242 / 23.6 ms | 69.9× |

### Question-First Layout Check (64K tokens, 1 seed, n=24 per cell)

Placing the question *before* the 64K document performs comparably: on code, `orbital_sparse` scored **100% / 100% / 0.0%** and `orbital_hybrid` scored **100% / 100% / 66.7%** (`88.9%` overall); on prose, `orbital_sparse` scored **100% / 95.8% / 4.2%** and `orbital_hybrid` scored **100% / 100% / 66.7%** (`88.9%` overall).

**What these numbers honestly show:**
1. **Plain BM25 chunk retrieval (`bm25_chunks`) is already strong on lexical lookups** — even slightly ahead of `orbital_sparse` on partial-overlap prose (`98.6%` vs `90.3%`) because statement-level surprisal gating is stricter than storing every 560-char chunk. Where Orbital adds value over bare BM25 is persistent multi-turn sessions, supersession/retirement tracking (`UPDATED`/`SUPERSEDED`), multi-hop entity/variable chains, adaptive KV-cache preservation, and backend context budgeting with tool-call safety.
2. **Zero-overlap paraphrases require embeddings.** Both `bm25_chunks` and `orbital_sparse` score ~0–1% when a question shares zero content words with the document. Attaching a 35 MB CPU embedding server (`--embedding-url`) lifts paraphrase recall to **72.2%** on code and **48.6%** on literary prose at the cost of ~5.2–5.5 s cold CPU indexing per 64K doc (~15–24 ms on subsequent queries).

---

## Earlier Prototype Reference Measurements (Historical Context)

> **Important caveats on the two historical tables below:**
> - **Not re-measured on v0.2:** Both tables come from our earlier exploratory prototypes prior to the v0.2 adaptive rewrite and security refactor.
> - **Small sample sizes & synthetic filler:** The Gemma ablation used **8 tasks per length** (1 task = 12.5 percentage points, so a 25-point gap is ~2 tasks). The Qwen4 latency table used **6 tasks per length, 1 run each**, with repetitive 12-sentence synthetic filler where deduplication strips most noise (`benchmarks/bench_orbital_vs_direct.py`). They illustrate why we built a proxy and added adaptive gating — **not** parity with native full-context attention for whole-document comprehension.

<details>
<summary><b>1. Exploratory SGF Ablation on Gemma 4 E2B (8 RULER tasks/length, RTX 3060 12 GB)</b></summary>

Clean-room 5-arm PyTorch ablation of [arXiv:2612.17084](https://arxiv.org/abs/2612.17084) isolating Tier-1 (fixed-memory pre-RoPE gist field) from Tier-2 (Orbital Memory) and comparing KV rehydration (`sgf_full`) against plain prompt text injection (`sgf_prompt_recall`):

| Arm | 4K | 16K | 32K | 64K | 128K | 256K* | Resident KV (128K) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `full_kv` (standard KV cache) | 75.0% | 75.0% | 78.1% | 78.1% | 78.1% | >128K | 849.9 MB |
| `streaming` (equal-memory window) | 6.2% | 0.0% | 0.0% | 0.0% | 0.0% | — | 12.1 MB |
| `sgf_field_only` (Tier-1 field only) | 0.0% | 0.0% | 0.0% | 12.5% | 0.0% | 0.0% | 10.4 MB |
| `sgf_full` (Tier-1 + Tier-2 KV rehydration) | 81.2% | 78.1% | 78.1% | 65.6% | 78.1% | 65.6% | 11.7 MB |
| `sgf_prompt_recall` (Tier-2 prompt text) | 90.6% | 78.1% | 90.6% | 90.6% | 90.6% | 90.6% | 11.0 MB |

*\*256K exceeds Gemma 4 E2B's 128K trained context length. With 8 tasks per length, small score differences (~1–2 tasks) are within noise.*

</details>

<details>
<summary><b>2. Earlier v0.1 Live Latency Check on Qwen4-35B-A3B (synthetic lookup fixtures, 1 run/task, RTX 3060 12 GB)</b></summary>

| Workload | Accuracy (Direct / Orbital) | Direct Wall Time | Orbital Wall Time | Tokens Sent (Direct → Orbital) | Notes |
|---|---:|---:|---:|---:|---|
| Synthetic Long-Doc 16K (6 tasks) | 100% / 100% | 6.34 s | 1.00 s | 14,322 → 1,213 | Repetitive filler |
| Synthetic Long-Doc 32K (6 tasks) | 100% / 100% | 12.04 s | 1.11 s | 28,547 → 1,209 | Repetitive filler |
| Synthetic Long-Doc 64K (6 tasks) | 100% / 100% | 23.70 s | 1.31 s | 57,108 → 1,193 | Repetitive filler |
| Synthetic Long-Doc 128K (6 tasks) | 100% / 100% | 47.89 s | 1.72 s | 114,243 → 1,212 | Repetitive filler; lookup only |
| Code & Incident Bundle (21K, 5 q) | 100% / 100% | 0.63 s | 0.44 s | 21,395 → 2,223 | Multi-file YAML/Py/logs |
| Short Multi-Turn (5K, 8 q) | 100% / 100% | **0.62 s** | 0.88 s *(always-on)* | 5,117 → 784 | **Direct won** via warm KV prefix cache — motivated v0.2 adaptive passthrough |

</details>

---

## How This Compares to Related Tools

| Tool | Approach | Dependencies / Overhead | Best Fit |
|---|---|---|---|
| **`orbital-memory-proxy`** | Transparent OpenAI HTTP proxy; adaptive native-KV passthrough + SQLite BM25/surprisal/retirement + optional local `/v1/embeddings` | **Zero pip deps** (Python stdlib + SQLite); optional local embedding server | Drop-in long-doc & long-session VRAM relief in front of any local OpenAI server |
| **[LLMLingua](https://github.com/microsoft/LLMLingua)** | Token/prompt pruning using a small perplexity scorer model (GPT-2 / Llama) | PyTorch + Transformers + scorer model in RAM/VRAM | Compressing dense instructions/prompts where lexical pruning preserves meaning |
| **[Letta (MemGPT)](https://github.com/letta-ai/letta)** | Full stateful agent framework with model-driven memory editing tools | Full Python server + database + agent loop | Applications built around Letta's agent runtime where the LLM manages its own memory blocks |
| **[mem0](https://github.com/mem0ai/mem0)** | Cross-session semantic memory layer using LLM extraction + vector/graph DBs | Vector store + LLM extraction calls on every turn | Cross-session user personalization across many separate conversations |

---

## Quickstart

Requires **Python 3.10+** (zero third-party dependencies):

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

### Enabling Optional CPU Semantic Fallback (Recommended for Paraphrases)

Run any small OpenAI-compatible embedding server on CPU (zero GPU VRAM), e.g., `llama-server` with `bge-small-en-v1.5-q8_0.gguf` (~35 MB):

```bash
llama-server -m bge-small-en-v1.5-q8_0.gguf --embedding --pooling cls -ngl 0 --port 18190

orbital-memory-proxy \
  --upstream http://127.0.0.1:8080 \
  --embedding-url http://127.0.0.1:18190 \
  --embedding-model bge-small-en-v1.5
```

### Security, Privacy & Shared-Host Options

- **Private storage & automatic cleanup:** Session databases are stored in a `0700` directory with automatic TTL expiry (`--session-ttl-hours`, default `24`) and a total disk cap (`--max-disk-mb`, default `256`). **Privacy note:** stored records are plaintext SQLite files on disk; keep `--data-dir` on an encrypted volume if processing sensitive data, or set `--session-ttl-hours` short.
- **Admin routes fail closed by default:** `/v1/orbital/sessions`, `/v1/orbital/inspect` (returns `404` for nonexistent sessions without creating empty DBs), and `/v1/orbital/reset` return `403` unless `--admin-token` / `ORBITAL_ADMIN_TOKEN` is set (or `--allow-unauthenticated-admin` is passed on loopback only). Admin routes never emit CORS headers.
- **Session & branch isolation:** System prompts strip volatile timestamps/UUIDs before hashing so dynamic agent prompts don't churn new DBs; turn-prefix fingerprinting isolates edited/branched chats automatically; distinct `--api-key` keys (or incoming `Authorization` / `X-Orbital-Namespace` headers) namespace sessions per caller.
- **Prompt-injection controls:** Recalled entries are tagged with their role provenance, embedded recall delimiters are escaped, tool-sourced records are segregated inside `[UNTRUSTED TOOL DATA]` blocks, and `--recall-exclude-roles tool` disables tool-output recall completely.
- **HTTP resource bounds:** `--max-request-bytes` (default `16 MiB`, returns `413`) and `--request-timeout` (default `30 s`, returns `408`) protect against oversized or stalled requests.

```bash
orbital-memory-proxy \
  --upstream primary=http://127.0.0.1:8080 \
  --admin-token "$ORBITAL_ADMIN_TOKEN" \
  --api-key "$ORBITAL_API_KEY" \
  --recall-exclude-roles tool \
  --session-ttl-hours 24 \
  --max-disk-mb 256 \
  --max-request-bytes 16777216 \
  --backend-context 16384
```

All flags also have `ORBITAL_*` environment equivalents (`ORBITAL_HOST`, `ORBITAL_PORT`, `ORBITAL_UPSTREAM`, `ORBITAL_UPSTREAMS`, `ORBITAL_DATA_DIR`, `ORBITAL_BACKEND_CONTEXT`, `ORBITAL_FALLBACK_CONTEXT`, `ORBITAL_OUTPUT_RESERVE`, `ORBITAL_ADAPTIVE_RATIO`, `ORBITAL_SINGLE_DOC_TRIGGER_TOKENS`, `ORBITAL_MAX_RECALL`, `ORBITAL_MAX_RECALL_CHARS`, `ORBITAL_KEEP_RECENT`, `ORBITAL_RECALL_EXCLUDE_ROLES`, `ORBITAL_SESSION_TTL_HOURS`, `ORBITAL_MAX_DISK_MB`, `ORBITAL_MAX_REQUEST_BYTES`, `ORBITAL_REQUEST_TIMEOUT`, `ORBITAL_USE_BACKEND_TOKENIZER`, `ORBITAL_EMBEDDING_URL`, `ORBITAL_EMBEDDING_MODEL`, `ORBITAL_EMBEDDING_API_KEY`, `ORBITAL_DENSE_MIN_SCORE`, `ORBITAL_DENSE_TOP_K`, `ORBITAL_PREFER_SUFFIX`, `ORBITAL_ADMIN_TOKEN`, `ORBITAL_ALLOW_UNAUTH_ADMIN`, `ORBITAL_API_KEY`, `ORBITAL_CORS_ORIGIN`).

---

## API & Controls

Point any OpenAI-compatible client at `http://127.0.0.1:18094/v1`:

| Model ID or Header | Behavior |
|---|---|
| `<model>` or `orbital/<model>` | Adaptive Orbital Memory (verbatim within native budget; compresses oversized docs / long sessions) |
| `direct/<model>` or `X-Orbital-Mode: off` | Raw transparent pass-through (ideal for A/B testing or whole-document synthesis) |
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
- `GET /v1/orbital/inspect?session=<id>&q=<query>` *(admin token required; 404 if absent)* — Inspect stored records or dry-run retrieval
- `POST /v1/orbital/reset` *(admin token required)* — Clear a session (`{"session": "<id>"}`) or all sessions (`{"all": true}`)

Every `/v1/chat/completions` response includes diagnostic headers (`X-Orbital-Active`, `X-Orbital-Reason`, `X-Orbital-Compression`, `X-Orbital-Est-Orig-Tokens`, `X-Orbital-Est-Sent-Tokens`, `X-Orbital-Tokenizer`, `X-Orbital-Backend-Context`, `X-Orbital-Budget-Enforced`, `X-Orbital-Proxy-Ms`, `X-Orbital-Recalled`).

---

## Running Tests & Benchmarks

```bash
# Unit, concurrency, TTL/disk, prompt-injection, tokenizer, and live HTTP/SSE proxy tests
pytest -v

# Realistic held-out retrieval benchmark (Python stdlib + Project Gutenberg vs BM25 baseline)
PYTHONPATH=. python3 benchmarks/bench_retrieval.py \
  --split test --corpora code,prose --tokens 65536 --seeds 3 --fetch-prose \
  --embedding-url http://127.0.0.1:18190 --embedding-model bge-small-en-v1.5

# Synthetic end-to-end proxy vs direct latency benchmark
python3 benchmarks/bench_orbital_vs_direct.py \
  --proxy-url http://127.0.0.1:18094 --model your-model-id --admin-token "$ORBITAL_ADMIN_TOKEN"
```

---

## Honest Limitations

- **Retrieval != holistic whole-document comprehension:** Orbital excels at finding specific facts, code symbols, configs, log root causes, and tracking updates across long sessions. For tasks that genuinely require reading *every* sentence holistically (e.g., literary critique, whole-book summarization, global tone rewriting), use `direct/<model>` with full native context.
- **Sparse mode misses zero-overlap paraphrases:** Without `--embedding-url`, recall drops to ~0–1% when a query shares no content words or stems with the stored text (see held-out tables above). Even with a 35 MB CPU embedding model (`bge-small-en-v1.5`), zero-overlap paraphrase recall is **48.6–72.2%** (not 100%) and cold indexing adds ~5 seconds per 64K document on CPU.
- **Token counting without `/tokenize`:** When an upstream server does not expose `/tokenize` (e.g., some hosted gateways), budgeting relies on the script-aware character heuristic (`3.3` ASCII chars/tok, `1.25` tok/CJK char). Use a backend that exposes `/tokenize` (`llama-server`, `vLLM`) or leave extra `--output-reserve` headroom on dense non-English workloads.
- **Plaintext SQLite persistence:** Session databases are stored unencrypted in `--data-dir` until TTL expiry or disk-cap eviction.

---

## License

MIT — see [LICENSE](LICENSE).
