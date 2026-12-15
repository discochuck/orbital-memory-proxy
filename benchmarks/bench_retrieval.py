#!/usr/bin/env python3
"""Realistic retrieval benchmark comparing Orbital Memory against matched-budget baselines.

Evaluates recall on non-repetitive real-world corpora (Python standard-library source
code and public-domain prose) using pre-registered needle facts (`benchmarks/needles.py`)
with three question styles:
  - exact:      reuses the stored statement's key words
  - partial:    shares only some words
  - paraphrase: written to share zero content words (actual overlap is measured and reported)

Systems compared at the exact same recall/output budget:
  - truncate:       head + tail framing only (no retrieval; verifies needles are in the middle)
  - bm25_chunks:    standard Okapi BM25 over fixed overlapping chunks (the obvious keyword baseline)
  - orbital_sparse: Orbital Memory default (pure Python stdlib, zero embeddings)
  - orbital_hybrid: Orbital Memory + optional `/v1/embeddings` semantic fallback (when --embedding-url is set)

Reports recall percentage, 95% Wilson confidence intervals, cold/warm latency, and
compression ratios across multiple random seeds.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import re
import sysconfig
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import urllib.request

from benchmarks.needles import DEV_FACTS, TEST_FACTS, Fact
from orbital_memory.dense import EmbeddingClient
from orbital_memory.sessions import OrbitalSessionManager
from orbital_memory.store import OrbitalConfig, _chunk_text_for_dense
from orbital_memory.text import STOPWORDS, extract_terms, split_long_document_message


# Public-domain Project Gutenberg texts (plain UTF-8) cached locally when --fetch-prose is used.
GUTENBERG_BOOKS = [
    ("pride_and_prejudice.txt", "https://www.gutenberg.org/cache/epub/1342/pg1342.txt"),
    ("frankenstein.txt", "https://www.gutenberg.org/cache/epub/84/pg84.txt"),
    ("moby_dick.txt", "https://www.gutenberg.org/cache/epub/2701/pg2701.txt"),
]


def wilson_ci_95(hits: int, total: int) -> Tuple[float, float]:
    """Return 95% Wilson score confidence interval as (low_pct, high_pct)."""
    if total <= 0:
        return 0.0, 0.0
    z = 1.959963984540054
    p = hits / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return round(max(0.0, center - half) * 100.0, 1), round(min(1.0, center + half) * 100.0, 1)


def measure_word_overlap(statement: str, question: str) -> int:
    s_terms = {t for t in extract_terms(statement) if t not in STOPWORDS}
    q_terms = {t for t in extract_terms(question) if t not in STOPWORDS}
    return len(s_terms & q_terms)


def load_code_corpus(seed: int, target_chars: int) -> str:
    """Build a realistic non-repetitive code haystack from the local Python standard library."""
    stdlib = Path(sysconfig.get_paths()["stdlib"])
    files = sorted(stdlib.glob("*.py"))
    rng = random.Random(seed)
    rng.shuffle(files)
    pieces: List[str] = []
    total = 0
    for f in files:
        try:
            txt = f.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if len(txt) < 500:
            continue
        pieces.append(f"# --- {f.name} ---\n{txt}")
        total += len(txt) + 32
        if total >= target_chars:
            break
    joined = "\n\n".join(pieces)
    return joined[:target_chars]


def _strip_gutenberg_boilerplate(text: str) -> str:
    start_m = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG.*?\*\*\*", text, re.I)
    end_m = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG", text, re.I)
    s = start_m.end() if start_m else 0
    e = end_m.start() if end_m else len(text)
    return text[s:e].strip()


def load_prose_corpus(
    seed: int,
    target_chars: int,
    cache_dir: Path,
    fetch_prose: bool = False,
) -> Tuple[str, str]:
    """Load public-domain prose (Project Gutenberg cached locally, or stdlib docstrings fallback)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    texts: List[str] = []
    for fname, url in GUTENBERG_BOOKS:
        p = cache_dir / fname
        if not p.exists() and fetch_prose:
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "orbital-memory-benchmark/0.2"})
                with urllib.request.urlopen(req, timeout=20) as r:
                    p.write_text(r.read().decode("utf-8", "replace"), encoding="utf-8")
            except Exception:
                continue
        if p.exists():
            cleaned = _strip_gutenberg_boilerplate(p.read_text(encoding="utf-8", errors="replace"))
            if len(cleaned) > 10_000:
                texts.append(cleaned)

    source_label = "gutenberg"
    if not texts:
        # Offline fallback: extract docstrings and comments from stdlib modules
        source_label = "stdlib_docstrings"
        stdlib = Path(sysconfig.get_paths()["stdlib"])
        doc_re = re.compile(r'"""(.*?)"""', re.S)
        for f in sorted(stdlib.glob("*.py")):
            try:
                raw = f.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for m in doc_re.finditer(raw):
                d = m.group(1).strip()
                if len(d) >= 120:
                    texts.append(d)

    rng = random.Random(seed)
    # Shuffle paragraphs across texts to avoid repeating the same slice across seeds
    paras: List[str] = []
    for t in texts:
        paras.extend([p.strip() for p in re.split(r"\n\s*\n", t) if len(p.strip()) >= 80])
    rng.shuffle(paras)
    out: List[str] = []
    total = 0
    for p in paras:
        out.append(p)
        total += len(p) + 2
        if total >= target_chars:
            break
    return "\n\n".join(out)[:target_chars], source_label


def insert_needles_into_haystack(haystack: str, facts: Sequence[Fact], seed: int) -> str:
    """Insert a batch of facts at spread-out interior depths (12%..88%) on line boundaries."""
    lines = haystack.splitlines()
    n = len(lines)
    rng = random.Random(seed + 777)
    k = len(facts)
    # Place each fact inside its own interior band so needles never fall in anchor/tail
    positions = []
    for i in range(k):
        lo = 0.12 + (0.76 * i) / max(k, 1)
        hi = 0.12 + (0.76 * (i + 0.85)) / max(k, 1)
        frac = rng.uniform(lo, hi)
        positions.append((max(15, min(n - 15, int(frac * n))), facts[i]["statement"]))
    for idx, stmt in sorted(positions, key=lambda x: x[0], reverse=True):
        lines.insert(idx, "")
        lines.insert(idx + 1, stmt)
        lines.insert(idx + 2, "")
    return "\n".join(lines)


class BM25ChunkBaseline:
    """Plain Okapi BM25 over fixed overlapping chunks at the exact same recall char budget."""

    def __init__(self, text: str, chunk_chars: int = 560, overlap: int = 100):
        self.chunks = [c[0] for c in _chunk_text_for_dense(text, chunk_chars, overlap)]
        self.doc_tfs: List[Counter[str]] = []
        self.df: Counter[str] = Counter()
        self.doc_lens: List[int] = []
        for ch in self.chunks:
            toks = extract_terms(ch)
            tf = Counter(toks)
            self.doc_tfs.append(tf)
            self.doc_lens.append(len(toks))
            for t in tf:
                self.df[t] += 1
        self.N = max(len(self.chunks), 1)
        self.avgdl = sum(self.doc_lens) / self.N if self.doc_lens else 1.0

    def retrieve(self, query: str, max_chars: int = 2600, max_chunks: int = 12) -> str:
        q_terms = set(extract_terms(query, keep_short_codes=True))
        if not q_terms:
            return ""
        k1, b = 1.5, 0.75
        scores: List[Tuple[float, int]] = []
        for idx, tf in enumerate(self.doc_tfs):
            dl = self.doc_lens[idx]
            sc = 0.0
            for t in q_terms:
                f = tf.get(t, 0)
                if f == 0:
                    continue
                df = self.df[t]
                idf = math.log((self.N - df + 0.5) / (df + 0.5) + 1.0)
                sc += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * (dl / max(self.avgdl, 1.0))))
            if sc > 0:
                scores.append((sc, idx))
        scores.sort(key=lambda x: x[0], reverse=True)
        chosen: List[Tuple[int, str]] = []
        used = 0
        for _sc, idx in scores[:max_chunks]:
            ch = self.chunks[idx]
            if chosen and used + len(ch) + 2 > max_chars:
                continue
            chosen.append((idx, ch))
            used += len(ch) + 2
        chosen.sort(key=lambda x: x[0])
        return "\n\n".join(ch for _, ch in chosen)


def run_benchmark(
    split: str,
    corpora: Sequence[str],
    target_tokens: int,
    seeds: int,
    layout: str,
    embedding_url: Optional[str],
    embedding_model: str,
    prose_cache: Path,
    fetch_prose: bool,
) -> Dict[str, Any]:
    facts = DEV_FACTS if split == "dev" else TEST_FACTS
    batch_size = 8
    batches = [facts[i : i + batch_size] for i in range(0, len(facts), batch_size)]
    target_chars = int(target_tokens * 3.5)

    # Measure actual content-word overlap for each question style transparently
    overlap_stats: Dict[str, Dict[str, float]] = {}
    for style in ("exact", "partial", "paraphrase"):
        ov = [measure_word_overlap(f["statement"], f[style]) for f in facts]
        overlap_stats[style] = {
            "mean_shared_terms": round(sum(ov) / max(len(ov), 1), 2),
            "zero_overlap_fraction": round(sum(1 for x in ov if x == 0) / max(len(ov), 1), 3),
        }

    systems = ["truncate", "bm25_chunks", "orbital_sparse"]
    emb_client: Optional[EmbeddingClient] = None
    if embedding_url:
        emb_client = EmbeddingClient(base_url=embedding_url, model=embedding_model)
        systems.append("orbital_hybrid")

    cfg = OrbitalConfig(
        default_backend_context_tokens=16384,
        single_doc_trigger_tokens=1000,
        max_recall_chars=2600,
    )

    report: Dict[str, Any] = {
        "meta": {
            "split": split,
            "fact_count": len(facts),
            "target_tokens": target_tokens,
            "target_chars": target_chars,
            "seeds": seeds,
            "layout": layout,
            "recall_char_budget": cfg.max_recall_chars,
            "embedding_url": bool(embedding_url),
            "overlap_stats": overlap_stats,
        },
        "corpora": {},
    }

    for corpus_name in corpora:
        per_sys: Dict[str, Dict[str, Any]] = {
            s: {
                "hits": {"exact": 0, "partial": 0, "paraphrase": 0},
                "totals": {"exact": 0, "partial": 0, "paraphrase": 0},
                "cold_ms": [],
                "warm_ms": [],
                "compressions": [],
            }
            for s in systems
        }
        corpus_source = "python_stdlib"

        for seed_i in range(seeds):
            seed = 1000 + seed_i * 97
            if corpus_name == "code":
                base_haystack = load_code_corpus(seed, target_chars)
                corpus_source = "python_stdlib"
            else:
                base_haystack, corpus_source = load_prose_corpus(seed, target_chars, prose_cache, fetch_prose=fetch_prose)

            for b_idx, batch in enumerate(batches):
                doc_body = insert_needles_into_haystack(base_haystack, batch, seed=seed + b_idx * 13)

                # Build shared BM25 index on the document middle once per batch
                sample_anchor, sample_middle, sample_tail, _ = split_long_document_message(
                    doc_body, anchor_chars=cfg.anchor_chars, tail_chars=cfg.tail_chars
                )
                t_bm0 = time.perf_counter()
                bm25 = BM25ChunkBaseline(sample_middle, chunk_chars=cfg.dense_chunk_chars, overlap=cfg.dense_chunk_overlap)
                bm25_index_ms = (time.perf_counter() - t_bm0) * 1000.0

                with tempfile.TemporaryDirectory() as td:
                    mgr_sparse = OrbitalSessionManager(Path(td) / "sp", cfg)
                    mgr_hybrid = (
                        OrbitalSessionManager(Path(td) / "hy", cfg, embedding_client=emb_client)
                        if emb_client is not None
                        else None
                    )
                    sparse_sid = f"sp-{corpus_name}-{seed_i}-{b_idx}"
                    hybrid_sid = f"hy-{corpus_name}-{seed_i}-{b_idx}"

                    first_q = True
                    for fact in batch:
                        ans_low = fact["answer"].lower()
                        for style in ("exact", "partial", "paraphrase"):
                            q = fact[style]
                            if layout == "question_first":
                                full_prompt = f"Question: {q}\n\n{doc_body}"
                            else:
                                full_prompt = f"{doc_body}\n\nQuestion: {q}"

                            # 1. truncate baseline (head + tail only)
                            t0 = time.perf_counter()
                            anc, _mid, tl, _ = split_long_document_message(
                                full_prompt, anchor_chars=cfg.anchor_chars, tail_chars=cfg.tail_chars
                            )
                            trunc_out = f"{anc}\n\n{tl}"
                            dt_ms = (time.perf_counter() - t0) * 1000.0
                            per_sys["truncate"]["totals"][style] += 1
                            if ans_low in trunc_out.lower():
                                per_sys["truncate"]["hits"][style] += 1
                            (per_sys["truncate"]["cold_ms"] if first_q else per_sys["truncate"]["warm_ms"]).append(dt_ms)
                            per_sys["truncate"]["compressions"].append(len(full_prompt) / max(len(trunc_out), 1))

                            # 2. bm25_chunks baseline
                            t0 = time.perf_counter()
                            recalled_bm25 = bm25.retrieve(q, max_chars=cfg.max_recall_chars, max_chunks=cfg.max_recall_records)
                            bm_out = f"{anc}\n\n{recalled_bm25}\n\n{tl}"
                            dt_ms = (time.perf_counter() - t0) * 1000.0 + (bm25_index_ms if first_q else 0.0)
                            per_sys["bm25_chunks"]["totals"][style] += 1
                            if ans_low in bm_out.lower():
                                per_sys["bm25_chunks"]["hits"][style] += 1
                            (per_sys["bm25_chunks"]["cold_ms"] if first_q else per_sys["bm25_chunks"]["warm_ms"]).append(dt_ms)
                            per_sys["bm25_chunks"]["compressions"].append(len(full_prompt) / max(len(bm_out), 1))

                            # 3. orbital_sparse (explicit session reuses indexed middle across batch queries)
                            t0 = time.perf_counter()
                            out_sp, meta_sp = mgr_sparse.rewrite_chat_messages(
                                [{"role": "user", "content": full_prompt}],
                                session_id=sparse_sid,
                                backend_context_tokens=16384,
                            )
                            dt_ms = (time.perf_counter() - t0) * 1000.0
                            per_sys["orbital_sparse"]["totals"][style] += 1
                            if ans_low in out_sp[0]["content"].lower():
                                per_sys["orbital_sparse"]["hits"][style] += 1
                            (per_sys["orbital_sparse"]["cold_ms"] if first_q else per_sys["orbital_sparse"]["warm_ms"]).append(dt_ms)
                            per_sys["orbital_sparse"]["compressions"].append(float(meta_sp["compression_ratio"]))

                            # 4. orbital_hybrid (optional dense fallback)
                            if mgr_hybrid is not None:
                                t0 = time.perf_counter()
                                out_hy, meta_hy = mgr_hybrid.rewrite_chat_messages(
                                    [{"role": "user", "content": full_prompt}],
                                    session_id=hybrid_sid,
                                    backend_context_tokens=16384,
                                )
                                dt_ms = (time.perf_counter() - t0) * 1000.0
                                per_sys["orbital_hybrid"]["totals"][style] += 1
                                if ans_low in out_hy[0]["content"].lower():
                                    per_sys["orbital_hybrid"]["hits"][style] += 1
                                (per_sys["orbital_hybrid"]["cold_ms"] if first_q else per_sys["orbital_hybrid"]["warm_ms"]).append(dt_ms)
                                per_sys["orbital_hybrid"]["compressions"].append(float(meta_hy["compression_ratio"]))

                            first_q = False

                    mgr_sparse.close_all()
                    if mgr_hybrid is not None:
                        mgr_hybrid.close_all()

        summary: Dict[str, Any] = {"source": corpus_source, "systems": {}}
        for s in systems:
            st = per_sys[s]
            sys_out: Dict[str, Any] = {}
            tot_hits = 0
            tot_n = 0
            for style in ("exact", "partial", "paraphrase"):
                h = st["hits"][style]
                n = st["totals"][style]
                tot_hits += h
                tot_n += n
                lo, hi = wilson_ci_95(h, n)
                sys_out[style] = {
                    "hits": h,
                    "total": n,
                    "recall_pct": round(100.0 * h / max(n, 1), 1),
                    "ci95": [lo, hi],
                }
            lo_all, hi_all = wilson_ci_95(tot_hits, tot_n)
            sys_out["overall"] = {
                "hits": tot_hits,
                "total": tot_n,
                "recall_pct": round(100.0 * tot_hits / max(tot_n, 1), 1),
                "ci95": [lo_all, hi_all],
            }
            cold = st["cold_ms"]
            warm = st["warm_ms"]
            comps = st["compressions"]
            sys_out["median_cold_ms"] = round(sorted(cold)[len(cold) // 2], 1) if cold else 0.0
            sys_out["median_warm_ms"] = round(sorted(warm)[len(warm) // 2], 1) if warm else 0.0
            sys_out["mean_compression"] = round(sum(comps) / max(len(comps), 1), 1) if comps else 1.0
            summary["systems"][s] = sys_out

        report["corpora"][corpus_name] = summary
    return report


def print_report(report: Dict[str, Any]) -> None:
    meta = report["meta"]
    print(
        f"\n=== REALISTIC RETRIEVAL BENCHMARK | split={meta['split']} "
        f"| target={meta['target_tokens']} tok | seeds={meta['seeds']} | layout={meta['layout']} ==="
    )
    print("Content-word overlap:", meta["overlap_stats"])
    for cname, cdata in report["corpora"].items():
        print(f"\n--- Corpus: {cname} ({cdata['source']}) ---")
        print(f"{'System':16s} | {'Exact (95% CI)':20s} | {'Partial (95% CI)':20s} | {'Paraphrase (95% CI)':20s} | {'Overall':10s} | {'Cold ms':8s} | {'Warm ms':8s} | {'Comp':6s}")
        for sname, s in cdata["systems"].items():
            def _fmt(k: str) -> str:
                d = s[k]
                return f"{d['recall_pct']:5.1f}% [{d['ci95'][0]:4.1f},{d['ci95'][1]:4.1f}]"
            ov = s["overall"]
            print(
                f"{sname:16s} | {_fmt('exact'):20s} | {_fmt('partial'):20s} | {_fmt('paraphrase'):20s} | "
                f"{ov['recall_pct']:5.1f}%     | {s['median_cold_ms']:8.1f} | {s['median_warm_ms']:8.1f} | {s['mean_compression']:5.1f}x"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Realistic retrieval benchmark with BM25 baseline and 95% Wilson CIs.")
    parser.add_argument("--split", choices=("dev", "test"), default="dev", help="Fact split (use 'test' only for final reporting)")
    parser.add_argument("--corpora", default="code,prose", help="Comma-separated corpora: code,prose")
    parser.add_argument("--tokens", type=int, default=65536, help="Approximate haystack length in tokens (default: 65536)")
    parser.add_argument("--seeds", type=int, default=3, help="Number of random seeds per corpus (default: 3)")
    parser.add_argument("--layout", choices=("question_last", "question_first"), default="question_last")
    parser.add_argument("--embedding-url", default="", help="Optional /v1/embeddings server URL for orbital_hybrid")
    parser.add_argument("--embedding-model", default="", help="Optional model name for --embedding-url")
    parser.add_argument("--prose-cache", default=str(Path.home() / ".cache" / "orbital-memory-proxy" / "corpora"))
    parser.add_argument("--fetch-prose", action="store_true", help="Download public-domain Project Gutenberg books if not cached")
    parser.add_argument("--out-json", default="", help="Optional path to save JSON report")
    args = parser.parse_args()

    corpora = [c.strip() for c in args.corpora.split(",") if c.strip()]
    rep = run_benchmark(
        split=args.split,
        corpora=corpora,
        target_tokens=args.tokens,
        seeds=args.seeds,
        layout=args.layout,
        embedding_url=args.embedding_url or None,
        embedding_model=args.embedding_model,
        prose_cache=Path(args.prose_cache),
        fetch_prose=args.fetch_prose,
    )
    print_report(rep)
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to {args.out_json}")


if __name__ == "__main__":
    main()
