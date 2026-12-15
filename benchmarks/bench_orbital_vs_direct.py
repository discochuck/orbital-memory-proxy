#!/usr/bin/env python3
"""Head-to-head synthetic benchmark: Orbital Memory Proxy vs Direct pass-through.

Note: This script reproduces the synthetic RULER-style / multi-turn / incident-log
fixtures used in the earlier v0.1 live Qwen4 benchmark. For realistic non-repetitive
corpora with a BM25 baseline and paraphrased queries, use `benchmarks/bench_retrieval.py`.

Runs matched arms through any running `orbital-memory-proxy` instance:
  - direct:  `direct/<model>`  (X-Orbital-Mode: off)
  - orbital: `orbital/<model>` (X-Orbital-Mode: on, or --orbital-mode force)

Suites:
  1. long_doc      — Long-document scaling (16K, 32K, 64K, 128K tokens x 6 tasks:
                     niah_single, niah_multikey, niah_multivalue, vt_4hop, qa_2hop, cwe)
  2. multiturn     — 40-turn evolving conversation (8 queries: 4 updated, 2 single, 2 history)
  3. code_incident — Multi-file YAML/Python/log incident bundle (~64K chars, 5 queries)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import subprocess
import time
from typing import Any, Dict, List, Tuple
import urllib.error
import urllib.request


FILLER_SENTENCES = [
    "Regional freight schedules depend on harbor tides, rail switches, and seasonal maintenance windows.",
    "Municipal archival teams catalog blueprints, municipal budgets, and public transit timetables every quarter.",
    "Coastal weather buoys transmit barometric pressure, swell height, and surface salinity readings each hour.",
    "Botanical glasshouses regulate humidity, soil acidity, and filtered daylight for temperate alpine specimens.",
    "Telemetry pipelines aggregate sensor frames, discard duplicate heartbeats, and archive hourly summaries.",
    "Independent bookbinders compare linen thread tension, archival paste recipes, and cotton rag paper weights.",
    "Watershed surveyors map tributary runoff, snowpack depth, and reservoir inflow across valley basins.",
    "Acoustic engineers measure reverberation decay, baffle spacing, and ambient floor noise inside concert halls.",
    "Grid dispatchers balance pumped-hydro reserves, transformer tap positions, and peak evening feeder loads.",
    "Cartographers reconcile aerial photogrammetry, benchmark elevations, and historic survey monuments.",
    "Materials labs inspect alloy grain boundaries, thermal fatigue cycles, and ceramic coating adhesion.",
    "Civic libraries rotate microfilm reels, digitize county newspapers, and index oral history transcripts.",
]

CITIES = [
    "Oslo", "Salzburg", "Ghent", "Aarhus", "Ljubljana", "Brugge", "Kyoto",
    "Kanazawa", "Valletta", "Tallinn", "Coimbra", "Bergen", "Graz", "Freiburg",
    "Odense", "Tampere", "Siena", "Ravenna", "Nantes", "Utrecht",
]
NAMES = [
    "Elena Rostova", "Marcus Lindholm", "Priya Nair", "Henrik Solberg",
    "Camille Moreau", "Kenji Takahashi", "Nadia Okafor", "Tomasz Kowalski",
    "Sofia Delgado", "Lukas Brenner", "Amina Haddad", "Owen MacAllister",
    "Mei-Ling Zhou", "Dario Conti", "Freja Holm", "Ibrahim Mansour",
]
PROJECTS = [
    "Project Helios", "Project Borealis", "Project Meridian", "Project Solstice",
    "Project Kestrel", "Project Vesper", "Project Talos", "Project Zephyr",
    "Project Caldera", "Project Orion", "Project Halcyon", "Project Veridian",
    "Project Cinder", "Project Nadir", "Project Astral", "Project Corvus",
]
CODEWORDS = [
    "amber-quartz", "cobalt-ridge", "silver-spruce", "crimson-lantern",
    "velvet-compass", "granite-harbor", "ochre-falcon", "indigo-meadow",
    "copper-beacon", "emerald-anvil", "obsidian-canyon", "saffron-tundra",
    "scarlet-prism", "ivory-cedar", "marble-orchard", "slate-horizon",
]
CWE_TARGETS = [
    "beacon", "anvil", "canyon", "saffron", "meadow", "velvet", "prism",
    "lantern", "falcon", "orchard", "cedar", "marble", "quartz", "tundra",
]

LENGTH_PRESETS: Dict[str, int] = {
    "8K": 8192,
    "16K": 16384,
    "32K": 32768,
    "64K": 65536,
    "128K": 131072,
}


def query_gpu_vram_mb() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=3,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return 0


def reset_orbital_session(proxy_url: str, session_id: str, admin_token: str = "") -> None:
    headers = {"Content-Type": "application/json"}
    if admin_token:
        headers["X-Orbital-Admin-Token"] = admin_token
    req = urllib.request.Request(
        f"{proxy_url.rstrip('/')}/v1/orbital/reset",
        data=json.dumps({"session": session_id}).encode("utf-8"),
        headers=headers,
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            resp.read()
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            raise RuntimeError(
                "Proxy rejected /v1/orbital/reset (pass --admin-token or start proxy with --admin-token)"
            ) from exc
        raise


def call_chat(
    proxy_url: str,
    model_base: str,
    arm: str,
    messages: List[Dict[str, str]],
    session_id: str,
    orbital_mode: str = "on",
    max_tokens: int = 256,
    temperature: float = 0.0,
) -> Dict[str, Any]:
    model_id = f"{arm}/{model_base}"
    payload = {
        "model": model_id,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
    }
    headers = {"Content-Type": "application/json"}
    if arm == "orbital":
        headers["X-Orbital-Session"] = session_id
        headers["X-Orbital-Mode"] = orbital_mode
    else:
        headers["X-Orbital-Mode"] = "off"

    vram_before = query_gpu_vram_mb()
    t0 = time.perf_counter()
    req = urllib.request.Request(
        f"{proxy_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
    )
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        wall_s = time.perf_counter() - t0
        vram_after = query_gpu_vram_mb()
        msg = data["choices"][0]["message"]
        content = (msg.get("content") or "").strip()
        reasoning = (msg.get("reasoning_content") or "").strip()
        usage = data.get("usage") or {}
        timings = data.get("timings") or {}
        orbital = data.get("orbital") or {}
        return {
            "ok": True,
            "answer": content,
            "reasoning_len": len(reasoning),
            "wall_s": round(wall_s, 3),
            "prompt_tokens_sent": int(usage.get("prompt_tokens") or timings.get("prompt_n") or 0),
            "cached_tokens": int(
                (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or timings.get("cache_n") or 0
            ),
            "completion_tokens": int(usage.get("completion_tokens") or timings.get("predicted_n") or 0),
            "prompt_ms": round(float(timings.get("prompt_ms") or 0.0), 1),
            "prompt_tps": round(float(timings.get("prompt_per_second") or 0.0), 1),
            "decode_ms": round(float(timings.get("predicted_ms") or 0.0), 1),
            "decode_tps": round(float(timings.get("predicted_per_second") or 0.0), 1),
            "orbital_active": bool(orbital.get("active", False)),
            "orbital_reason": str(orbital.get("reason") or orbital.get("mode") or ""),
            "proxy_ms": round(float(orbital.get("proxy_ms") or 0.0), 2),
            "compression_ratio": float(orbital.get("compression_ratio") or 1.0),
            "recalled_count": int(orbital.get("recalled_count") or 0),
            "records_total": int(orbital.get("records_total") or 0),
            "disk_mb": float(orbital.get("disk_mb") or 0.0),
            "vram_peak_mb": max(vram_before, vram_after),
        }
    except Exception as exc:
        return {
            "ok": False,
            "error": str(exc),
            "answer": "",
            "wall_s": round(time.perf_counter() - t0, 3),
            "vram_peak_mb": query_gpu_vram_mb(),
        }


def make_haystack(rng: random.Random, target_tokens: int, inserts: List[Tuple[float, str]]) -> str:
    target_chars = int(target_tokens * 4.1)
    paras: List[str] = []
    total_chars = 0
    idx = 0
    while total_chars < target_chars:
        sents = [rng.choice(FILLER_SENTENCES) for _ in range(5)]
        p = f"Section {idx + 1}: " + " ".join(sents)
        paras.append(p)
        total_chars += len(p) + 2
        idx += 1

    for frac, text in sorted(inserts, key=lambda x: x[0], reverse=True):
        pos = max(1, min(len(paras) - 1, int(frac * len(paras))))
        paras.insert(pos, text)
    return "\n\n".join(paras)


def build_ruler_tasks(target_tokens: int) -> List[Dict[str, Any]]:
    tasks: List[Dict[str, Any]] = []

    # 1. niah_single
    rng = random.Random(10000 + target_tokens + 1)
    key = rng.choice(CODEWORDS)
    val = str(rng.randint(1000000, 9999999))
    doc = make_haystack(
        rng,
        target_tokens,
        [(0.37, f"Important record: The special magic number for {key} is: {val}.")],
    )
    tasks.append({
        "task": "niah_single",
        "prompt": f"{doc}\n\nQuestion: What is the special magic number for {key} mentioned in the text? Reply with ONLY the number.",
        "expected": [val],
        "mode": "all",
    })

    # 2. niah_multikey
    rng = random.Random(10000 + target_tokens + 2)
    keys = rng.sample(CODEWORDS, 12)
    vals = [str(rng.randint(100000, 999999)) for _ in range(12)]
    target_idx = 5
    inserts = [
        (0.06 + 0.075 * i, f"Key registry entry: One of the magic numbers for {keys[i]} is: {vals[i]}.")
        for i in range(12)
    ]
    doc = make_haystack(rng, target_tokens, inserts)
    tasks.append({
        "task": "niah_multikey",
        "prompt": f"{doc}\n\nQuestion: What is the magic number for {keys[target_idx]}? Reply with ONLY the number.",
        "expected": [vals[target_idx]],
        "mode": "all",
    })

    # 3. niah_multivalue
    rng = random.Random(10000 + target_tokens + 3)
    key = rng.choice(CODEWORDS)
    vals = [str(rng.randint(10000, 99999)) for _ in range(4)]
    inserts = [
        (0.14, f"Registry note A: One of the magic numbers for {key} is: {vals[0]}."),
        (0.36, f"Registry note B: One of the magic numbers for {key} is: {vals[1]}."),
        (0.58, f"Registry note C: One of the magic numbers for {key} is: {vals[2]}."),
        (0.81, f"Registry note D: One of the magic numbers for {key} is: {vals[3]}."),
    ]
    doc = make_haystack(rng, target_tokens, inserts)
    tasks.append({
        "task": "niah_multivalue",
        "prompt": f"{doc}\n\nQuestion: List ALL four magic numbers for {key} mentioned in the text, separated by commas. Reply with ONLY the numbers.",
        "expected": vals,
        "mode": "fraction",
    })

    # 4. vt_4hop
    rng = random.Random(10000 + target_tokens + 4)
    val = str(rng.randint(10000, 99999))
    d1, d2 = str(rng.randint(10000, 99999)), str(rng.randint(10000, 99999))
    inserts = [
        (0.12, f"Variable log: DISTRACT_1 = {d1}."),
        (0.19, f"Variable log: VAR_ALPHA = {val}."),
        (0.33, "Variable log: DISTRACT_2 = DISTRACT_1."),
        (0.42, "Variable log: VAR_BRAVO = VAR_ALPHA."),
        (0.55, f"Variable log: DISTRACT_3 = {d2}."),
        (0.64, "Variable log: VAR_CHARLIE = VAR_BRAVO."),
        (0.82, "Variable log: VAR_DELTA = VAR_CHARLIE."),
    ]
    doc = make_haystack(rng, target_tokens, inserts)
    tasks.append({
        "task": "vt_4hop",
        "prompt": f"{doc}\n\nQuestion: Find ALL variables assigned the value {val} (directly or transitively via variable assignments). Reply with ONLY the comma-separated variable names.",
        "expected": ["VAR_ALPHA", "VAR_BRAVO", "VAR_CHARLIE", "VAR_DELTA"],
        "mode": "fraction",
    })

    # 5. qa_2hop
    rng = random.Random(10000 + target_tokens + 5)
    names = rng.sample(NAMES, 12)
    projs = rng.sample(PROJECTS, 12)
    cities = rng.sample(CITIES, 12)
    target_i = 4
    inserts = []
    for i in range(12):
        inserts.append((0.05 + 0.032 * i, f"Personnel dossier: {names[i]} is the lead architect of {projs[i]}."))
        inserts.append((0.50 + 0.036 * i, f"Operations ledger: {projs[i]} maintains its primary engineering headquarters in {cities[i]}."))
    doc = make_haystack(rng, target_tokens, inserts)
    tasks.append({
        "task": "qa_2hop",
        "prompt": f"{doc}\n\nQuestion: In which city is the primary engineering headquarters of the project led by {names[target_i]}? Reply with ONLY the city name.",
        "expected": [cities[target_i]],
        "mode": "all",
    })

    # 6. cwe
    rng = random.Random(10000 + target_tokens + 6)
    top5 = rng.sample(CWE_TARGETS, 5)
    n_words = max(400, int(target_tokens / 4.5))
    vocab_noise = [f"word{i:04d}x" for i in range(1, 700)]
    stream_words: List[str] = []
    for w in top5:
        stream_words.extend([w] * rng.randint(32, 44))
    while len(stream_words) < n_words:
        stream_words.append(rng.choice(vocab_noise))
    rng.shuffle(stream_words)
    lines = [" ".join(stream_words[i : i + 18]) for i in range(0, len(stream_words), 18)]
    doc = "Below is a numbered list of words from an archive:\n" + "\n".join(lines)
    tasks.append({
        "task": "cwe",
        "prompt": f"{doc}\n\nQuestion: What are the 5 most common / frequently appearing words in the list above? Reply with ONLY the 5 words separated by commas.",
        "expected": top5,
        "mode": "fraction",
    })

    return tasks


def build_multiturn_fixture() -> Tuple[List[Dict[str, str]], List[Dict[str, Any]]]:
    rng = random.Random(20261213)
    msgs: List[Dict[str, str]] = [
        {"role": "system", "content": "You are a helpful assistant. Answer concisely with exact figures, names, or codes."}
    ]
    events = {
        2: "Bluestone Plumbing quoted $1,890 for the water heater replacement.",
        5: "Our appointment with Dr. Halvorsen is scheduled for March 14 at 2:30 PM.",
        8: "The office router Wi-Fi guest password is currently cobalt-4412.",
        11: "We picked Harborlight Hall as the venue for the anniversary dinner.",
        14: "The production API gateway rate limit is set to 500 req/min per tenant.",
        18: "New winter tires at Northside Auto cost $684 total.",
        22: "Update: Dr. Halvorsen's office rescheduled our appointment to March 21 at 10:15 AM.",
        26: "Bluestone Plumbing came in under quote: final water heater cost was $1,425.",
        30: "I changed the office router Wi-Fi guest password to lantern-7738.",
        33: "Ops update: we raised the production API gateway rate limit to 1,250 req/min per tenant.",
    }
    for t in range(1, 41):
        pad = " ".join(rng.choice(FILLER_SENTENCES) for _ in range(5))
        if t in events:
            user_txt = f"Day {t} note: {events[t]} Also background log: {pad}"
        else:
            user_txt = f"Day {t} routine log: {pad}"
        msgs.append({"role": "user", "content": user_txt})
        msgs.append({"role": "assistant", "content": f"Logged day {t} update cleanly."})

    questions = [
        {"type": "updated", "q": "What did the water heater end up costing from Bluestone Plumbing?", "expected": ["1,425", "1425"], "mode": "any"},
        {"type": "updated", "q": "When is our rescheduled appointment with Dr. Halvorsen?", "expected": ["March 21", "10:15"], "mode": "all"},
        {"type": "updated", "q": "What is the current office router Wi-Fi guest password?", "expected": ["lantern-7738"], "mode": "all"},
        {"type": "updated", "q": "What is the current production API gateway rate limit per tenant?", "expected": ["1,250", "1250"], "mode": "any"},
        {"type": "single", "q": "Which venue did we pick for the anniversary dinner?", "expected": ["Harborlight"], "mode": "all"},
        {"type": "single", "q": "How much did the new winter tires at Northside Auto cost?", "expected": ["684"], "mode": "all"},
        {"type": "history", "q": "What was the FIRST original water heater quote from Bluestone Plumbing?", "expected": ["1,890", "1890"], "mode": "any"},
        {"type": "history", "q": "What was the INITIAL production API gateway rate limit before we raised it?", "expected": ["500"], "mode": "all"},
    ]
    return msgs, questions


def build_code_incident_fixture() -> Tuple[str, List[Dict[str, Any]]]:
    rng = random.Random(9001)
    chunks: List[str] = ["# Incident Bundle: checkout-cluster-prod-eu2 (2026-12-13)\n"]
    chunks.append(
        "## File: deploy/services.yaml\n"
        "services:\n"
        "  ledger-worker:\n"
        "    host: 10.42.8.19\n"
        "    grpc_port: 9473\n"
        "    retry_backoff_ms: 350\n"
        "    deadlock_timeout_s: 14\n"
        "  auth-edge:\n"
        "    host: 10.42.8.11\n"
        "    http_port: 8443\n"
        "    jwt_issuer: https://id.kestrel.internal\n"
    )
    for i in range(1, 140):
        chunks.append(
            f"2026-12-13T04:{i%60:02d}:{rng.randint(0,59):02d}Z INFO healthcheck svc=worker-{i%8} "
            f"status=200 p99_ms={rng.randint(12,48)} queue_depth={rng.randint(0,4)} rss_mb={rng.randint(240,310)}"
        )
    chunks.append(
        "\n## File: src/billing/reconcile.py\n"
        "MAX_BATCH_SETTLEMENT_CENTS = 485000\n"
        "RECONCILE_LOCK_KEY = 'kestrel:lock:v3:settlement'\n"
        "def compute_fee_bps(tier: str) -> int:\n"
        "    return {'starter': 290, 'growth': 215, 'enterprise': 145}.get(tier, 290)\n"
    )
    for i in range(140, 290):
        chunks.append(
            f"2026-12-13T05:{i%60:02d}:{rng.randint(0,59):02d}Z INFO metrics-flush shard=eu2-{i%6} "
            f"rows_written={rng.randint(400,900)} wal_bytes={rng.randint(12000,48000)} ok=true"
        )
    chunks.append(
        "\n2026-12-13T05:41:18Z ERROR checkout-api err_code=ERR_PG_POOL_9042 "
        "msg='Connection pool exhausted on shard pg-eu2-primary while acquiring lock kestrel:lock:v3:settlement' "
        "active_conns=128 max_conns=128 caller=reconcile_batch_worker"
    )
    for i in range(290, 410):
        chunks.append(
            f"2026-12-13T06:{i%60:02d}:{rng.randint(0,59):02d}Z INFO cache-sweep region=eu2 "
            f"evicted={rng.randint(10,90)} hit_rate=0.{rng.randint(91,98)} ok=true"
        )
    chunks.append(
        "\n## File: deploy/hotfix-override.yaml\n"
        "# Hotfix applied at 06:12Z after ERR_PG_POOL_9042\n"
        "services:\n"
        "  ledger-worker:\n"
        "    deadlock_timeout_s: 45  # updated from 14s\n"
        "    max_pg_conns: 256\n"
    )
    for i in range(410, 445):
        chunks.append(
            f"2026-12-13T06:{i%60:02d}:{rng.randint(0,59):02d}Z INFO healthcheck svc=worker-{i%8} "
            f"status=200 p99_ms={rng.randint(11,35)} queue_depth=0 ok=true"
        )

    bundle = "\n".join(chunks)
    questions = [
        {"type": "code_lookup", "q": "What gRPC port is configured for ledger-worker in deploy/services.yaml? Reply with ONLY the port number.", "expected": ["9473"], "mode": "all"},
        {"type": "code_lookup", "q": "What is the exact value of MAX_BATCH_SETTLEMENT_CENTS in src/billing/reconcile.py? Reply with ONLY the number.", "expected": ["485000"], "mode": "all"},
        {"type": "log_rootcause", "q": "What exact error code (ERR_*) occurred when checkout-api exhausted the pg-eu2-primary connection pool? Reply with ONLY the error code.", "expected": ["ERR_PG_POOL_9042"], "mode": "all"},
        {"type": "cross_file", "q": "Which Redis/settlement lock key was checkout-api trying to acquire during ERR_PG_POOL_9042, and what is the enterprise fee in bps from the same file? Reply concisely with both.", "expected": ["kestrel:lock:v3:settlement", "145"], "mode": "all"},
        {"type": "config_update", "q": "After the hotfix override, what is ledger-worker's updated deadlock_timeout_s (and what was it originally)? Reply with both numbers.", "expected": ["45", "14"], "mode": "all"},
    ]
    return bundle, questions


def score_answer(answer: str, expected: List[str], mode: str) -> float:
    low = answer.lower()
    hits = sum(1 for e in expected if e.lower() in low)
    if mode == "all":
        return 100.0 if hits == len(expected) else 0.0
    if mode == "any":
        return 100.0 if hits >= 1 else 0.0
    return round(100.0 * hits / max(len(expected), 1), 1)


def summarize_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    ok_rows = [r for r in rows if r["ok"]]
    return {
        "avg_score": round(sum(r["score"] for r in rows) / max(len(rows), 1), 1),
        "hits": sum(1 for r in rows if r["score"] >= 100.0),
        "total": len(rows),
        "avg_wall_s": round(sum(r["wall_s"] for r in ok_rows) / max(len(ok_rows), 1), 2),
        "avg_prompt_ms": round(sum(r["prompt_ms"] for r in ok_rows) / max(len(ok_rows), 1), 1),
        "avg_prompt_tokens": round(sum(r["prompt_tokens_sent"] for r in ok_rows) / max(len(ok_rows), 1), 1),
        "avg_decode_tps": round(sum(r["decode_tps"] for r in ok_rows) / max(len(ok_rows), 1), 1),
        "avg_proxy_ms": round(sum(r["proxy_ms"] for r in ok_rows) / max(len(ok_rows), 1), 2),
        "avg_compression": round(sum(r["compression_ratio"] for r in ok_rows) / max(len(ok_rows), 1), 2),
        "max_disk_mb": round(max((r["disk_mb"] for r in ok_rows), default=0.0), 4),
        "peak_vram_mb": max((r["vram_peak_mb"] for r in ok_rows), default=0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Orbital Memory Proxy vs Direct pass-through.")
    parser.add_argument("--proxy-url", default="http://127.0.0.1:18094", help="Orbital proxy base URL")
    parser.add_argument("--model", required=True, help="Upstream model ID (without orbital/ or direct/ prefix)")
    parser.add_argument("--lengths", default="16K,32K,64K,128K", help="Comma-separated long-doc lengths (e.g. 16K,32K)")
    parser.add_argument("--suites", default="long_doc,multiturn,code_incident", help="Suites to run")
    parser.add_argument("--orbital-mode", default="on", choices=("on", "force"), help="Orbital header mode for orbital arm")
    parser.add_argument("--admin-token", default="", help="Optional X-Orbital-Admin-Token for /v1/orbital/reset")
    parser.add_argument("--out-json", default="orbital-vs-direct-results.json", help="Output JSON report path")
    parser.add_argument("--fresh", action="store_true", help="Ignore existing results file")
    args = parser.parse_args()

    out_path = Path(args.out_json)
    if out_path.exists() and not args.fresh:
        results = json.loads(out_path.read_text())
    else:
        results = {
            "meta": {
                "model": args.model,
                "proxy_url": args.proxy_url,
                "orbital_mode": args.orbital_mode,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            "long_doc": {},
            "multiturn": {},
            "code_incident": {},
        }

    suites = {s.strip() for s in args.suites.split(",") if s.strip()}

    if "long_doc" in suites:
        print("\n=== SUITE 1: LONG-DOCUMENT SCALING ===")
        for label in [x.strip().upper() for x in args.lengths.split(",") if x.strip()]:
            target_toks = LENGTH_PRESETS.get(label)
            if not target_toks:
                raise SystemExit(f"Unknown length preset: {label} (choose from {', '.join(LENGTH_PRESETS)})")
            tasks = build_ruler_tasks(target_toks)
            results["long_doc"].setdefault(label, {})
            for arm in ("direct", "orbital"):
                arm_tasks = []
                for t in tasks:
                    sid = f"bench-{label}-{t['task']}"
                    if arm == "orbital":
                        reset_orbital_session(args.proxy_url, sid, admin_token=args.admin_token)
                    msgs = [
                        {"role": "system", "content": "You are a precise assistant. Answer concisely with only the requested value(s)."},
                        {"role": "user", "content": t["prompt"]},
                    ]
                    res = call_chat(args.proxy_url, args.model, arm, msgs, sid, orbital_mode=args.orbital_mode, max_tokens=1024)
                    sc = score_answer(res["answer"], t["expected"], t["mode"]) if res["ok"] else 0.0
                    arm_tasks.append({"task": t["task"], "score": sc, "expected": t["expected"], "prompt_chars": len(t["prompt"]), **res})
                    print(f"  [{label:4s}] {arm:7s} | {t['task']:15s} | score={sc:5.1f}% | wall={res['wall_s']:6.2f}s | comp={res.get('compression_ratio',1.0):5.1f}x")
                    if arm == "orbital":
                        reset_orbital_session(args.proxy_url, sid, admin_token=args.admin_token)
                results["long_doc"][label][arm] = {"summary": summarize_rows(arm_tasks), "tasks": arm_tasks}
                out_path.write_text(json.dumps(results, indent=2))

    if "multiturn" in suites:
        print("\n=== SUITE 2: 40-TURN EVOLVING CONVERSATION ===")
        base_msgs, questions = build_multiturn_fixture()
        for arm in ("direct", "orbital"):
            sid = f"bench-mt-{arm}"
            if arm == "orbital":
                reset_orbital_session(args.proxy_url, sid, admin_token=args.admin_token)
            rows = []
            for idx, q in enumerate(questions):
                res = call_chat(args.proxy_url, args.model, arm, base_msgs + [{"role": "user", "content": q["q"]}], sid, orbital_mode=args.orbital_mode, max_tokens=768)
                sc = score_answer(res["answer"], q["expected"], q["mode"]) if res["ok"] else 0.0
                rows.append({"type": q["type"], "question": q["q"], "expected": q["expected"], "score": sc, **res})
                print(f"  [MT] {arm:7s} | {q['type']:7s} | Q{idx+1} | score={sc:5.1f}% | wall={res['wall_s']:5.2f}s | active={res.get('orbital_active')}")
            if arm == "orbital":
                reset_orbital_session(args.proxy_url, sid, admin_token=args.admin_token)
            results["multiturn"][arm] = {"summary": summarize_rows(rows), "questions": rows}
            out_path.write_text(json.dumps(results, indent=2))

    if "code_incident" in suites:
        print("\n=== SUITE 3: MULTI-FILE CODE & INCIDENT LOGS ===")
        bundle, questions = build_code_incident_fixture()
        for arm in ("direct", "orbital"):
            sid = f"bench-code-{arm}"
            if arm == "orbital":
                reset_orbital_session(args.proxy_url, sid, admin_token=args.admin_token)
            rows = []
            for idx, q in enumerate(questions):
                msgs = [
                    {"role": "system", "content": "You are a senior SRE. Answer concisely with exact values from the incident bundle."},
                    {"role": "user", "content": f"{bundle}\n\nQuestion: {q['q']}"},
                ]
                res = call_chat(args.proxy_url, args.model, arm, msgs, sid, orbital_mode=args.orbital_mode, max_tokens=768)
                sc = score_answer(res["answer"], q["expected"], q["mode"]) if res["ok"] else 0.0
                rows.append({"type": q["type"], "question": q["q"], "expected": q["expected"], "score": sc, **res})
                print(f"  [CODE] {arm:7s} | {q['type']:13s} | Q{idx+1} | score={sc:5.1f}% | wall={res['wall_s']:5.2f}s | comp={res.get('compression_ratio',1.0):4.1f}x")
            if arm == "orbital":
                reset_orbital_session(args.proxy_url, sid, admin_token=args.admin_token)
            results["code_incident"][arm] = {"summary": summarize_rows(rows), "questions": rows}
            out_path.write_text(json.dumps(results, indent=2))

    print(f"\nSaved benchmark results to {out_path}")


if __name__ == "__main__":
    main()
