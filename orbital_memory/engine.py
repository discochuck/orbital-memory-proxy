"""Zero-GPU adaptive Orbital Memory & Recall engine for OpenAI-compatible proxies.

Inspired by Tier-2 Orbital Memory & Recall from:
  Semantic Gravity Fields for Unmodified Language Models (arXiv:2612.17084).

Features:
- Pure Python standard library + SQLite WAL persistence (zero pip dependencies)
- Online statistical information-content (surprisal) write gating (zero GPU prefill)
- Domain-general structural write gates (assignments, config KV pairs, code definitions)
- Automatic supersession/retirement linking for updated variables, configs, and facts
- Lightweight morphological stem indexing for improved lexical/paraphrase resilience
- Multi-hop BM25+IDF link expansion & optional streaming word-frequency summary
- Adaptive native-context gating (preserves upstream KV prefix caching on short chats)
- Backend token-budget enforcement (accounts for tool schemas and output headroom while
  preserving intact assistant(tool_calls) + tool response groups)
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple


# High-frequency background English words used to initialize the online surprisal model
# so normal prose in the first paragraph does not falsely spike information content.
COMMON_PRIOR: Set[str] = {
    "the", "be", "to", "of", "and", "a", "in", "that", "have", "i", "it", "for",
    "not", "on", "with", "he", "as", "you", "do", "at", "this", "but", "his", "by",
    "from", "they", "we", "say", "her", "she", "or", "an", "will", "my", "one", "all",
    "would", "there", "their", "what", "so", "up", "out", "if", "about", "who", "get",
    "which", "go", "me", "when", "make", "can", "like", "time", "no", "just", "him",
    "know", "take", "people", "into", "year", "your", "good", "some", "could", "them",
    "see", "other", "than", "then", "now", "look", "only", "come", "its", "over",
    "think", "also", "back", "after", "use", "two", "how", "our", "work", "first",
    "well", "way", "even", "new", "want", "because", "any", "these", "give", "day",
    "most", "us", "is", "was", "are", "were", "been", "being", "has", "had", "does",
    "did", "should", "may", "might", "must", "shall", "here", "where", "why", "such",
    "very", "too", "more", "much", "many", "each", "both", "few", "own", "same",
    "still", "through", "during", "before", "between", "under", "above", "below",
    "down", "off", "again", "further", "once", "said", "says", "made", "got", "going",
    "thing", "things", "something", "nothing", "everything", "really", "actually",
    "basically", "probably", "maybe", "though", "although", "however", "therefore",
    "while", "since", "until", "unless", "whether", "either", "neither", "another",
    "around", "along", "across", "behind", "without", "within", "against", "among",
    "toward", "towards", "upon", "per", "via", "etc", "yes", "ok", "okay", "sure",
    "thanks", "thank", "please", "hello", "hi", "hey", "great", "nice", "fine",
    "right", "left", "next", "last", "long", "short", "big", "small", "high", "low",
    "old", "young", "little", "large", "early", "late", "part", "place", "case",
    "week", "month", "point", "fact", "group", "problem", "hand", "life", "world",
    "already", "always", "never", "often", "sometimes", "usually", "almost", "enough",
    "quite", "rather", "pretty", "kind", "sort", "lot", "bit", "put", "set", "run",
    "keep", "let", "begin", "seem", "help", "talk", "turn", "start", "show", "hear",
    "play", "move", "live", "believe", "hold", "bring", "happen", "write", "provide",
    "sit", "stand", "lose", "pay", "meet", "include", "continue", "learn", "change",
    "lead", "understand", "watch", "follow", "stop", "create", "speak", "read",
    "allow", "add", "spend", "grow", "open", "walk", "win", "offer", "remember",
    "consider", "appear", "buy", "wait", "serve", "send", "expect", "build", "stay",
    "fall", "cut", "reach", "remain", "suggest", "raise", "pass", "sell", "require",
    "report", "decide", "pull", "using", "used", "making", "doing", "having", "getting",
}

STOPWORDS: Set[str] = COMMON_PRIOR | {
    "answer", "question", "following", "document", "text", "context", "based", "given",
    "tell", "ask", "explain", "describe", "reply", "respond", "concise", "current",
    "currently", "latest", "final", "original", "previous", "earlier", "initial",
    "whose", "whom", "find", "list", "exact", "exactly",
}

# Generic state-change terms ignored when matching entity identity across updates.
UPDATE_NOISE_TERMS: Set[str] = {
    "updated", "update", "changed", "change", "final", "new", "now", "instead",
    "revised", "revise", "replaced", "replace", "switched", "switch", "moved", "move",
    "rescheduled", "reschedule", "corrected", "correct", "overridden", "override",
    "migrated", "migrate", "bumped", "superseded", "supersede", "original", "initial",
    "previous", "earlier", "first", "old", "current", "currently", "ended", "came",
}

WORD_RE = re.compile(r"[A-Za-z0-9_$#@.\-/':]+")
ALPHA_WORD_RE = re.compile(r"\b[A-Za-z]{3,22}\b")

# Domain-agnostic structural patterns
ASSIGN_RE = re.compile(
    r"\b([A-Za-z][A-Za-z0-9_]{1,30})\s*(?:=|:=|is assigned(?: the value)?|equals)\s*([A-Za-z0-9_$\-.]{1,48})",
    re.I,
)
KV_CONFIG_RE = re.compile(
    r"(?:^|[\s,{])[\"']?([A-Za-z_][A-Za-z0-9_.\-]{1,32})[\"']?\s*[:=]\s*[\"']?([A-Za-z0-9_$\-./:@]{1,64})[\"']?",
)
CODE_DEF_RE = re.compile(
    r"^\s*(?:def |async def |class |function |export |const |let |var |fn |struct |enum |interface |type |impl |SELECT |CREATE TABLE )",
    re.M,
)
VALUE_TOKEN_RE = re.compile(
    r"(?:\$?\d[\d,.:/\-]*|\b[A-Z]{2,}[A-Z0-9_\-]{1,}\b|\b[a-z]+-\d{2,}\b|\b0x[0-9a-fA-F]+\b)"
)
PROPER_PAIR_RE = re.compile(r"\b(?:Dr\.|Mr\.|Ms\.|Mrs\.)?\s*[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})+\b")

# General state-change vs. additive discourse cues
UPDATE_CUE_RE = re.compile(
    r"\b(?:updated?|changed?|revised?|replaced|switched|moved\s+to|rescheduled?|"
    r"overridden|migrated|corrected|bumped|superseded|now\s+is|is\s+now|"
    r"instead\s+of|instead|no\s+longer|final|ended\s+up|came\s+in\s+at)\b",
    re.I,
)
ADDITIVE_CUE_RE = re.compile(
    r"\b(?:another|also|additional|additionally|one\s+of\s+the|in\s+addition|as\s+well|plus)\b",
    re.I,
)
HISTORY_Q_RE = re.compile(
    r"\b(?:first|original|previous|earlier|initial|old|before|used\s+to|initially|prior)\b",
    re.I,
)
FREQ_Q_RE = re.compile(
    r"\b(?:most\s+common|most\s+frequent|top\s+\d+.*words|frequently\s+appearing|word\s+frequency)\b",
    re.I,
)

# Generic structural list/section numbering prefix stripped for dedup & payload comparison
GENERIC_LINE_PREFIX_RE = re.compile(
    r"^(?:[A-Za-z]{1,16}\s+\d+\s*(?:[A-Za-z]{1,16}\s+){0,2}[:\-]\s*|\[\d+\]\s*|\d+[.)]\s*)"
)
FAST_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
ABBREV_ENDINGS = ("Dr.", "Mr.", "Ms.", "Mrs.", "Prof.", "St.", "vs.", "Jr.", "Sr.", "e.g.", "i.e.")
HAS_DIGIT_RE = re.compile(r"\d")


def estimate_tokens(text: str, chars_per_token: float = 3.5) -> int:
    """Conservative stdlib token count estimator for prose, code, and JSON."""
    if not text:
        return 0
    return max(1, int(math.ceil(len(text) / max(chars_per_token, 1.0))))


def estimate_json_tokens(obj: Any, chars_per_token: float = 3.5) -> int:
    """Estimate token cost of a JSON structure (e.g. OpenAI tool schemas)."""
    if not obj:
        return 0
    try:
        serialized = json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
    except Exception:
        serialized = str(obj)
    return estimate_tokens(serialized, chars_per_token=chars_per_token)


def extract_text_from_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(parts)
    return ""


def message_char_len(msg: Dict[str, Any]) -> int:
    n = len(extract_text_from_content(msg.get("content", "")))
    tcalls = msg.get("tool_calls")
    if isinstance(tcalls, list):
        for tc in tcalls:
            if isinstance(tc, dict):
                fn = tc.get("function") or {}
                n += len(str(fn.get("name") or "")) + len(str(fn.get("arguments") or "")) + 24
    return n


def estimate_messages_tokens(messages: Sequence[Dict[str, Any]], chars_per_token: float = 3.5) -> int:
    """Estimate total input tokens for an OpenAI messages array (including chat framing)."""
    total = 3  # assistant priming overhead
    for m in messages:
        total += 6  # role + message delimiter overhead
        total += estimate_tokens(extract_text_from_content(m.get("content", "")), chars_per_token)
        tcalls = m.get("tool_calls")
        if isinstance(tcalls, list):
            for tc in tcalls:
                if isinstance(tc, dict):
                    fn = tc.get("function") or {}
                    total += 8 + estimate_tokens(str(fn.get("name") or ""), chars_per_token)
                    total += estimate_tokens(str(fn.get("arguments") or ""), chars_per_token)
    return total


def light_stem(word: str) -> Optional[str]:
    """Lightweight stdlib English stemmer for lexical/paraphrase resilience.

    Returns a normalized root only for pure alphabetic tokens of length >= 5
    when a productive suffix is stripped. Never mutates identifiers or numbers.
    """
    if len(word) < 5 or not word.isalpha():
        return None
    w = word.lower()
    if w.endswith("ies") and len(w) >= 5:
        stem = w[:-3] + "y"
    elif w.endswith("ied") and len(w) >= 5:
        stem = w[:-3] + "y"
    elif w.endswith("ation") and len(w) >= 8:
        stem = w[:-5]
    elif w.endswith("tion") and len(w) >= 7:
        stem = w[:-4]
    elif w.endswith("ment") and len(w) >= 7:
        stem = w[:-4]
    elif w.endswith("ness") and len(w) >= 7:
        stem = w[:-4]
    elif w.endswith("ing") and len(w) >= 6:
        stem = w[:-3]
        if len(stem) >= 4 and stem[-1] == stem[-2] and stem[-1] not in "lsz":
            stem = stem[:-1]
    elif w.endswith("ed") and len(w) >= 5:
        stem = w[:-2]
        if len(stem) >= 4 and stem[-1] == stem[-2] and stem[-1] not in "lsz":
            stem = stem[:-1]
    elif w.endswith("es") and len(w) >= 5:
        stem = w[:-2]
    elif w.endswith("ly") and len(w) >= 6:
        stem = w[:-2]
    elif w.endswith("er") and len(w) >= 6:
        stem = w[:-2]
    elif w.endswith("s") and not w.endswith("ss") and len(w) >= 5:
        stem = w[:-1]
    else:
        return None
    if len(stem) >= 4 and stem.endswith("e") and not stem.endswith(("ee", "ie")):
        # Normalize silent trailing 'e' so configure/configured/configuration share 'configur'
        if len(stem) >= 5:
            stem = stem[:-1]
    if len(stem) < 4 or stem == w:
        return None
    return stem


def extract_terms(text: str, keep_short_codes: bool = False) -> List[str]:
    out: List[str] = []
    stops = STOPWORDS
    has_digit = HAS_DIGIT_RE.search
    for raw in WORD_RE.findall(text):
        clean = raw.strip(".,'\"-:;()[]{}<>!?/")
        if not clean:
            continue
        low = clean.lower()
        is_code = (
            bool(has_digit(clean))
            or "_" in clean
            or ("-" in clean and len(clean) >= 4)
            or (clean.isupper() and len(clean) >= 2)
        )
        if is_code:
            if len(low) >= 2 or (keep_short_codes and len(low) >= 1):
                out.append(low)
                if "-" in low or "_" in low or "/" in low:
                    for part in re.split(r"[-_/]", low):
                        if len(part) >= 2 and part not in stops:
                            out.append(part)
            continue
        if len(low) < 2 or low in stops:
            continue
        out.append(low)
    return out


def extract_stems(terms: Sequence[str]) -> Set[str]:
    """Return auxiliary `~stem` tokens for alphabetic content words."""
    stems: Set[str] = set()
    for t in terms:
        if len(t) >= 5 and t.isalpha():
            st = light_stem(t)
            if st:
                stems.add(f"~{st}")
            elif len(t) >= 5 and t.endswith("e") and not t.endswith(("ee", "ie")):
                stems.add(f"~{t[:-1]}")
            else:
                stems.add(f"~{t}")
    return stems


def extract_entity_terms(text: str) -> Set[str]:
    """Non-numeric semantic entity terms used for update/retirement matching."""
    terms: Set[str] = set()
    for t in extract_terms(text):
        if len(t) >= 3 and not t[0].isdigit() and not re.fullmatch(r"[\d,.$:%/\-]+", t):
            if t not in UPDATE_NOISE_TERMS:
                terms.add(t)
    return terms


def extract_entity_sig(text: str) -> Optional[str]:
    """Deterministic key signature for explicit variable assignments or config keys."""
    m = ASSIGN_RE.search(text)
    if m:
        return f"var:{m.group(1).lower()}"
    if len(text) <= 220:
        km = KV_CONFIG_RE.match(text.strip())
        if km:
            key = km.group(1).lower()
            if key not in STOPWORDS and len(key) >= 3:
                return f"kv:{key}"
    return None


def extract_payload_sig(text: str) -> str:
    """Signature of numeric/code values in a statement, used to detect value changes."""
    cleaned = GENERIC_LINE_PREFIX_RE.sub("", text)
    vals = sorted(set(v.lower() for v in VALUE_TOKEN_RE.findall(cleaned)))
    return "|".join(vals)


def extract_query_proper_terms(query: str) -> Set[str]:
    """Extract capitalized proper-noun / named-entity terms from a query for rarity boost."""
    out: Set[str] = set()
    tokens = list(re.finditer(r"\b([A-Z][a-zA-Z0-9_\-]{1,})\b", query))
    for i, m in enumerate(tokens):
        w = m.group(1)
        start = m.start()
        is_sent_start = start == 0 or bool(re.search(r"[.!?\n:]\s*$", query[:start]))
        low = w.lower()
        if low in STOPWORDS or low in {"question", "reply", "find", "list", "what", "which", "when", "where", "who", "how", "after", "based"}:
            continue
        next_adjacent = (i + 1 < len(tokens)) and (tokens[i + 1].start() - m.end() <= 2)
        if not is_sent_start or w.isupper() or next_adjacent:
            out.add(low)
    return out


@dataclass
class OrbitalRecord:
    rec_id: int
    text: str
    preceding: str
    true_pos: int
    turn_idx: int
    role: str
    surprisal: float
    retired_by: Optional[int] = None
    is_summary: bool = False


@dataclass
class OrbitalConfig:
    # Surprisal write gate (bits of online information content)
    p90_ic_threshold: float = 8.2
    peak_ic_threshold: float = 10.6
    max_statement_chars: int = 460
    preceding_chars: int = 180
    # Retrieval budgets
    max_recall_records: int = 12
    max_recall_chars: int = 2600
    max_hop_depth: int = 5
    enable_freq_summary: bool = True
    freq_summary_top_k: int = 24
    ram_record_cache_limit: int = 512
    # Adaptive native-context & token budget controls
    chars_per_token: float = 3.5
    default_backend_context_tokens: int = 16384
    output_reserve_tokens: int = 1024
    adaptive_trigger_ratio: float = 0.65
    single_doc_trigger_tokens: int = 4096
    # Framing & verbatim window defaults
    anchor_chars: int = 400
    tail_chars: int = 900
    keep_recent_messages: int = 6
    recent_window_ratio: float = 0.35
    min_recent_tokens: int = 1024
    max_recent_tokens: int = 6000


class OrbitalMemoryStore:
    """Persistent SQLite-backed Orbital Memory store with online IC gating."""

    def __init__(self, cfg: OrbitalConfig, db_path: Path):
        self.cfg = cfg
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()

        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS records (
                rec_id INTEGER PRIMARY KEY AUTOINCREMENT,
                text TEXT NOT NULL,
                preceding TEXT NOT NULL,
                true_pos INTEGER NOT NULL,
                turn_idx INTEGER NOT NULL,
                role TEXT NOT NULL,
                surprisal REAL NOT NULL,
                retired_by INTEGER,
                is_summary INTEGER NOT NULL DEFAULT 0,
                text_hash BLOB NOT NULL
            )
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS meta (
                k TEXT PRIMARY KEY,
                v TEXT NOT NULL
            )
            """
        )
        self.conn.commit()

        # In-RAM compact inverted index (exact terms + auxiliary morphological stems)
        self.postings: Dict[str, List[int]] = defaultdict(list)
        self.stem_postings: Dict[str, List[int]] = defaultdict(list)
        self.rec_meta: Dict[int, Tuple[int, int, Optional[int], bool, float, str]] = {}
        self.rec_terms: Dict[int, Set[str]] = {}
        self.rec_entity_terms: Dict[int, Set[str]] = {}
        self.rec_payload_sig: Dict[int, str] = {}
        self.active_by_sig: Dict[str, int] = {}
        self.hot_cache: Dict[int, OrbitalRecord] = {}
        self.seen_text_hashes: Set[bytes] = set()
        self.ingested_turn_keys: Set[str] = set()
        self.turn_fingerprints: Dict[int, str] = {}

        # Online corpus-adaptive statistical surprisal model
        self.ic_counts: Counter[str] = Counter({w: 25 for w in COMMON_PRIOR})
        self.ic_total: int = 25 * len(COMMON_PRIOR)

        # Streaming content-word frequency counter (§3.5)
        self.word_freq: Counter[str] = Counter()
        self.freq_summary_id: Optional[int] = None
        self.total_records: int = 0
        self.next_pos: int = 0
        self.last_access: float = time.time()

        self._hydrate_from_disk()

    def _hydrate_from_disk(self) -> None:
        """Reload compact index from an existing SQLite DB on startup."""
        rows = self.conn.execute(
            "SELECT rec_id, text, preceding, true_pos, turn_idx, role, surprisal, retired_by, is_summary, text_hash "
            "FROM records ORDER BY rec_id ASC"
        ).fetchall()
        for row in rows:
            rec_id, text, _prec, tpos, tidx, role, surp, retired_by, is_sum, thash = row
            is_sum_b = bool(is_sum)
            self.total_records += 1
            self.next_pos = max(self.next_pos, tpos + max(len(text) // 4, 1))
            self.seen_text_hashes.add(bytes(thash))
            self.rec_meta[rec_id] = (tpos, tidx, retired_by, is_sum_b, surp, role)
            term_list = extract_terms(text)
            terms = set(term_list)
            if is_sum_b:
                terms.update({"common", "frequent", "words", "most", "top", "count", "frequency"})
                self.freq_summary_id = rec_id
            self.rec_terms[rec_id] = terms
            for t in terms:
                self.postings[t].append(rec_id)
            if not is_sum_b:
                for st in extract_stems(term_list):
                    self.stem_postings[st].append(rec_id)
                ent = extract_entity_terms(text)
                self.rec_entity_terms[rec_id] = ent
                self.rec_payload_sig[rec_id] = extract_payload_sig(text)
                if retired_by is None:
                    sig = extract_entity_sig(text)
                    if sig:
                        self.active_by_sig[sig] = rec_id

        meta_rows = dict(self.conn.execute("SELECT k, v FROM meta").fetchall())
        if "ingested_turn_keys" in meta_rows:
            self.ingested_turn_keys = set(json.loads(meta_rows["ingested_turn_keys"]))
        if "turn_fingerprints" in meta_rows:
            raw_fps = json.loads(meta_rows["turn_fingerprints"])
            self.turn_fingerprints = {int(k): str(v) for k, v in raw_fps.items()}
        if "word_freq" in meta_rows:
            self.word_freq = Counter(json.loads(meta_rows["word_freq"]))

    def matches_turn_prefix(self, convo_fingerprints: Sequence[str]) -> bool:
        """Return True iff every previously recorded turn in this store matches the incoming conversation."""
        with self.lock:
            if not self.turn_fingerprints:
                return True
            n_in = len(convo_fingerprints)
            for tidx, stored_fp in self.turn_fingerprints.items():
                if tidx < 0 or tidx >= n_in:
                    return False
                if convo_fingerprints[tidx] != stored_fp:
                    return False
            return True

    def record_turn_fingerprint(self, turn_idx: int, fingerprint: str) -> None:
        with self.lock:
            if self.turn_fingerprints.get(turn_idx) == fingerprint:
                return
            self.turn_fingerprints[turn_idx] = fingerprint
            self.conn.execute(
                "INSERT OR REPLACE INTO meta (k, v) VALUES (?, ?)",
                ("turn_fingerprints", json.dumps({str(k): v for k, v in self.turn_fingerprints.items()})),
            )
            self.conn.commit()

    def close(self) -> None:
        with self.lock:
            self.conn.close()

    def clear(self) -> None:
        with self.lock:
            self.conn.execute("DELETE FROM records")
            self.conn.execute("DELETE FROM meta")
            self.conn.commit()
            self.postings.clear()
            self.stem_postings.clear()
            self.rec_meta.clear()
            self.rec_terms.clear()
            self.rec_entity_terms.clear()
            self.rec_payload_sig.clear()
            self.active_by_sig.clear()
            self.hot_cache.clear()
            self.seen_text_hashes.clear()
            self.ingested_turn_keys.clear()
            self.turn_fingerprints.clear()
            self.ic_counts = Counter({w: 25 for w in COMMON_PRIOR})
            self.ic_total = 25 * len(COMMON_PRIOR)
            self.word_freq.clear()
            self.freq_summary_id = None
            self.total_records = 0
            self.next_pos = 0

    def _split_statements(self, text: str) -> List[Tuple[str, str]]:
        """Line + sentence splitter preserving common abbreviations."""
        max_c = self.cfg.max_statement_chars
        units: List[Tuple[str, str]] = []
        split_sent = FAST_SENT_SPLIT_RE.split
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if ". " not in line and "! " not in line and "? " not in line:
                raw_sents = [line]
            else:
                parts = split_sent(line)
                raw_sents = []
                for p in parts:
                    p = p.strip()
                    if not p:
                        continue
                    if raw_sents and raw_sents[-1].endswith(ABBREV_ENDINGS):
                        raw_sents[-1] = raw_sents[-1] + " " + p
                    else:
                        raw_sents.append(p)
            for part in raw_sents:
                if len(part) <= max_c:
                    units.append((part, ""))
                else:
                    for i in range(0, len(part), max_c):
                        chunk = part[i : i + max_c].strip()
                        if chunk:
                            units.append((chunk, ""))
        return units

    def _score_online_ic(self, stmt: str) -> Tuple[float, float]:
        """Compute online information-content surprisal (p90, peak) in bits & update counts."""
        cleaned = GENERIC_LINE_PREFIX_RE.sub("", stmt)
        ic_counts = self.ic_counts
        denom = float(self.ic_total + 1.0)
        log2 = math.log2
        has_digit = HAS_DIGIT_RE.search
        ics: List[float] = []
        toks: List[str] = []
        for raw in WORD_RE.findall(cleaned):
            t = raw.strip(".,'\"-:;()[]{}<>!?/").lower()
            if not t:
                continue
            toks.append(t)
            c = ic_counts.get(t, 0)
            ic = -log2((c + 0.5) / denom)
            tlen = len(t)
            if tlen >= 3 and has_digit(t):
                ic += 2.2
            elif "_" in t or (tlen >= 5 and "-" in t):
                ic += 1.6
            ics.append(ic)
        if not ics:
            return 0.0, 0.0
        for t in toks:
            ic_counts[t] = ic_counts.get(t, 0) + 1
        self.ic_total += len(toks)
        ics.sort()
        return ics[int(0.90 * (len(ics) - 1))], ics[-1]

    def _passes_write_gate(self, stmt: str, p90_ic: float, peak_ic: float, force: bool = False) -> bool:
        """Domain-general write gate combining statistical surprisal with structural syntax."""
        if force:
            return True
        if len(stmt) < 6:
            return False
        # Structural syntax: variable assignments, code definitions, config key/value pairs
        if ASSIGN_RE.search(stmt) or CODE_DEF_RE.search(stmt):
            return True
        if KV_CONFIG_RE.search(stmt) and len(stmt) <= 260 and (VALUE_TOKEN_RE.search(stmt) or "/" in stmt):
            return True
        # Explicit state updates carrying concrete values or named entities
        if UPDATE_CUE_RE.search(stmt) and (
            VALUE_TOKEN_RE.search(stmt) or PROPER_PAIR_RE.search(stmt) or '"' in stmt or "'" in stmt
        ):
            return True
        # Statistical surprisal (novel identifiers, numbers, named entities, domain terminology)
        if peak_ic >= self.cfg.peak_ic_threshold:
            return True
        if p90_ic >= self.cfg.p90_ic_threshold:
            return True
        return False

    def _link_retirements(self, rec_id: int, stmt: str, ent_terms: Set[str], payload_sig: str) -> None:
        """Detect superseded facts, configs, or reassigned variables via O(1) postings lookup."""
        # 1. Exact deterministic signature (variable reassignment or structured config key)
        sig = extract_entity_sig(stmt)
        if sig is not None:
            prev_id = self.active_by_sig.get(sig)
            if prev_id is not None and prev_id != rec_id:
                prev_payload = self.rec_payload_sig.get(prev_id, "")
                if not payload_sig or not prev_payload or prev_payload != payload_sig:
                    self._retire_record(prev_id, rec_id)
            self.active_by_sig[sig] = rec_id
            return

        # 2. Natural-language state change: require an explicit update cue and NO additive cue
        # so multi-value / additive statements never falsely retire sibling facts.
        if not payload_sig or len(ent_terms) < 2:
            return
        if not UPDATE_CUE_RE.search(stmt) or ADDITIVE_CUE_RE.search(stmt):
            return

        cand_hits: Dict[int, int] = defaultdict(int)
        postings = self.postings
        for t in ent_terms:
            p = postings.get(t)
            if not p or len(p) > 40:
                continue
            for cid in p:
                if cid != rec_id:
                    cand_hits[cid] += 1

        # Also check morphological stem matches if exact overlap < 2
        if not any(v >= 2 for v in cand_hits.values()):
            for st in extract_stems(list(ent_terms)):
                sp = self.stem_postings.get(st)
                if not sp or len(sp) > 40:
                    continue
                for cid in sp:
                    if cid != rec_id:
                        cand_hits[cid] += 1

        best_prev: Optional[int] = None
        best_score = 0
        for cid, shared_n in cand_hits.items():
            if shared_n < 2:
                continue
            c_meta = self.rec_meta.get(cid)
            if c_meta is None or c_meta[2] is not None:
                continue
            cand_payload = self.rec_payload_sig.get(cid, "")
            if cand_payload and cand_payload != payload_sig:
                if shared_n > best_score or (shared_n == best_score and (best_prev is None or cid > best_prev)):
                    best_score = shared_n
                    best_prev = cid

        if best_prev is not None:
            self._retire_record(best_prev, rec_id)

    def _retire_record(self, prev_id: int, new_rec_id: int) -> None:
        self.conn.execute("UPDATE records SET retired_by = ? WHERE rec_id = ?", (new_rec_id, prev_id))
        p_pos, p_turn, _, p_sum, p_surp, p_role = self.rec_meta[prev_id]
        self.rec_meta[prev_id] = (p_pos, p_turn, new_rec_id, p_sum, p_surp, p_role)
        if prev_id in self.hot_cache:
            self.hot_cache[prev_id].retired_by = new_rec_id

    def ingest_text(
        self,
        text: str,
        turn_idx: int,
        role: str = "user",
        turn_key: Optional[str] = None,
        update_word_freq: bool = True,
        force_write_all: bool = False,
    ) -> int:
        """Ingest a text block or conversation turn into SQLite Orbital Memory."""
        with self.lock:
            self.last_access = time.time()
            if turn_key is not None and turn_key in self.ingested_turn_keys:
                return 0

            if update_word_freq:
                for w in ALPHA_WORD_RE.findall(text):
                    lw = w.lower()
                    if lw not in STOPWORDS:
                        self.word_freq[lw] += 1

            units = self._split_statements(text)
            written = 0
            seen_hashes = self.seen_text_hashes
            strip_prefix = GENERIC_LINE_PREFIX_RE.sub
            for stmt, prec in units:
                est_tokens = max(len(stmt) >> 2, 1)
                cur_pos = self.next_pos
                self.next_pos += est_tokens

                dedup_body = strip_prefix("", stmt)
                h = dedup_body.encode("utf-8", errors="ignore")
                if len(h) > 16:
                    h = hashlib.blake2b(h, digest_size=8).digest()
                if h in seen_hashes:
                    self.ic_total += est_tokens
                    continue

                p90_ic, peak_ic = self._score_online_ic(stmt)
                if not self._passes_write_gate(stmt, p90_ic, peak_ic, force=force_write_all):
                    seen_hashes.add(h)
                    continue

                seen_hashes.add(h)
                rec_id = self._insert_record(stmt, prec, cur_pos, turn_idx, role, p90_ic, False, h)
                written += 1

                ent_terms = extract_entity_terms(stmt)
                payload_sig = extract_payload_sig(stmt)
                self.rec_entity_terms[rec_id] = ent_terms
                self.rec_payload_sig[rec_id] = payload_sig
                self._link_retirements(rec_id, stmt, ent_terms, payload_sig)

            if turn_key is not None:
                self.ingested_turn_keys.add(turn_key)
                self.conn.execute(
                    "INSERT OR REPLACE INTO meta (k, v) VALUES (?, ?)",
                    ("ingested_turn_keys", json.dumps(list(self.ingested_turn_keys)[-5000:])),
                )
            if update_word_freq and self.word_freq:
                top_wf = dict(self.word_freq.most_common(500))
                self.conn.execute(
                    "INSERT OR REPLACE INTO meta (k, v) VALUES (?, ?)",
                    ("word_freq", json.dumps(top_wf)),
                )
            self.conn.commit()
            return written

    def refresh_frequency_summary(self, turn_idx: int) -> Optional[int]:
        """Update §3.5 whole-corpus word-frequency summary record."""
        with self.lock:
            if not self.cfg.enable_freq_summary or not self.word_freq:
                return None
            top = self.word_freq.most_common(self.cfg.freq_summary_top_k)
            summary_lines = ", ".join(f"{w} ({c})" for w, c in top)
            text = (
                "Whole-document word frequency count across the indexed corpus "
                f"(top content words in descending order): {summary_lines}."
            )
            if self.freq_summary_id is not None:
                self.conn.execute(
                    "UPDATE records SET text = ?, true_pos = ? WHERE rec_id = ?",
                    (text, self.next_pos, self.freq_summary_id),
                )
                if self.freq_summary_id in self.hot_cache:
                    self.hot_cache[self.freq_summary_id].text = text
                    self.hot_cache[self.freq_summary_id].true_pos = self.next_pos
                self.conn.commit()
                return self.freq_summary_id
            h = hashlib.blake2b(b"__freq_summary__", digest_size=8).digest()
            rec_id = self._insert_record(text, "", self.next_pos, turn_idx, "system", 12.0, True, h)
            self.freq_summary_id = rec_id
            self.conn.commit()
            return rec_id

    def _insert_record(
        self,
        text: str,
        preceding: str,
        true_pos: int,
        turn_idx: int,
        role: str,
        surprisal: float,
        is_summary: bool,
        text_hash: bytes,
    ) -> int:
        cur = self.conn.execute(
            "INSERT INTO records (text, preceding, true_pos, turn_idx, role, surprisal, is_summary, text_hash) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (text, preceding, int(true_pos), int(turn_idx), role, float(surprisal), int(is_summary), text_hash),
        )
        rec_id = int(cur.lastrowid)
        self.total_records += 1
        self.rec_meta[rec_id] = (true_pos, turn_idx, None, is_summary, surprisal, role)

        term_list = extract_terms(text)
        terms = set(term_list)
        if is_summary:
            terms.update({"common", "frequent", "words", "most", "top", "count", "frequency"})
        self.rec_terms[rec_id] = terms
        for t in terms:
            self.postings[t].append(rec_id)
        if not is_summary:
            for st in extract_stems(term_list):
                self.stem_postings[st].append(rec_id)

        rec = OrbitalRecord(rec_id, text, preceding, true_pos, turn_idx, role, surprisal, None, is_summary)
        self.hot_cache[rec_id] = rec
        if len(self.hot_cache) > self.cfg.ram_record_cache_limit:
            oldest = next(iter(self.hot_cache))
            del self.hot_cache[oldest]
        return rec_id

    def fetch_record(self, rec_id: int) -> OrbitalRecord:
        with self.lock:
            if rec_id in self.hot_cache:
                return self.hot_cache[rec_id]
            row = self.conn.execute(
                "SELECT rec_id, text, preceding, true_pos, turn_idx, role, surprisal, retired_by, is_summary "
                "FROM records WHERE rec_id = ?",
                (rec_id,),
            ).fetchone()
            rec = OrbitalRecord(
                rec_id=row[0],
                text=row[1],
                preceding=row[2],
                true_pos=row[3],
                turn_idx=row[4],
                role=row[5],
                surprisal=row[6],
                retired_by=row[7],
                is_summary=bool(row[8]),
            )
            self.hot_cache[rec_id] = rec
            if len(self.hot_cache) > self.cfg.ram_record_cache_limit:
                oldest = next(iter(self.hot_cache))
                del self.hot_cache[oldest]
            return rec

    def select(
        self,
        query: str,
        max_records: Optional[int] = None,
        max_chars: Optional[int] = None,
        exclude_turn_gte: Optional[int] = None,
    ) -> List[OrbitalRecord]:
        """Select highest-relevance records via IDF + morphological stems + multi-hop expansion."""
        with self.lock:
            self.last_access = time.time()
            if self.total_records == 0:
                return []

            limit = max_records if max_records is not None else self.cfg.max_recall_records
            char_budget = max_chars if max_chars is not None else self.cfg.max_recall_chars
            if limit <= 0 or char_budget <= 0:
                return []

            q_low = query.lower()

            # 1. Whole-corpus frequency summary shortcut (§3.5)
            if self.cfg.enable_freq_summary and FREQ_Q_RE.search(q_low):
                if self.freq_summary_id is not None:
                    return [self.fetch_record(self.freq_summary_id)]

            q_term_list = extract_terms(query, keep_short_codes=True)
            q_terms = set(q_term_list)
            if not q_terms:
                return []
            q_proper = extract_query_proper_terms(query)

            N = max(self.total_records, 1)
            scores: Dict[int, float] = defaultdict(float)
            term_hits: Dict[int, int] = defaultdict(int)
            exact_hit_rids_by_stem: Dict[str, Set[int]] = defaultdict(set)

            # Exact term postings
            for term in q_terms:
                posting = self.postings.get(term)
                if not posting:
                    continue
                df = len(posting)
                idf = math.log((N + 1.0) / (df + 0.5)) + 0.5
                weight = idf ** 1.45
                is_rare_code = any(ch.isdigit() for ch in term) or "_" in term or ("-" in term and len(term) >= 4)
                if is_rare_code:
                    weight *= 2.2
                if term in q_proper:
                    weight *= 1.85
                if df <= 3:
                    weight *= 1.55
                term_stems = extract_stems([term])
                for rid in posting:
                    _tpos, tidx, _retired_by, is_sum, _surp, _ = self.rec_meta[rid]
                    if is_sum:
                        continue
                    if exclude_turn_gte is not None and tidx >= exclude_turn_gte:
                        continue
                    scores[rid] += weight
                    term_hits[rid] += 1
                    for st in term_stems:
                        exact_hit_rids_by_stem[st].add(rid)

            # Morphological stem fallback (discounted so exact lexical matches always lead)
            for st in extract_stems(q_term_list):
                sposting = self.stem_postings.get(st)
                if not sposting:
                    continue
                df = len(sposting)
                idf = math.log((N + 1.0) / (df + 0.5)) + 0.5
                weight = (idf ** 1.35) * 0.65
                if df <= 3:
                    weight *= 1.3
                already_exact = exact_hit_rids_by_stem.get(st, set())
                for rid in sposting:
                    if rid in already_exact:
                        continue
                    _tpos, tidx, _retired_by, is_sum, _surp, _ = self.rec_meta[rid]
                    if is_sum:
                        continue
                    if exclude_turn_gte is not None and tidx >= exclude_turn_gte:
                        continue
                    scores[rid] += weight
                    term_hits[rid] += 1

            if not scores:
                return []

            max_pos = max((m[0] for m in self.rec_meta.values()), default=1) or 1
            wants_history = bool(HISTORY_Q_RE.search(q_low))
            n_q = max(len(q_terms), 1)
            for rid in list(scores.keys()):
                tpos, _tidx, retired_by, _, _surp, _ = self.rec_meta[rid]
                cov = min(1.0, term_hits[rid] / n_q)
                scores[rid] *= (1.0 + 0.65 * cov)
                scores[rid] += 0.12 * (tpos / max_pos)
                if retired_by is not None and not wants_history:
                    scores[rid] *= 0.80
                elif retired_by is not None and wants_history:
                    scores[rid] *= 1.15

            ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
            picked_ids: List[int] = []
            picked_set: Set[int] = set()

            retires_from: Dict[int, List[int]] = defaultdict(list)
            for rid, meta in self.rec_meta.items():
                if meta[2] is not None:
                    retires_from[meta[2]].append(rid)

            seed_cap = max(3, min(4, max(1, limit // 3)))
            for rid, _ in ranked[:seed_cap]:
                if rid not in picked_set and len(picked_ids) < limit:
                    picked_ids.append(rid)
                    picked_set.add(rid)
                # Pull superseding update chain for any picked retired record
                cur = rid
                hop_guard = 0
                while hop_guard < 4:
                    hop_guard += 1
                    nxt = self.rec_meta[cur][2]
                    if nxt is None or nxt in picked_set or len(picked_ids) >= limit:
                        break
                    if exclude_turn_gte is not None and self.rec_meta[nxt][1] >= exclude_turn_gte:
                        break
                    picked_ids.append(nxt)
                    picked_set.add(nxt)
                    cur = nxt
                if wants_history:
                    for prev in retires_from.get(rid, []):
                        if prev not in picked_set and len(picked_ids) < limit:
                            picked_ids.append(prev)
                            picked_set.add(prev)

            # Multi-hop entity & variable-chain expansion (§3.4)
            frontier = list(picked_ids)
            for _ in range(self.cfg.max_hop_depth):
                if len(picked_ids) >= limit or not frontier:
                    break
                next_frontier: List[int] = []
                for rid in frontier:
                    rec = self.fetch_record(rid)
                    bridge_terms: Set[str] = set()
                    for m in ASSIGN_RE.finditer(rec.text):
                        bridge_terms.add(m.group(1).lower())
                        bridge_terms.add(m.group(2).lower())
                    for t in self.rec_terms.get(rid, ()):
                        if t.isdigit() and len(t) <= 3:
                            continue
                        plen = len(self.postings.get(t, ()))
                        if 1 < plen <= max(16, N // 15):
                            bridge_terms.add(t)
                    hop_scores: Dict[int, float] = defaultdict(float)
                    for bt in bridge_terms:
                        p = self.postings.get(bt)
                        if not p or len(p) > max(40, N // 5):
                            continue
                        df = len(p)
                        idf = math.log((N + 1.0) / (df + 0.5)) + 0.5
                        w = idf ** 1.65
                        if "_" in bt or HAS_DIGIT_RE.search(bt):
                            w *= 2.5
                        if df <= 3:
                            w *= 3.0
                        for cand in p:
                            if cand in picked_set:
                                continue
                            _c_pos, c_turn, _, c_sum, _, _ = self.rec_meta[cand]
                            if c_sum:
                                continue
                            if exclude_turn_gte is not None and c_turn >= exclude_turn_gte:
                                continue
                            hop_scores[cand] += w
                    for cand, _ in sorted(hop_scores.items(), key=lambda x: x[1], reverse=True)[:2]:
                        if len(picked_ids) >= limit:
                            break
                        picked_ids.append(cand)
                        picked_set.add(cand)
                        next_frontier.append(cand)
                frontier = next_frontier

            # Fill remaining slots from original ranked seeds
            for rid, _ in ranked:
                if len(picked_ids) >= limit:
                    break
                if rid not in picked_set:
                    picked_ids.append(rid)
                    picked_set.add(rid)

            records = [self.fetch_record(rid) for rid in picked_ids]
            records.sort(key=lambda r: (r.true_pos, r.rec_id))

            kept: List[OrbitalRecord] = []
            used_chars = 0
            for rec in records:
                add_len = len(rec.text) + 48
                if kept and used_chars + add_len > char_budget:
                    continue
                kept.append(rec)
                used_chars += add_len
            return kept

    def format_recall_block(
        self,
        records: List[OrbitalRecord],
        mode: str = "document",
        total_pos: Optional[int] = None,
    ) -> str:
        """Render recalled records with explicit chronological & retirement annotations."""
        if not records:
            return ""
        supersedes_map: Dict[int, List[int]] = defaultdict(list)
        id_to_turn: Dict[int, int] = {}
        for r in records:
            id_to_turn[r.rec_id] = r.turn_idx
            if r.retired_by is not None:
                supersedes_map[r.retired_by].append(r.rec_id)

        denom = max(total_pos or self.next_pos, 1)
        lines = [
            "[ORBITAL MEMORY — Recalled facts in chronological order; UPDATED supersedes SUPERSEDED unless history is asked.]"
        ]
        for r in records:
            tags: List[str] = []
            if mode == "multiturn":
                tags.append(f"Turn {r.turn_idx + 1} · {r.role}")
            else:
                pct = min(99, max(1, int(round(100.0 * r.true_pos / denom))))
                tags.append(f"pos {pct}% · #{r.rec_id}")
            if r.retired_by is not None:
                rep_turn = self.rec_meta.get(r.retired_by, (0, 0, None, False, 0.0, ""))[1]
                if mode == "multiturn":
                    tags.append(f"SUPERSEDED by Turn {rep_turn + 1}")
                else:
                    tags.append(f"SUPERSEDED by #{r.retired_by}")
            elif r.rec_id in supersedes_map:
                old_ids = supersedes_map[r.rec_id]
                if mode == "multiturn":
                    old_turns = ", ".join(f"Turn {id_to_turn.get(oid, 0) + 1}" for oid in old_ids)
                    tags.append(f"UPDATED — supersedes {old_turns}")
                else:
                    old_str = ", ".join(f"#{oid}" for oid in old_ids)
                    tags.append(f"UPDATED — supersedes {old_str}")
            tag_str = " · ".join(tags)
            lines.append(f"- [{tag_str}] {r.text}")
        lines.append("[/ORBITAL MEMORY]")
        return "\n".join(lines)

    def storage_stats(self) -> Dict[str, Any]:
        with self.lock:
            disk_bytes = self.db_path.stat().st_size if self.db_path.exists() else 0
            postings_entries = sum(len(v) for v in self.postings.values()) + sum(len(v) for v in self.stem_postings.values())
            ram_bytes = (len(self.postings) + len(self.stem_postings)) * 64 + postings_entries * 8 + len(self.rec_meta) * 72
            hot_bytes = sum(len(r.text) + len(r.preceding) for r in self.hot_cache.values())
            return {
                "records": self.total_records,
                "disk_mb": round(disk_bytes / (1024 * 1024), 4),
                "ram_index_mb": round((ram_bytes + hot_bytes) / (1024 * 1024), 4),
                "ingested_turns": len(self.ingested_turn_keys),
            }


def message_ingest_text(msg: Dict[str, Any]) -> str:
    """Extract searchable text from a message, including concise tool_calls metadata."""
    parts: List[str] = []
    txt = extract_text_from_content(msg.get("content", ""))
    if txt:
        parts.append(txt)
    tcalls = msg.get("tool_calls")
    if isinstance(tcalls, list):
        for tc in tcalls:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") or {}
            name = fn.get("name") or tc.get("name") or "tool"
            args = str(fn.get("arguments") or "")
            if len(args) > 400:
                args = args[:400] + "..."
            parts.append(f"[tool_call {name}] {args}")
    return "\n".join(parts)


def group_convo_messages(convo_msgs: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """Group assistant(tool_calls) messages with all immediately following role='tool' responses."""
    groups: List[List[Dict[str, Any]]] = []
    i = 0
    n = len(convo_msgs)
    while i < n:
        m = convo_msgs[i]
        if m.get("role") == "assistant" and m.get("tool_calls"):
            grp = [m]
            i += 1
            while i < n and convo_msgs[i].get("role") == "tool":
                grp.append(convo_msgs[i])
                i += 1
            groups.append(grp)
        elif m.get("role") == "tool" and groups:
            groups[-1].append(m)
            i += 1
        else:
            groups.append([m])
            i += 1
    return groups


def prepend_text_to_message(msg: Dict[str, Any], prefix: str) -> Optional[Dict[str, Any]]:
    """Return a shallow copy of `msg` with `prefix` prepended to string or list content."""
    content = msg.get("content")
    if isinstance(content, str):
        copy = dict(msg)
        copy["content"] = prefix + "\n\n" + content
        return copy
    if isinstance(content, list):
        copy = dict(msg)
        new_blocks = list(content)
        for idx, item in enumerate(new_blocks):
            if isinstance(item, dict) and item.get("type") == "text":
                bcopy = dict(item)
                bcopy["text"] = prefix + "\n\n" + str(bcopy.get("text", ""))
                new_blocks[idx] = bcopy
                copy["content"] = new_blocks
                return copy
        copy["content"] = [{"type": "text", "text": prefix}] + new_blocks
        return copy
    return None


def split_long_document_message(text: str, anchor_chars: int = 400, tail_chars: int = 900) -> Tuple[str, str, str, str]:
    """Split a long single message into (anchor, middle_body, closing_tail, query_hint)."""
    n = len(text)
    if n <= anchor_chars + tail_chars + 200:
        return "", text, "", text[-1200:]

    a_end = anchor_chars
    nl = text.find("\n", anchor_chars, min(anchor_chars + 240, n))
    if nl != -1:
        a_end = nl + 1

    t_start = max(a_end, n - tail_chars)
    nl2 = text.rfind("\n", max(a_end, t_start - 300), t_start + 200)
    if nl2 != -1 and nl2 > a_end:
        t_start = nl2 + 1

    anchor = text[:a_end].strip()
    middle = text[a_end:t_start].strip()
    tail = text[t_start:].strip()

    paras = [p.strip() for p in re.split(r"\n\s*\n", tail) if p.strip()]
    q_parts: List[str] = []
    for p in reversed(paras):
        q_parts.append(p)
        if "?" in p or re.search(r"\b(question|what|which|when|where|who|how|find|list|extract|summarize|answer|return|give)\b", p, re.I):
            if sum(len(x) for x in q_parts) >= 80:
                break
        if sum(len(x) for x in q_parts) >= 900:
            break
    query_hint = "\n".join(reversed(q_parts)) if q_parts else tail[-800:]
    return anchor, middle, tail, query_hint


class OrbitalSessionManager:
    """Thread-safe pool of persistent SQLite OrbitalMemoryStore sessions."""

    def __init__(self, data_dir: Path, cfg: Optional[OrbitalConfig] = None, max_open_stores: int = 64):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.cfg = cfg or OrbitalConfig()
        self.max_open_stores = max_open_stores
        self._lock = threading.Lock()
        self._stores: Dict[str, OrbitalMemoryStore] = {}

    def close_all(self) -> None:
        with self._lock:
            for st in self._stores.values():
                st.close()
            self._stores.clear()

    def _safe_id(self, session_id: str) -> str:
        if (
            re.fullmatch(r"[A-Za-z0-9_.\-]{1,64}", session_id)
            and not session_id.startswith(".")
            and ".." not in session_id
        ):
            return session_id
        return hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:24]

    def _apply_namespace(self, session_id: str, namespace: Optional[str]) -> str:
        safe = self._safe_id(session_id)
        if not namespace:
            return safe
        ns_hash = hashlib.sha256(namespace.encode("utf-8")).hexdigest()[:12]
        scoped = f"ns-{ns_hash}-{safe}"
        return scoped if len(scoped) <= 64 else f"ns-{ns_hash}-{hashlib.sha256(scoped.encode('utf-8')).hexdigest()[:24]}"

    def get_store(self, session_id: str, namespace: Optional[str] = None) -> OrbitalMemoryStore:
        sid = self._apply_namespace(session_id, namespace)
        with self._lock:
            if sid in self._stores:
                store = self._stores[sid]
                store.last_access = time.time()
                return store
            if len(self._stores) >= self.max_open_stores:
                lru_sid = min(self._stores, key=lambda k: self._stores[k].last_access)
                self._stores[lru_sid].close()
                del self._stores[lru_sid]
            db_path = self.data_dir / f"{sid}.sqlite"
            store = OrbitalMemoryStore(self.cfg, db_path)
            self._stores[sid] = store
            return store

    def derive_session_id(
        self,
        messages: List[Dict[str, Any]],
        explicit_id: Optional[str] = None,
        namespace: Optional[str] = None,
    ) -> str:
        if explicit_id:
            return self._apply_namespace(explicit_id, namespace)
        hasher = hashlib.sha256()
        if namespace:
            hasher.update(b"ns:")
            hasher.update(namespace.encode("utf-8", "ignore"))
            hasher.update(b"\x00")
        user_seen = 0
        asst_seen = 0
        for m in messages:
            role = str(m.get("role", ""))
            txt = message_ingest_text(m)
            if role == "system" and user_seen == 0 and asst_seen == 0:
                hasher.update(b"sys:")
                hasher.update(txt.encode("utf-8", "ignore"))
                hasher.update(b"\x00")
            elif role == "user" and user_seen < 3:
                hasher.update(f"u{user_seen}:".encode("ascii"))
                hasher.update(txt.encode("utf-8", "ignore"))
                hasher.update(b"\x00")
                user_seen += 1
            elif role == "assistant" and asst_seen < 2:
                hasher.update(f"a{asst_seen}:".encode("ascii"))
                hasher.update(txt.encode("utf-8", "ignore"))
                hasher.update(b"\x00")
                asst_seen += 1
            if user_seen >= 3 and asst_seen >= 2:
                break
        return self._apply_namespace(f"sess-{hasher.hexdigest()[:24]}", namespace)

    def reset_session(
        self,
        session_id: Optional[str] = None,
        reset_all: bool = False,
        namespace: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            if reset_all:
                count = 0
                for sid, st in list(self._stores.items()):
                    st.close()
                    del self._stores[sid]
                for p in self.data_dir.glob("*.sqlite*"):
                    p.unlink(missing_ok=True)
                    count += 1
                return {"reset": "all", "files_removed": count}
            if not session_id:
                return {"reset": "none"}
            sid = self._apply_namespace(session_id, namespace)
            if sid in self._stores:
                self._stores[sid].clear()
                return {"reset": sid, "cleared_open": True}
            for suffix in ("", "-wal", "-shm"):
                p = self.data_dir / f"{sid}.sqlite{suffix}"
                p.unlink(missing_ok=True)
            return {"reset": sid, "cleared_disk": True}

    def list_sessions(self) -> List[Dict[str, Any]]:
        with self._lock:
            out = []
            seen: Set[str] = set()
            for sid, st in self._stores.items():
                seen.add(sid)
                info = st.storage_stats()
                info["session_id"] = sid
                info["open"] = True
                info["last_access"] = round(st.last_access, 1)
                out.append(info)
            for p in sorted(self.data_dir.glob("*.sqlite")):
                sid = p.stem
                if sid in seen:
                    continue
                out.append({
                    "session_id": sid,
                    "open": False,
                    "disk_mb": round(p.stat().st_size / (1024 * 1024), 4),
                })
            return out

    def _compute_budgets(
        self,
        tools: Optional[List[Dict[str, Any]]],
        backend_context_tokens: Optional[int],
        requested_max_tokens: Optional[int],
    ) -> Tuple[int, int, int, int, int]:
        """Compute (backend_ctx, output_reserve, tools_tokens, effective_input_budget, adaptive_trigger_tokens)."""
        cpt = self.cfg.chars_per_token
        backend_ctx = max(1024, int(backend_context_tokens or self.cfg.default_backend_context_tokens))
        tools_tokens = estimate_json_tokens(tools, chars_per_token=cpt) if tools else 0
        output_reserve = max(128, int(self.cfg.output_reserve_tokens))
        if requested_max_tokens is not None and requested_max_tokens > 0:
            # Respect requested output tokens up to 1/3 of backend window so input is never starved
            output_reserve = max(output_reserve, min(int(requested_max_tokens), backend_ctx // 3))
        effective_input_budget = max(512, backend_ctx - output_reserve - tools_tokens)
        adaptive_trigger_tokens = max(
            512,
            min(effective_input_budget, int(effective_input_budget * self.cfg.adaptive_trigger_ratio)),
        )
        return backend_ctx, output_reserve, tools_tokens, effective_input_budget, adaptive_trigger_tokens

    def _attach_recall_block(
        self,
        sys_msgs: List[Dict[str, Any]],
        recent_msgs: List[Dict[str, Any]],
        recall_block: str,
    ) -> List[Dict[str, Any]]:
        """Inject recall block before the latest user message to preserve upstream KV prefix caching."""
        out_messages: List[Dict[str, Any]] = list(sys_msgs)
        out_messages.extend(recent_msgs)
        if not recall_block or not out_messages:
            return out_messages
        for idx in range(len(out_messages) - 1, -1, -1):
            if out_messages[idx].get("role") == "user":
                updated = prepend_text_to_message(out_messages[idx], recall_block)
                if updated is not None:
                    out_messages[idx] = updated
                    return out_messages
        if sys_msgs:
            sidx = len(sys_msgs) - 1
            scontent = out_messages[sidx].get("content")
            if isinstance(scontent, str):
                s_copy = dict(out_messages[sidx])
                s_copy["content"] = scontent + "\n\n" + recall_block
                out_messages[sidx] = s_copy
                return out_messages
            out_messages.insert(len(sys_msgs), {"role": "system", "content": recall_block})
            return out_messages
        out_messages.insert(0, {"role": "system", "content": recall_block})
        return out_messages

    def rewrite_chat_messages(
        self,
        messages: List[Dict[str, Any]],
        session_id: Optional[str] = None,
        force: bool = False,
        max_recall: Optional[int] = None,
        has_tools: bool = False,
        tools: Optional[List[Dict[str, Any]]] = None,
        backend_context_tokens: Optional[int] = None,
        requested_max_tokens: Optional[int] = None,
        namespace: Optional[str] = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Adaptively compress long documents or conversations approaching backend context limits."""
        t0 = time.perf_counter()
        cpt = self.cfg.chars_per_token

        sys_msgs: List[Dict[str, Any]] = []
        convo_msgs: List[Dict[str, Any]] = []
        for m in messages:
            if m.get("role") == "system" and not convo_msgs:
                sys_msgs.append(m)
            else:
                convo_msgs.append(m)

        is_agentic = bool(has_tools or tools) or any(
            m.get("role") == "tool" or bool(m.get("tool_calls")) for m in convo_msgs
        )
        orig_chars = sum(message_char_len(m) for m in messages)
        est_orig_tokens = estimate_messages_tokens(messages, chars_per_token=cpt)

        backend_ctx, output_reserve, tools_tokens, effective_input_budget, adaptive_trigger_tokens = (
            self._compute_budgets(tools, backend_context_tokens, requested_max_tokens)
        )

        # Single-document trigger (allows fast compression of pasted 16K-1M docs even on large-context engines)
        if self.cfg.single_doc_trigger_tokens > 0:
            single_doc_thresh_tokens = min(effective_input_budget, self.cfg.single_doc_trigger_tokens)
        else:
            single_doc_thresh_tokens = adaptive_trigger_tokens

        is_single_doc_candidate = (
            len(convo_msgs) <= 2
            and not any(m.get("role") == "tool" or bool(m.get("tool_calls")) for m in convo_msgs)
        )
        has_huge_single_doc = is_single_doc_candidate and any(
            isinstance(m.get("content"), str)
            and estimate_tokens(m["content"], cpt) > single_doc_thresh_tokens
            for m in convo_msgs
        )

        needs_multiturn = (
            not is_single_doc_candidate
            and (est_orig_tokens > adaptive_trigger_tokens or est_orig_tokens > effective_input_budget)
        )
        # Also catch a single oversized user/tool turn in a multi-turn or 1-2 turn tool chat exceeding budget
        exceeds_budget = est_orig_tokens > effective_input_budget

        if not force and not has_huge_single_doc and not needs_multiturn and not exceeds_budget:
            return messages, {
                "active": False,
                "reason": "within_native_budget",
                "original_chars": orig_chars,
                "sent_chars": orig_chars,
                "estimated_original_tokens": est_orig_tokens,
                "estimated_sent_tokens": est_orig_tokens,
                "tools_tokens": tools_tokens,
                "backend_context_tokens": backend_ctx,
                "effective_input_budget": effective_input_budget,
                "adaptive_trigger_tokens": adaptive_trigger_tokens,
                "compression_ratio": 1.0,
                "budget_enforced": False,
                "proxy_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        sid = self.derive_session_id(messages, explicit_id=session_id, namespace=namespace)
        is_single_doc = is_single_doc_candidate and (has_huge_single_doc or force)
        if is_single_doc and not session_id:
            doc_txt = max((extract_text_from_content(m.get("content", "")) for m in convo_msgs), key=len, default="")
            doc_hash = hashlib.sha256(doc_txt.encode("utf-8", "ignore")).hexdigest()[:24]
            sid = self._apply_namespace(f"doc-{doc_hash}", namespace)

        store = self.get_store(sid)

        latest_user_txt = ""
        for m in reversed(convo_msgs):
            if m.get("role") == "user":
                latest_user_txt = extract_text_from_content(m.get("content", ""))
                break

        records_ingested = 0
        budget_enforced = False

        # Mode A: Single oversized document message (+ optional follow-up query)
        if is_single_doc:
            sys_tokens = estimate_messages_tokens(sys_msgs, cpt)
            doc_token_budget = max(256, effective_input_budget - sys_tokens - 32)
            doc_char_budget = int(doc_token_budget * cpt)
            recalled_all: List[OrbitalRecord] = []
            new_convo: List[Dict[str, Any]] = []

            for idx, m in enumerate(convo_msgs):
                content = m.get("content")
                if isinstance(content, str) and (
                    estimate_tokens(content, cpt) > single_doc_thresh_tokens
                    or estimate_tokens(content, cpt) > doc_token_budget
                    or (force and len(content) > self.cfg.anchor_chars + self.cfg.tail_chars + 200)
                ):
                    anchor_c = min(self.cfg.anchor_chars, max(160, doc_char_budget // 8))
                    tail_c = min(self.cfg.tail_chars, max(320, doc_char_budget // 3))
                    anchor, middle, tail, q_hint = split_long_document_message(
                        content, anchor_chars=anchor_c, tail_chars=tail_c
                    )
                    query = q_hint if idx == len(convo_msgs) - 1 else (latest_user_txt or q_hint)
                    tkey = f"doc:{idx}:{hashlib.blake2b(middle.encode('utf-8', 'ignore'), digest_size=12).hexdigest()}"
                    is_freq_q = bool(FREQ_Q_RE.search(query))

                    recall_char_cap = min(
                        self.cfg.max_recall_chars,
                        max(300, doc_char_budget - len(anchor) - len(tail) - 180),
                    )
                    if is_freq_q and store.cfg.enable_freq_summary:
                        with store.lock:
                            if f"wf:{tkey}" not in store.ingested_turn_keys:
                                stops = STOPWORDS
                                wf = store.word_freq
                                for w in ALPHA_WORD_RE.findall(content):
                                    lw = w.lower()
                                    if lw not in stops:
                                        wf[lw] += 1
                                store.ingested_turn_keys.add(f"wf:{tkey}")
                        store.refresh_frequency_summary(turn_idx=idx)
                        recalled = store.select(query, max_records=max_recall, max_chars=recall_char_cap)
                    else:
                        records_ingested += store.ingest_text(
                            middle,
                            turn_idx=idx,
                            role=m.get("role", "user"),
                            turn_key=tkey,
                            update_word_freq=False,
                        )
                        recalled = store.select(query, max_records=max_recall, max_chars=recall_char_cap)

                    recalled_all = recalled
                    recall_block = store.format_recall_block(recalled, mode="document")

                    parts = [p for p in (anchor, recall_block, tail) if p]
                    rewritten_text = "\n\n".join(parts)
                    if estimate_tokens(rewritten_text, cpt) > doc_token_budget:
                        budget_enforced = True
                        # Re-trim recall block if anchor+recall+tail still exceeds tight backend window
                        tight_recall_chars = max(0, doc_char_budget - len(anchor) - len(tail) - 200)
                        recalled = store.select(query, max_records=max_recall, max_chars=tight_recall_chars)
                        recalled_all = recalled
                        recall_block = store.format_recall_block(recalled, mode="document")
                        parts = [p for p in (anchor, recall_block, tail) if p]
                        rewritten_text = "\n\n".join(parts)
                        if estimate_tokens(rewritten_text, cpt) > doc_token_budget:
                            rewritten_text = rewritten_text[: max(256, doc_char_budget)]

                    m_copy = dict(m)
                    m_copy["content"] = rewritten_text
                    new_convo.append(m_copy)
                else:
                    new_convo.append(m)

            out_messages = sys_msgs + new_convo
            sent_chars = sum(message_char_len(m) for m in out_messages)
            est_sent_tokens = estimate_messages_tokens(out_messages, cpt)
            stats = store.storage_stats()
            return out_messages, {
                "active": True,
                "mode": "single_document",
                "reason": "single_document_compression",
                "session_id": sid,
                "original_chars": orig_chars,
                "sent_chars": sent_chars,
                "estimated_original_tokens": est_orig_tokens,
                "estimated_sent_tokens": est_sent_tokens,
                "tools_tokens": tools_tokens,
                "backend_context_tokens": backend_ctx,
                "effective_input_budget": effective_input_budget,
                "compression_ratio": round(orig_chars / max(sent_chars, 1), 2),
                "budget_enforced": budget_enforced,
                "records_ingested": records_ingested,
                "records_total": stats["records"],
                "recalled_count": len(recalled_all),
                "recalled_preview": [r.text[:140] for r in recalled_all[:6]],
                "disk_mb": stats["disk_mb"],
                "ram_index_mb": stats["ram_index_mb"],
                "proxy_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        # Mode B: Multi-turn / agentic conversation approaching or exceeding backend budget
        groups = group_convo_messages(convo_msgs)
        sys_tokens = estimate_messages_tokens(sys_msgs, cpt)
        recall_reserve_tokens = min(
            estimate_tokens("x" * self.cfg.max_recall_chars, cpt) + 64,
            max(256, effective_input_budget // 4),
        )
        available_recent_tokens = max(256, effective_input_budget - sys_tokens - recall_reserve_tokens)
        target_recent_tokens = min(
            available_recent_tokens,
            max(
                min(self.cfg.min_recent_tokens, available_recent_tokens),
                min(self.cfg.max_recent_tokens, int(effective_input_budget * self.cfg.recent_window_ratio)),
            ),
        )

        # Keep recent intact message groups inside target_recent_tokens without ever
        # splitting an assistant(tool_calls) + tool response group.
        keep_g = 0
        recent_tokens = 0
        max_groups = max(self.cfg.keep_recent_messages, 2)
        for gi in range(len(groups) - 1, -1, -1):
            gtok = estimate_messages_tokens(groups[gi], cpt)
            if keep_g == 0:
                keep_g = 1
                recent_tokens += gtok
                continue
            if keep_g >= max_groups:
                break
            if recent_tokens + gtok > target_recent_tokens:
                break
            keep_g += 1
            recent_tokens += gtok

        split_g = max(0, len(groups) - keep_g)
        older_groups = groups[:split_g]
        recent_groups = [list(g) for g in groups[split_g:]]
        older_msgs = [m for grp in older_groups for m in grp]
        recent_msgs = [m for grp in recent_groups for m in grp]
        split_idx = len(older_msgs)

        # Compute full turn fingerprints for branch/collision isolation on implicit sessions
        convo_fps: List[str] = []
        for m in convo_msgs:
            role = str(m.get("role", "user"))
            txt = message_ingest_text(m) if is_agentic else extract_text_from_content(m.get("content", ""))
            fp = hashlib.blake2b(f"{role}:{txt}".encode("utf-8", "ignore"), digest_size=12).hexdigest()
            convo_fps.append(fp)

        if not session_id and not store.matches_turn_prefix(convo_fps):
            # Conversation branched, edited an earlier turn, or shared an identical short greeting
            # with a different chat: fork to a cleanly isolated store hashed over the full prefix.
            bhash = hashlib.sha256()
            if namespace:
                bhash.update(namespace.encode("utf-8", "ignore"))
                bhash.update(b"\x00")
            for sm in sys_msgs:
                bhash.update(extract_text_from_content(sm.get("content", "")).encode("utf-8", "ignore"))
                bhash.update(b"\x00")
            for fp in convo_fps[: max(split_idx, 1)]:
                bhash.update(fp.encode("ascii"))
                bhash.update(b"\x00")
            sid = self._apply_namespace(f"branch-{bhash.hexdigest()[:24]}", namespace)
            store = self.get_store(sid)

        def _ingest_messages(msgs_to_ingest: Sequence[Dict[str, Any]], start_tidx: int) -> int:
            added = 0
            for offset, msg in enumerate(msgs_to_ingest):
                tidx = start_tidx + offset
                txt = message_ingest_text(msg) if is_agentic else extract_text_from_content(msg.get("content", ""))
                if not txt.strip():
                    continue
                role = msg.get("role", "user")
                th = hashlib.blake2b(txt.encode("utf-8", "ignore"), digest_size=12).hexdigest()
                tkey = f"turn:{tidx}:{role}:{th}"
                added += store.ingest_text(txt, turn_idx=tidx, role=role, turn_key=tkey)
                if tidx < len(convo_fps):
                    store.record_turn_fingerprint(tidx, convo_fps[tidx])
            return added

        records_ingested += _ingest_messages(older_msgs, 0)

        # Hard budget check on recent_msgs: progressively evict oldest recent groups if still over budget
        while len(recent_groups) > 1 and (
            sys_tokens + estimate_messages_tokens([m for g in recent_groups for m in g], cpt) > effective_input_budget
        ):
            evicted_grp = recent_groups.pop(0)
            records_ingested += _ingest_messages(evicted_grp, split_idx)
            older_msgs.extend(evicted_grp)
            split_idx += len(evicted_grp)
            budget_enforced = True

        recent_msgs = [m for grp in recent_groups for m in grp]

        # Compress any remaining oversized individual message inside recent_msgs that exceeds budget
        compressed_recent = False
        per_msg_budget_tokens = max(256, effective_input_budget - sys_tokens - 256)
        single_recent_thresh = min(per_msg_budget_tokens, max(single_doc_thresh_tokens, 2048))
        for i, m in enumerate(recent_msgs):
            content = m.get("content")
            if isinstance(content, str) and estimate_tokens(content, cpt) > single_recent_thresh:
                other_tokens = sys_tokens + estimate_messages_tokens(
                    [rm for j, rm in enumerate(recent_msgs) if j != i], cpt
                )
                msg_allowed_tokens = max(200, effective_input_budget - other_tokens - 160)
                if estimate_tokens(content, cpt) > msg_allowed_tokens or (
                    not is_agentic and estimate_tokens(content, cpt) > single_recent_thresh
                ):
                    msg_allowed_chars = int(msg_allowed_tokens * cpt)
                    r_anchor = min(1000 if is_agentic else self.cfg.anchor_chars, max(160, msg_allowed_chars // 4))
                    r_tail = min(2000 if is_agentic else self.cfg.tail_chars, max(240, msg_allowed_chars // 2))
                    anchor, middle, tail, _ = split_long_document_message(
                        content, anchor_chars=r_anchor, tail_chars=r_tail
                    )
                    tidx = split_idx + i
                    th = hashlib.blake2b(middle.encode("utf-8", "ignore"), digest_size=8).hexdigest()
                    records_ingested += store.ingest_text(
                        middle,
                        turn_idx=tidx,
                        role=m.get("role", "user"),
                        turn_key=f"recentdoc:{tidx}:{th}",
                    )
                    m_copy = dict(m)
                    m_copy["content"] = f"{anchor}\n\n[Middle indexed into Orbital Memory]\n\n{tail}"
                    if estimate_tokens(m_copy["content"], cpt) > msg_allowed_tokens:
                        m_copy["content"] = m_copy["content"][: max(256, msg_allowed_chars)]
                        budget_enforced = True
                    recent_msgs[i] = m_copy
                    compressed_recent = True

        if records_ingested > 0:
            store.refresh_frequency_summary(turn_idx=max(0, split_idx - 1))

        if not force and not older_msgs and not compressed_recent:
            return messages, {
                "active": False,
                "reason": "active_turn_kept_verbatim",
                "original_chars": orig_chars,
                "sent_chars": orig_chars,
                "estimated_original_tokens": est_orig_tokens,
                "estimated_sent_tokens": est_orig_tokens,
                "tools_tokens": tools_tokens,
                "backend_context_tokens": backend_ctx,
                "effective_input_budget": effective_input_budget,
                "adaptive_trigger_tokens": adaptive_trigger_tokens,
                "compression_ratio": 1.0,
                "budget_enforced": False,
                "proxy_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        query_text = latest_user_txt
        if is_agentic and recent_msgs and recent_msgs[-1].get("role") == "tool":
            tool_tail = extract_text_from_content(recent_msgs[-1].get("content", ""))[-300:]
            if tool_tail:
                query_text = (query_text + "\n" + tool_tail).strip()
        elif len(query_text) < 40 and len(recent_msgs) >= 2:
            prev_txt = extract_text_from_content(recent_msgs[-2].get("content", ""))
            query_text = prev_txt[-300:] + "\n" + query_text

        # Fit recall block strictly inside remaining backend headroom
        base_sent_tokens = sys_tokens + estimate_messages_tokens(recent_msgs, cpt)
        headroom_tokens = max(0, effective_input_budget - base_sent_tokens - 32)
        recall_char_cap = min(self.cfg.max_recall_chars, int(headroom_tokens * cpt))
        if recall_char_cap < self.cfg.max_recall_chars and headroom_tokens < recall_reserve_tokens:
            budget_enforced = True

        recalled = (
            store.select(
                query_text,
                max_records=max_recall,
                max_chars=recall_char_cap,
                exclude_turn_gte=split_idx if not compressed_recent else None,
            )
            if recall_char_cap >= 120
            else []
        )
        recall_block = store.format_recall_block(recalled, mode="multiturn")
        out_messages = self._attach_recall_block(sys_msgs, recent_msgs, recall_block)

        # Final hard safety check against effective_input_budget
        est_sent_tokens = estimate_messages_tokens(out_messages, cpt)
        if est_sent_tokens > effective_input_budget and recall_block:
            budget_enforced = True
            trimmed_chars = max(0, int((effective_input_budget - base_sent_tokens - 64) * cpt))
            recalled = (
                store.select(
                    query_text,
                    max_records=max_recall,
                    max_chars=trimmed_chars,
                    exclude_turn_gte=split_idx if not compressed_recent else None,
                )
                if trimmed_chars >= 120
                else []
            )
            recall_block = store.format_recall_block(recalled, mode="multiturn")
            out_messages = self._attach_recall_block(sys_msgs, recent_msgs, recall_block)
            est_sent_tokens = estimate_messages_tokens(out_messages, cpt)

        sent_chars = sum(message_char_len(m) for m in out_messages)
        stats = store.storage_stats()
        return out_messages, {
            "active": True,
            "mode": "multiturn",
            "reason": "budget_enforced" if budget_enforced else "adaptive_multiturn_compression",
            "session_id": sid,
            "turns_evicted": len(older_msgs),
            "turns_kept_verbatim": len(recent_msgs),
            "original_chars": orig_chars,
            "sent_chars": sent_chars,
            "estimated_original_tokens": est_orig_tokens,
            "estimated_sent_tokens": est_sent_tokens,
            "tools_tokens": tools_tokens,
            "backend_context_tokens": backend_ctx,
            "effective_input_budget": effective_input_budget,
            "compression_ratio": round(orig_chars / max(sent_chars, 1), 2),
            "budget_enforced": budget_enforced,
            "records_ingested": records_ingested,
            "records_total": stats["records"],
            "recalled_count": len(recalled),
            "recalled_preview": [r.text[:140] for r in recalled[:6]],
            "disk_mb": stats["disk_mb"],
            "ram_index_mb": stats["ram_index_mb"],
            "proxy_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
