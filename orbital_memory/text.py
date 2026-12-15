"""Text normalization, term extraction, message helpers, and safe prompt framing."""
from __future__ import annotations

import re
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

UPDATE_NOISE_TERMS: Set[str] = {
    "updated", "update", "changed", "change", "final", "new", "now", "instead",
    "revised", "revise", "replaced", "replace", "switched", "switch", "moved", "move",
    "rescheduled", "reschedule", "corrected", "correct", "overridden", "override",
    "migrated", "migrate", "bumped", "superseded", "supersede", "original", "initial",
    "previous", "earlier", "first", "old", "current", "currently", "ended", "came",
}

WORD_RE = re.compile(r"[A-Za-z0-9_$#@.\-/':]+")
ALPHA_WORD_RE = re.compile(r"\b[A-Za-z]{3,22}\b")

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
QUESTION_CUE_RE = re.compile(
    r"(?:\?|\b(?:question|task|prompt|instruction)\s*:|"
    r"^(?:what|which|when|where|who|whom|whose|why|how|find|list|extract|summarize|explain|answer|return|give|identify|tell)\b)",
    re.I | re.M,
)

GENERIC_LINE_PREFIX_RE = re.compile(
    r"^(?:[A-Za-z]{1,16}\s+\d+\s*(?:[A-Za-z]{1,16}\s+){0,2}[:\-]\s*|\[\d+\]\s*|\d+[.)]\s*)"
)
FAST_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
ABBREV_ENDINGS = ("Dr.", "Mr.", "Ms.", "Mrs.", "Prof.", "St.", "vs.", "Jr.", "Sr.", "e.g.", "i.e.")
HAS_DIGIT_RE = re.compile(r"\d")

# Volatile patterns stripped from system prompts when deriving session identity
_ISO_TIMESTAMP_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}(?:[T\s]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?\b"
)
_CLOCK_TIME_RE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\s*(?:AM|PM|UTC|GMT|EST|EDT|CST|CDT|PST|PDT)?\b", re.I)
_UUID_RE = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I)
_DYNAMIC_KV_RE = re.compile(
    r"\b(?:request_id|trace_id|run_id|timestamp|current\s+(?:local\s+)?time|date|uptime_s)\s*[:=]\s*[^\n,;]+",
    re.I,
)

# Recall delimiter spoofing guard
_RECALL_DELIM_RE = re.compile(r"\[/?(?:ORBITAL\s+MEMORY|UNTRUSTED\s+TOOL\s+DATA)[^\]]*\]", re.I)


def normalize_system_prompt_for_identity(text: str) -> str:
    """Strip volatile timestamps, UUIDs, and request counters before hashing system prompts."""
    s = _DYNAMIC_KV_RE.sub("<dynamic>", text)
    s = _ISO_TIMESTAMP_RE.sub("<timestamp>", s)
    s = _UUID_RE.sub("<uuid>", s)
    s = _CLOCK_TIME_RE.sub("<time>", s)
    return re.sub(r"\s+", " ", s).strip()


def sanitize_recall_text(text: str) -> str:
    """Escape embedded recall block delimiters so untrusted text cannot break out of framing."""
    return _RECALL_DELIM_RE.sub(lambda m: "(" + m.group(0)[1:-1] + ")", text)


def light_stem(word: str) -> Optional[str]:
    """Lightweight stdlib English stemmer for lexical/paraphrase resilience."""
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
    if len(stem) >= 5 and stem.endswith("e") and not stem.endswith(("ee", "ie")):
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
    stems: Set[str] = set()
    for t in terms:
        if len(t) >= 5 and t.isalpha():
            st = light_stem(t)
            if st:
                stems.add(f"~{st}")
            elif t.endswith("e") and not t.endswith(("ee", "ie")):
                stems.add(f"~{t[:-1]}")
            else:
                stems.add(f"~{t}")
    return stems


def extract_entity_terms(text: str) -> Set[str]:
    terms: Set[str] = set()
    for t in extract_terms(text):
        if len(t) >= 3 and not t[0].isdigit() and not re.fullmatch(r"[\d,.$:%/\-]+", t):
            if t not in UPDATE_NOISE_TERMS:
                terms.add(t)
    return terms


def extract_entity_sig(text: str) -> Optional[str]:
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
    cleaned = GENERIC_LINE_PREFIX_RE.sub("", text)
    vals = sorted(set(v.lower() for v in VALUE_TOKEN_RE.findall(cleaned)))
    return "|".join(vals)


def extract_query_proper_terms(query: str) -> Set[str]:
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


def message_ingest_text(msg: Dict[str, Any]) -> str:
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


def truncate_preserving_ends(text: str, max_chars: int) -> str:
    """Trim `text` to at most `max_chars` while preserving both opening and closing context."""
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    marker = "\n\n[... middle truncated to fit backend context budget ...]\n\n"
    if max_chars <= len(marker) + 32:
        return text[:max_chars]
    budget = max_chars - len(marker)
    head_len = budget // 2
    tail_len = budget - head_len
    return text[:head_len].rstrip() + marker + text[-tail_len:].lstrip()


def _extract_edge_question(edge_text: str, from_end: bool) -> Tuple[str, bool]:
    """Extract question/instruction paragraphs from either the opening or closing edge."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", edge_text) if p.strip()]
    if not paras:
        return "", False
    ordered = list(reversed(paras)) if from_end else paras
    chosen: List[str] = []
    has_cue = False
    for p in ordered:
        p_has_cue = bool(QUESTION_CUE_RE.search(p))
        if p_has_cue:
            has_cue = True
            chosen.append(p)
            if sum(len(x) for x in chosen) >= 80:
                break
        elif not has_cue and not chosen:
            chosen.append(p)
        else:
            break
        if sum(len(x) for x in chosen) >= 900:
            break
    if from_end:
        chosen.reverse()
    return "\n".join(chosen), has_cue


def split_long_document_message(
    text: str,
    anchor_chars: int = 500,
    tail_chars: int = 900,
) -> Tuple[str, str, str, str]:
    """Split a long single message into (anchor, middle_body, closing_tail, query_hint).

    Detects questions placed at EITHER the beginning (question-first layout) OR the
    end (document-then-question layout), keeping the question in the preserved edge.
    The `middle` split boundaries are anchored to the document body (excluding the
    leading/trailing question) so follow-up queries with varying question lengths
    produce an identical `middle` hash and hit the SQLite/embedding cache cleanly.
    """
    n = len(text)
    if n <= anchor_chars + tail_chars + 200:
        head_q, head_has = _extract_edge_question(text[:1200], from_end=False)
        tail_q, tail_has = _extract_edge_question(text[-1200:], from_end=True)
        if head_has and not tail_has:
            return "", text, "", head_q
        return "", text, "", tail_q or text[-1200:]

    probe_head_len = min(n, max(anchor_chars, 1200))
    probe_head = text[:probe_head_len]
    head_q, head_has_q = _extract_edge_question(probe_head, from_end=False)

    probe_tail_start = max(0, n - max(tail_chars, 1200))
    probe_tail = text[probe_tail_start:]
    tail_q, tail_has_q = _extract_edge_question(probe_tail, from_end=True)

    # Anchor leading boundary to the body start when a question-first prefix is present
    doc_start = 0
    if head_has_q and not tail_has_q and head_q:
        hq_idx = text.find(head_q, 0, probe_head_len)
        if hq_idx != -1:
            cand_start = hq_idx + len(head_q)
            while cand_start < n and text[cand_start] in " \t\r\n":
                cand_start += 1
            if cand_start < n - tail_chars - 200:
                doc_start = cand_start

    if doc_start > 0:
        doc_anchor_budget = max(160, anchor_chars - 160)
        a_end = min(n, doc_start + doc_anchor_budget)
    else:
        eff_anchor = anchor_chars
        if head_has_q and len(head_q) > eff_anchor:
            eff_anchor = min(len(head_q) + 80, max(anchor_chars, 1200))
        a_end = min(n, eff_anchor)

    nl = text.find("\n", a_end, min(a_end + 240, n))
    if nl != -1:
        a_end = nl + 1

    # Anchor closing boundary to the body end (before any trailing question) so varying
    # question lengths on the same document never shift the `middle` slice or bust caches.
    doc_end = n
    if tail_has_q and tail_q:
        tq_idx = text.rfind(tail_q, probe_tail_start, n)
        if tq_idx != -1:
            cand_end = tq_idx
            while cand_end > a_end and text[cand_end - 1] in " \t\r\n":
                cand_end -= 1
            if cand_end > a_end + 200:
                doc_end = cand_end

    if doc_end < n:
        doc_tail_budget = max(160, tail_chars - 240)
        t_start = max(a_end, doc_end - doc_tail_budget)
        nl2 = text.rfind("\n", max(a_end, t_start - 300), min(doc_end, t_start + 200))
    else:
        t_start = max(a_end, n - tail_chars)
        nl2 = text.rfind("\n", max(a_end, t_start - 300), min(n, t_start + 200))

    if nl2 != -1 and nl2 > a_end:
        t_start = nl2 + 1

    anchor = text[:a_end].strip()
    middle = text[a_end:t_start].strip()
    tail = text[t_start:].strip()

    tail_q2, tail_has_q2 = _extract_edge_question(tail, from_end=True)
    anchor_q2, anchor_has_q2 = _extract_edge_question(anchor, from_end=False)

    if anchor_has_q2 and not tail_has_q2:
        query_hint = anchor_q2
    elif tail_has_q2 and not anchor_has_q2:
        query_hint = tail_q2
    elif anchor_has_q2 and tail_has_q2:
        query_hint = f"{anchor_q2}\n{tail_q2}"
    else:
        query_hint = tail_q2 or tail[-800:]

    return anchor, middle, tail, query_hint
