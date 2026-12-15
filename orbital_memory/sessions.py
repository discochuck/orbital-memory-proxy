"""Session lifecycle, adaptive budgeting, and message rewriting for Orbital Memory."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple

from orbital_memory.dense import EmbeddingClient
from orbital_memory.store import OrbitalConfig, OrbitalMemoryStore, OrbitalRecord
from orbital_memory.text import (
    ALPHA_WORD_RE,
    FREQ_Q_RE,
    STOPWORDS,
    extract_text_from_content,
    group_convo_messages,
    message_char_len,
    message_ingest_text,
    normalize_system_prompt_for_identity,
    prepend_text_to_message,
    split_long_document_message,
    truncate_preserving_ends,
)
from orbital_memory.tokens import TokenCounter


class OrbitalSessionManager:
    """Thread-safe, reference-counted pool of persistent SQLite OrbitalMemoryStore sessions."""

    def __init__(
        self,
        data_dir: Path,
        cfg: Optional[OrbitalConfig] = None,
        max_open_stores: int = 64,
        embedding_client: Optional[EmbeddingClient] = None,
    ):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.data_dir, 0o700)
        except OSError:
            pass
        self.cfg = cfg or OrbitalConfig()
        self.max_open_stores = max(1, int(max_open_stores))
        self.embedding_client = embedding_client
        self._lock = threading.Lock()
        self._stores: Dict[str, OrbitalMemoryStore] = {}
        self._last_cleanup_ts: float = 0.0

    def close_all(self) -> None:
        with self._lock:
            for st in list(self._stores.values()):
                if st._active_refs > 0:
                    st._close_pending = True
                else:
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

    def store_exists(self, session_id: str, namespace: Optional[str] = None) -> bool:
        """Return True iff the session exists in memory or on disk (never creates an empty DB)."""
        sid = self._apply_namespace(session_id, namespace)
        with self._lock:
            if sid in self._stores:
                return True
        return (self.data_dir / f"{sid}.sqlite").exists()

    def _evict_idle_open_stores_locked(self) -> None:
        """Evict least-recently-used IDLE stores until under `max_open_stores`. Never closes borrowed stores."""
        while len(self._stores) >= self.max_open_stores:
            idle = [(k, st) for k, st in self._stores.items() if st._active_refs == 0]
            if not idle:
                return
            lru_sid, lru_store = min(idle, key=lambda kv: kv[1].last_access)
            del self._stores[lru_sid]
            lru_store.close()

    def _open_store_locked(self, sid: str) -> OrbitalMemoryStore:
        if sid in self._stores:
            store = self._stores[sid]
            store.last_access = time.time()
            return store
        self._evict_idle_open_stores_locked()
        db_path = self.data_dir / f"{sid}.sqlite"
        store = OrbitalMemoryStore(self.cfg, db_path, embedding_client=self.embedding_client)
        self._stores[sid] = store
        return store

    @contextmanager
    def borrow_store(self, session_id: str, namespace: Optional[str] = None) -> Iterator[OrbitalMemoryStore]:
        """Borrow a store with reference counting so concurrent LRU eviction cannot close it in-flight."""
        sid = self._apply_namespace(session_id, namespace)
        with self._lock:
            store = self._open_store_locked(sid)
            store._active_refs += 1
        try:
            yield store
        finally:
            to_close: Optional[OrbitalMemoryStore] = None
            with self._lock:
                store._active_refs = max(0, store._active_refs - 1)
                store.last_access = time.time()
                if store._active_refs == 0 and store._close_pending:
                    to_close = store
            if to_close is not None:
                to_close.close()

    def get_store(self, session_id: str, namespace: Optional[str] = None) -> OrbitalMemoryStore:
        """Return an open store directly (prefer `borrow_store` in concurrent request paths)."""
        sid = self._apply_namespace(session_id, namespace)
        with self._lock:
            return self._open_store_locked(sid)

    def _unlink_session_files(self, sid: str) -> int:
        removed = 0
        for suffix in ("", "-wal", "-shm"):
            p = self.data_dir / f"{sid}.sqlite{suffix}"
            if p.exists():
                p.unlink(missing_ok=True)
                removed += 1
        return removed

    def _session_disk_bytes(self, sid: str) -> int:
        total = 0
        for suffix in ("", "-wal", "-shm"):
            p = self.data_dir / f"{sid}.sqlite{suffix}"
            if p.exists():
                try:
                    total += p.stat().st_size
                except OSError:
                    pass
        return total

    def cleanup_sessions(self, force: bool = False, now: Optional[float] = None) -> Dict[str, int]:
        """Expire idle sessions past TTL and evict oldest idle sessions above `max_disk_mb`."""
        ts = now if now is not None else time.time()
        with self._lock:
            if not force and (ts - self._last_cleanup_ts) < 30.0:
                return {"expired": 0, "evicted_for_disk": 0}
            self._last_cleanup_ts = ts

            expired = 0
            evicted = 0
            ttl = self.cfg.session_ttl_seconds
            cap_bytes = int(self.cfg.max_disk_mb * 1024 * 1024) if self.cfg.max_disk_mb > 0 else 0

            # Snapshot all known sessions (on disk and open) with last-access timestamp
            candidates: List[Tuple[float, str]] = []
            seen: Set[str] = set()
            for p in self.data_dir.glob("*.sqlite"):
                sid = p.stem
                seen.add(sid)
                st = self._stores.get(sid)
                if st is not None:
                    if st._active_refs > 0:
                        continue  # Never expire or evict an actively borrowed session
                    atime = st.last_access
                else:
                    try:
                        atime = p.stat().st_mtime
                    except OSError:
                        continue
                candidates.append((atime, sid))

            # 1. Expire sessions older than TTL
            remaining: List[Tuple[float, str, int]] = []
            for atime, sid in candidates:
                if ttl > 0 and (ts - atime) > ttl:
                    st = self._stores.pop(sid, None)
                    if st is not None:
                        st.close()
                    self._unlink_session_files(sid)
                    expired += 1
                else:
                    remaining.append((atime, sid, self._session_disk_bytes(sid)))

            # 2. Enforce total disk cap across remaining idle sessions (oldest first)
            if cap_bytes > 0:
                active_bytes = sum(
                    self._session_disk_bytes(sid)
                    for sid, st in self._stores.items()
                    if st._active_refs > 0
                )
                total_bytes = active_bytes + sum(sz for _, _, sz in remaining)
                remaining.sort(key=lambda x: x[0])
                for _atime, sid, sz in remaining:
                    if total_bytes <= cap_bytes:
                        break
                    st = self._stores.pop(sid, None)
                    if st is not None:
                        st.close()
                    self._unlink_session_files(sid)
                    total_bytes -= sz
                    evicted += 1

            return {"expired": expired, "evicted_for_disk": evicted}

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
                norm_sys = normalize_system_prompt_for_identity(txt)
                hasher.update(b"sys:")
                hasher.update(norm_sys.encode("utf-8", "ignore"))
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
                    if st._active_refs > 0:
                        st.clear()
                        st._close_pending = True
                    else:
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
            self._unlink_session_files(sid)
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
                    "disk_mb": round(self._session_disk_bytes(sid) / (1024 * 1024), 4),
                })
            return out

    def _make_counter(self, token_counter: Optional[TokenCounter]) -> TokenCounter:
        return token_counter if token_counter is not None else TokenCounter(self.cfg.chars_per_token)

    def _count_messages(
        self,
        messages: Sequence[Dict[str, Any]],
        counter: TokenCounter,
        model: Optional[str],
        allow_exact: bool,
    ) -> Tuple[int, str]:
        if allow_exact and counter.has_exact:
            exact = counter.exact_messages(messages, model=model)
            if exact is not None:
                return exact, "exact"
        return counter.estimate_messages(messages), "heuristic"

    def _compute_budgets(
        self,
        tools: Optional[List[Dict[str, Any]]],
        backend_context_tokens: Optional[int],
        requested_max_tokens: Optional[int],
        counter: TokenCounter,
        model: Optional[str] = None,
    ) -> Tuple[int, int, int, int, int]:
        backend_ctx = max(1024, int(backend_context_tokens or self.cfg.default_backend_context_tokens))
        tools_tokens = 0
        if tools:
            exact_tools = counter.exact_json(tools, model=model) if counter.has_exact else None
            tools_tokens = exact_tools if exact_tools is not None else counter.estimate_json(tools)
        output_reserve = max(128, int(self.cfg.output_reserve_tokens))
        if requested_max_tokens is not None and requested_max_tokens > 0:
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

    def _branch_session_id(
        self,
        sys_msgs: Sequence[Dict[str, Any]],
        convo_fps: Sequence[str],
        prefix_len: int,
        namespace: Optional[str],
    ) -> str:
        bhash = hashlib.sha256()
        if namespace:
            bhash.update(namespace.encode("utf-8", "ignore"))
            bhash.update(b"\x00")
        for sm in sys_msgs:
            norm = normalize_system_prompt_for_identity(extract_text_from_content(sm.get("content", "")))
            bhash.update(norm.encode("utf-8", "ignore"))
            bhash.update(b"\x00")
        for fp in convo_fps[: max(prefix_len, 1)]:
            bhash.update(fp.encode("ascii"))
            bhash.update(b"\x00")
        return self._apply_namespace(f"branch-{bhash.hexdigest()[:24]}", namespace)

    def _rewrite_single_document(
        self,
        sys_msgs: List[Dict[str, Any]],
        convo_msgs: List[Dict[str, Any]],
        sid: str,
        store: OrbitalMemoryStore,
        latest_user_txt: str,
        single_doc_thresh_tokens: int,
        effective_input_budget: int,
        backend_ctx: int,
        tools_tokens: int,
        orig_chars: int,
        est_orig_tokens: int,
        force: bool,
        max_recall: Optional[int],
        counter: TokenCounter,
        model: Optional[str],
        t0: float,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        cpt = self.cfg.chars_per_token
        sys_tokens = counter.estimate_messages(sys_msgs)
        doc_token_budget = max(256, effective_input_budget - sys_tokens - 32)
        doc_char_budget = int(doc_token_budget * cpt)
        recalled_all: List[OrbitalRecord] = []
        new_convo: List[Dict[str, Any]] = []
        records_ingested = 0
        budget_enforced = False

        for idx, m in enumerate(convo_msgs):
            content = m.get("content")
            if isinstance(content, str) and (
                counter.estimate(content) > single_doc_thresh_tokens
                or counter.estimate(content) > doc_token_budget
                or (force and len(content) > self.cfg.anchor_chars + self.cfg.tail_chars + 200)
            ):
                anchor_c = min(self.cfg.anchor_chars, max(200, doc_char_budget // 6))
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
                rewritten_toks = counter.exact(rewritten_text, model=model) if counter.has_exact else None
                if rewritten_toks is None:
                    rewritten_toks = counter.estimate(rewritten_text)

                if rewritten_toks > doc_token_budget:
                    budget_enforced = True
                    tight_recall_chars = max(0, doc_char_budget - len(anchor) - len(tail) - 200)
                    recalled = store.select(query, max_records=max_recall, max_chars=tight_recall_chars)
                    recalled_all = recalled
                    recall_block = store.format_recall_block(recalled, mode="document")
                    parts = [p for p in (anchor, recall_block, tail) if p]
                    rewritten_text = "\n\n".join(parts)
                    rewritten_toks = counter.exact(rewritten_text, model=model) if counter.has_exact else None
                    if rewritten_toks is None:
                        rewritten_toks = counter.estimate(rewritten_text)
                    if rewritten_toks > doc_token_budget:
                        ratio = doc_token_budget / max(rewritten_toks, 1)
                        target_chars = max(256, int(len(rewritten_text) * ratio * 0.92))
                        rewritten_text = truncate_preserving_ends(rewritten_text, target_chars)

                m_copy = dict(m)
                m_copy["content"] = rewritten_text
                new_convo.append(m_copy)
            else:
                new_convo.append(m)

        out_messages = sys_msgs + new_convo
        sent_chars = sum(message_char_len(m) for m in out_messages)
        est_sent_tokens, tok_mode = self._count_messages(out_messages, counter, model, allow_exact=True)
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
            "tokenizer_mode": tok_mode,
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

    def _split_recent_groups(
        self,
        groups: List[List[Dict[str, Any]]],
        sys_tokens: int,
        effective_input_budget: int,
        counter: TokenCounter,
    ) -> Tuple[List[List[Dict[str, Any]]], List[List[Dict[str, Any]]], int]:
        recall_reserve_tokens = min(
            counter.estimate("x" * self.cfg.max_recall_chars) + 64,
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
        keep_g = 0
        recent_tokens = 0
        max_groups = max(self.cfg.keep_recent_messages, 2)
        for gi in range(len(groups) - 1, -1, -1):
            gtok = counter.estimate_messages(groups[gi])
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
        return groups[:split_g], [list(g) for g in groups[split_g:]], recall_reserve_tokens

    def _rewrite_multiturn(
        self,
        sys_msgs: List[Dict[str, Any]],
        convo_msgs: List[Dict[str, Any]],
        sid: str,
        explicit_session_id: Optional[str],
        namespace: Optional[str],
        is_agentic: bool,
        latest_user_txt: str,
        single_doc_thresh_tokens: int,
        effective_input_budget: int,
        adaptive_trigger_tokens: int,
        backend_ctx: int,
        tools_tokens: int,
        orig_chars: int,
        est_orig_tokens: int,
        force: bool,
        max_recall: Optional[int],
        counter: TokenCounter,
        model: Optional[str],
        t0: float,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        cpt = self.cfg.chars_per_token
        groups = group_convo_messages(convo_msgs)
        sys_tokens, _ = self._count_messages(sys_msgs, counter, model, allow_exact=True)
        older_groups, recent_groups, recall_reserve_tokens = self._split_recent_groups(
            groups, sys_tokens, effective_input_budget, counter
        )
        older_msgs = [m for grp in older_groups for m in grp]
        split_idx = len(older_msgs)

        convo_fps: List[str] = []
        for m in convo_msgs:
            role = str(m.get("role", "user"))
            txt = message_ingest_text(m) if is_agentic else extract_text_from_content(m.get("content", ""))
            convo_fps.append(hashlib.blake2b(f"{role}:{txt}".encode("utf-8", "ignore"), digest_size=12).hexdigest())

        # Check turn-prefix integrity on implicit sessions to isolate branches/edits cleanly
        target_sid = sid
        if not explicit_session_id:
            with self.borrow_store(sid) as probe_store:
                if not probe_store.matches_turn_prefix(convo_fps):
                    target_sid = self._branch_session_id(sys_msgs, convo_fps, split_idx, namespace)

        with self.borrow_store(target_sid) as store:
            records_ingested = 0
            budget_enforced = False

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
                    # If Turn 1 already indexed this huge message's middle via single_document mode,
                    # reuse that index instead of re-ingesting/re-embedding the entire body.
                    if (
                        not is_agentic
                        and tkey not in store.ingested_turn_keys
                        and counter.estimate(txt) > single_doc_thresh_tokens
                    ):
                        doc_char_budget = int(max(256, effective_input_budget - sys_tokens - 32) * cpt)
                        anchor_c = min(self.cfg.anchor_chars, max(200, doc_char_budget // 6))
                        tail_c = min(self.cfg.tail_chars, max(320, doc_char_budget // 3))
                        anchor, middle, tail, _ = split_long_document_message(
                            txt, anchor_chars=anchor_c, tail_chars=tail_c
                        )
                        mid_tkey = f"doc:{tidx}:{hashlib.blake2b(middle.encode('utf-8', 'ignore'), digest_size=12).hexdigest()}"
                        if mid_tkey in store.ingested_turn_keys:
                            if anchor:
                                added += store.ingest_text(
                                    anchor, turn_idx=tidx, role=role, turn_key=f"{tkey}:anchor"
                                )
                            if tail:
                                added += store.ingest_text(
                                    tail, turn_idx=tidx, role=role, turn_key=f"{tkey}:tail"
                                )
                            store.mark_turn_key_ingested(tkey)
                            if tidx < len(convo_fps):
                                store.record_turn_fingerprint(tidx, convo_fps[tidx])
                            continue
                    added += store.ingest_text(txt, turn_idx=tidx, role=role, turn_key=tkey)
                    if tidx < len(convo_fps):
                        store.record_turn_fingerprint(tidx, convo_fps[tidx])
                return added

            records_ingested += _ingest_messages(older_msgs, 0)

            while len(recent_groups) > 1:
                flat_recent = [m for g in recent_groups for m in g]
                recent_toks, _ = self._count_messages(flat_recent, counter, model, allow_exact=False)
                if sys_tokens + recent_toks <= effective_input_budget:
                    break
                evicted_grp = recent_groups.pop(0)
                records_ingested += _ingest_messages(evicted_grp, split_idx)
                older_msgs.extend(evicted_grp)
                split_idx += len(evicted_grp)
                budget_enforced = True

            recent_msgs = [m for grp in recent_groups for m in grp]

            # Compress any remaining oversized individual message inside recent_msgs
            compressed_recent = False
            per_msg_budget_tokens = max(256, effective_input_budget - sys_tokens - 256)
            single_recent_thresh = min(per_msg_budget_tokens, max(single_doc_thresh_tokens, 2048))
            for i, m in enumerate(recent_msgs):
                content = m.get("content")
                if isinstance(content, str) and counter.estimate(content) > single_recent_thresh:
                    other_tokens = sys_tokens + counter.estimate_messages(
                        [rm for j, rm in enumerate(recent_msgs) if j != i]
                    )
                    msg_allowed_tokens = max(200, effective_input_budget - other_tokens - 160)
                    content_toks = counter.exact(content, model=model) if counter.has_exact else None
                    if content_toks is None:
                        content_toks = counter.estimate(content)
                    if content_toks > msg_allowed_tokens or (not is_agentic and content_toks > single_recent_thresh):
                        msg_allowed_chars = int(msg_allowed_tokens * cpt)
                        r_anchor = min(1000 if is_agentic else self.cfg.anchor_chars, max(160, msg_allowed_chars // 4))
                        r_tail = min(2000 if is_agentic else self.cfg.tail_chars, max(240, msg_allowed_chars // 2))
                        anchor, middle, tail, _ = split_long_document_message(
                            content, anchor_chars=r_anchor, tail_chars=r_tail
                        )
                        tidx = split_idx + i
                        th = hashlib.blake2b(middle.encode("utf-8", "ignore"), digest_size=12).hexdigest()
                        records_ingested += store.ingest_text(
                            middle,
                            turn_idx=tidx,
                            role=m.get("role", "user"),
                            turn_key=f"recentdoc:{tidx}:{th}",
                        )
                        m_copy = dict(m)
                        m_copy["content"] = f"{anchor}\n\n[Middle indexed into Orbital Memory]\n\n{tail}"
                        if counter.estimate(m_copy["content"]) > msg_allowed_tokens:
                            m_copy["content"] = truncate_preserving_ends(m_copy["content"], max(256, msg_allowed_chars))
                            budget_enforced = True
                        recent_msgs[i] = m_copy
                        compressed_recent = True

            if records_ingested > 0:
                store.refresh_frequency_summary(turn_idx=max(0, split_idx - 1))

            if not force and not older_msgs and not compressed_recent:
                return sys_msgs + convo_msgs, {
                    "active": False,
                    "reason": "active_turn_kept_verbatim",
                    "original_chars": orig_chars,
                    "sent_chars": orig_chars,
                    "estimated_original_tokens": est_orig_tokens,
                    "estimated_sent_tokens": est_orig_tokens,
                    "tokenizer_mode": "exact" if counter.has_exact else "heuristic",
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

            base_sent_tokens, _ = self._count_messages(sys_msgs + recent_msgs, counter, model, allow_exact=True)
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

            est_sent_tokens, tok_mode = self._count_messages(out_messages, counter, model, allow_exact=True)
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
                est_sent_tokens, tok_mode = self._count_messages(out_messages, counter, model, allow_exact=True)

            # Final middle-preserving trim if exact backend count still exceeds tight budget
            if est_sent_tokens > effective_input_budget and out_messages:
                budget_enforced = True
                ratio = effective_input_budget / max(est_sent_tokens, 1)
                for idx in range(len(out_messages) - 1, -1, -1):
                    c = out_messages[idx].get("content")
                    if isinstance(c, str) and len(c) > 400:
                        m_copy = dict(out_messages[idx])
                        m_copy["content"] = truncate_preserving_ends(c, max(256, int(len(c) * ratio * 0.90)))
                        out_messages[idx] = m_copy
                        est_sent_tokens, tok_mode = self._count_messages(out_messages, counter, model, allow_exact=True)
                        if est_sent_tokens <= effective_input_budget:
                            break

            sent_chars = sum(message_char_len(m) for m in out_messages)
            stats = store.storage_stats()
            return out_messages, {
                "active": True,
                "mode": "multiturn",
                "reason": "budget_enforced" if budget_enforced else "adaptive_multiturn_compression",
                "session_id": target_sid,
                "turns_evicted": len(older_msgs),
                "turns_kept_verbatim": len(recent_msgs),
                "original_chars": orig_chars,
                "sent_chars": sent_chars,
                "estimated_original_tokens": est_orig_tokens,
                "estimated_sent_tokens": est_sent_tokens,
                "tokenizer_mode": tok_mode,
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
        token_counter: Optional[TokenCounter] = None,
        model: Optional[str] = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Adaptively compress long documents or conversations approaching backend context limits."""
        t0 = time.perf_counter()
        self.cleanup_sessions(force=False)
        counter = self._make_counter(token_counter)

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
        est_orig_tokens = counter.estimate_messages(messages)

        backend_ctx, _output_reserve, tools_tokens, effective_input_budget, adaptive_trigger_tokens = (
            self._compute_budgets(tools, backend_context_tokens, requested_max_tokens, counter, model=model)
        )

        # If heuristic estimate is near the boundary and backend /tokenize is available, verify exact count
        tok_mode = "heuristic"
        if counter.has_exact and est_orig_tokens >= int(adaptive_trigger_tokens * 0.7):
            exact_orig = counter.exact_messages(messages, model=model)
            if exact_orig is not None:
                est_orig_tokens = exact_orig
                tok_mode = "exact"

        if self.cfg.single_doc_trigger_tokens > 0:
            single_doc_thresh_tokens = min(effective_input_budget, self.cfg.single_doc_trigger_tokens)
        else:
            single_doc_thresh_tokens = adaptive_trigger_tokens

        is_single_doc_candidate = (
            len(convo_msgs) <= 2
            and not any(m.get("role") == "tool" or bool(m.get("tool_calls")) for m in convo_msgs)
        )
        has_oversized_msg = any(
            isinstance(m.get("content"), str) and counter.estimate(m["content"]) > single_doc_thresh_tokens
            for m in convo_msgs
        )
        has_huge_single_doc = is_single_doc_candidate and has_oversized_msg
        needs_multiturn = not is_single_doc_candidate and (
            est_orig_tokens > adaptive_trigger_tokens
            or est_orig_tokens > effective_input_budget
            or (not is_agentic and has_oversized_msg)
        )
        exceeds_budget = est_orig_tokens > effective_input_budget

        if not force and not has_huge_single_doc and not needs_multiturn and not exceeds_budget:
            return messages, {
                "active": False,
                "reason": "within_native_budget",
                "original_chars": orig_chars,
                "sent_chars": orig_chars,
                "estimated_original_tokens": est_orig_tokens,
                "estimated_sent_tokens": est_orig_tokens,
                "tokenizer_mode": tok_mode,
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

        latest_user_txt = ""
        for m in reversed(convo_msgs):
            if m.get("role") == "user":
                latest_user_txt = extract_text_from_content(m.get("content", ""))
                break

        if is_single_doc:
            if not session_id:
                doc_txt = max((extract_text_from_content(m.get("content", "")) for m in convo_msgs), key=len, default="")
                doc_hash = hashlib.sha256(doc_txt.encode("utf-8", "ignore")).hexdigest()[:24]
                sid = self._apply_namespace(f"doc-{doc_hash}", namespace)
            with self.borrow_store(sid) as store:
                return self._rewrite_single_document(
                    sys_msgs=sys_msgs,
                    convo_msgs=convo_msgs,
                    sid=sid,
                    store=store,
                    latest_user_txt=latest_user_txt,
                    single_doc_thresh_tokens=single_doc_thresh_tokens,
                    effective_input_budget=effective_input_budget,
                    backend_ctx=backend_ctx,
                    tools_tokens=tools_tokens,
                    orig_chars=orig_chars,
                    est_orig_tokens=est_orig_tokens,
                    force=force,
                    max_recall=max_recall,
                    counter=counter,
                    model=model,
                    t0=t0,
                )

        return self._rewrite_multiturn(
            sys_msgs=sys_msgs,
            convo_msgs=convo_msgs,
            sid=sid,
            explicit_session_id=session_id,
            namespace=namespace,
            is_agentic=is_agentic,
            latest_user_txt=latest_user_txt,
            single_doc_thresh_tokens=single_doc_thresh_tokens,
            effective_input_budget=effective_input_budget,
            adaptive_trigger_tokens=adaptive_trigger_tokens,
            backend_ctx=backend_ctx,
            tools_tokens=tools_tokens,
            orig_chars=orig_chars,
            est_orig_tokens=est_orig_tokens,
            force=force,
            max_recall=max_recall,
            counter=counter,
            model=model,
            t0=t0,
        )
