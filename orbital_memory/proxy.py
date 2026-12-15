#!/usr/bin/env python3
"""Zero-dependency OpenAI-compatible proxy with adaptive Orbital Memory & Recall.

Sits transparently in front of any OpenAI-compatible inference server (llama.cpp,
vLLM, SGLang, Strata, TensorFold, Ollama, LM Studio, TabbyAPI, etc.).

Highlights:
- Adaptive native-context gating: short/medium chats stay verbatim to preserve
  upstream KV prefix caching; oversized single documents and long sessions
  approaching the backend context limit engage SQLite Orbital Memory & Recall.
- Honest context reporting: exposes each backend's actual native context window
  instead of over-advertising an unsupported context size.
- Full SSE streaming support, tool-call preservation, and explicit A/B bypass
  via `direct/<model>` or `X-Orbital-Mode: off`.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hmac
import http.client
import http.server
import ipaddress
import json
import os
from pathlib import Path
import signal
import socket
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import urllib.error
import urllib.parse
import urllib.request

from orbital_memory.dense import EmbeddingClient
from orbital_memory.sessions import OrbitalSessionManager
from orbital_memory.store import OrbitalConfig
from orbital_memory.text import message_char_len
from orbital_memory.tokens import TokenCounter


@dataclass
class UpstreamSpec:
    name: str
    base_url: str


def parse_upstreams(raw_specs: Sequence[str]) -> List[UpstreamSpec]:
    """Parse CLI/env upstream specs of the form 'url' or 'name=url'."""
    out: List[UpstreamSpec] = []
    seen_names: Dict[str, int] = {}
    for idx, item in enumerate(raw_specs):
        s = item.strip()
        if not s:
            continue
        if "=" in s and not s.startswith(("http://", "https://")):
            name, url = s.split("=", 1)
            name = name.strip() or f"upstream-{idx + 1}"
            url = url.strip().rstrip("/")
        else:
            name = f"upstream-{idx + 1}"
            url = s.rstrip("/")
        if not url.startswith(("http://", "https://")):
            url = "http://" + url
        if name in seen_names:
            seen_names[name] += 1
            name = f"{name}-{seen_names[name]}"
        else:
            seen_names[name] = 1
        out.append(UpstreamSpec(name=name, base_url=url))
    if not out:
        out.append(UpstreamSpec(name="default", base_url="http://127.0.0.1:8080"))
    return out


def extract_model_context_window(meta: Dict[str, Any]) -> Optional[int]:
    """Extract a model's native context window from standard OpenAI / local-engine metadata."""
    for key in ("context_window", "max_model_len", "context_length", "n_ctx", "max_context", "n_ctx_train"):
        val = meta.get(key)
        if isinstance(val, (int, float)) and int(val) >= 512:
            return int(val)
    nested = meta.get("meta")
    if isinstance(nested, dict):
        for key in ("n_ctx", "n_ctx_train", "context_window", "max_model_len"):
            val = nested.get(key)
            if isinstance(val, (int, float)) and int(val) >= 512:
                return int(val)
    return None


def is_loopback_host(host: str) -> bool:
    h = (host or "").strip().lower()
    if h in ("localhost", "127.0.0.1", "::1"):
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def parse_upstream_connection(base_url: str) -> Tuple[str, str, int, str]:
    """Return (scheme, host, port, base_path)."""
    parsed = urllib.parse.urlparse(base_url)
    scheme = (parsed.scheme or "http").lower()
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if scheme == "https" else 80)
    base_path = parsed.path.rstrip("/")
    return scheme, host, port, base_path


class OrbitalProxyApp:
    """Encapsulated proxy state so the server is cleanly configurable and testable."""

    def __init__(
        self,
        upstreams: Sequence[UpstreamSpec],
        data_dir: Path,
        cfg: Optional[OrbitalConfig] = None,
        backend_context_override: Optional[int] = None,
        prefer_orbital_suffix: bool = False,
        catalog_ttl: float = 20.0,
        quiet: bool = False,
        port: int = 18094,
        host: str = "127.0.0.1",
        admin_token: Optional[str] = None,
        allow_unauthenticated_admin: bool = False,
        api_keys: Optional[Sequence[str]] = None,
        cors_origin: Optional[str] = None,
        max_request_bytes: int = 16 * 1024 * 1024,
        request_timeout: float = 30.0,
        use_backend_tokenizer: bool = True,
        embedding_client: Optional[EmbeddingClient] = None,
    ):
        if allow_unauthenticated_admin and not is_loopback_host(host):
            raise ValueError(
                f"--allow-unauthenticated-admin is only permitted on loopback hosts, not '{host}'. "
                "Configure --admin-token / ORBITAL_ADMIN_TOKEN instead."
            )
        self.upstreams = list(upstreams) if upstreams else [UpstreamSpec("default", "http://127.0.0.1:8080")]
        self.data_dir = Path(data_dir)
        self.cfg = cfg or OrbitalConfig()
        self.backend_context_override = (
            int(backend_context_override) if backend_context_override and backend_context_override > 0 else None
        )
        self.prefer_orbital_suffix = prefer_orbital_suffix
        self.catalog_ttl = catalog_ttl
        self.quiet = quiet
        self.host = host
        self.port = port
        self.admin_token = admin_token.strip() if admin_token and admin_token.strip() else None
        self.allow_unauthenticated_admin = bool(allow_unauthenticated_admin)
        self.api_keys: Tuple[str, ...] = tuple(k.strip() for k in (api_keys or ()) if k and k.strip())
        self.cors_origin = cors_origin.strip() if cors_origin and cors_origin.strip() else None
        self.max_request_bytes = max(0, int(max_request_bytes))
        self.request_timeout = max(1.0, float(request_timeout))
        self.use_backend_tokenizer = bool(use_backend_tokenizer)
        self.embedding_client = embedding_client

        self.sessions = OrbitalSessionManager(
            self.data_dir,
            self.cfg,
            embedding_client=self.embedding_client,
        )

        self._tok_lock = threading.Lock()
        self._token_counters: Dict[str, TokenCounter] = {}

        self._catalog_lock = threading.Lock()
        self._catalog_ts = 0.0
        self._model_to_upstream: Dict[str, Tuple[str, Dict[str, Any], Optional[int]]] = {}
        self._upstream_health: Dict[str, Any] = {}

        self._stats_lock = threading.Lock()
        self._stats: Dict[str, Any] = {
            "started_at": time.time(),
            "requests_total": 0,
            "requests_orbital_active": 0,
            "requests_passthrough": 0,
            "requests_budget_enforced": 0,
            "total_original_chars": 0,
            "total_sent_chars": 0,
            "total_proxy_ms": 0.0,
        }

    def close(self) -> None:
        self.sessions.close_all()

    def get_token_counter(self, upstream_base: str) -> TokenCounter:
        base = upstream_base.rstrip("/")
        with self._tok_lock:
            counter = self._token_counters.get(base)
            if counter is None:
                counter = TokenCounter(
                    ascii_chars_per_token=self.cfg.chars_per_token,
                    tokenize_base_url=base if self.use_backend_tokenizer else None,
                )
                self._token_counters[base] = counter
            return counter

    def _probe_llama_props_ctx(self, base_url: str) -> Optional[int]:
        """Best-effort probe of llama-server /props endpoint for active n_ctx."""
        try:
            with urllib.request.urlopen(f"{base_url}/props", timeout=1.2) as resp:
                props = json.load(resp)
            if isinstance(props, dict):
                dgs = props.get("default_generation_settings")
                if isinstance(dgs, dict) and isinstance(dgs.get("n_ctx"), (int, float)) and int(dgs["n_ctx"]) >= 512:
                    return int(dgs["n_ctx"])
                if isinstance(props.get("n_ctx"), (int, float)) and int(props["n_ctx"]) >= 512:
                    return int(props["n_ctx"])
        except Exception:
            pass
        return None

    def refresh_catalog(self, force: bool = False) -> Dict[str, Tuple[str, Dict[str, Any], Optional[int]]]:
        now = time.time()
        with self._catalog_lock:
            if not force and (now - self._catalog_ts) < self.catalog_ttl and self._model_to_upstream:
                return dict(self._model_to_upstream)

            mapping: Dict[str, Tuple[str, Dict[str, Any], Optional[int]]] = {}
            health: Dict[str, Any] = {}
            for up in self.upstreams:
                base = up.base_url.rstrip("/")
                try:
                    with urllib.request.urlopen(f"{base}/v1/models", timeout=2.5) as resp:
                        payload = json.load(resp)
                    models = payload.get("data", []) if isinstance(payload, dict) else []
                    props_ctx: Optional[int] = None
                    needs_props = any(
                        isinstance(m, dict) and extract_model_context_window(m) is None for m in models
                    )
                    if needs_props and models:
                        props_ctx = self._probe_llama_props_ctx(base)

                    for m in models:
                        if not isinstance(m, dict):
                            continue
                        mid = m.get("id")
                        if mid and mid not in mapping:
                            ctx = extract_model_context_window(m) or props_ctx
                            mapping[mid] = (base, m, ctx)
                    health[up.name] = {"url": base, "ok": True, "models": len(models)}
                except Exception as exc:
                    health[up.name] = {"url": base, "ok": False, "error": str(exc)}

            self._model_to_upstream = mapping
            self._upstream_health = health
            self._catalog_ts = now
            return dict(mapping)

    def resolve_model(
        self,
        requested_model: str,
        header_mode: str = "",
    ) -> Tuple[str, str, str, Optional[int]]:
        """Return (upstream_base, upstream_model_id, orbital_mode, detected_native_ctx)."""
        mode = (header_mode or "").strip().lower()
        raw_model = requested_model.strip()

        if raw_model.startswith("direct/"):
            raw_model = raw_model[len("direct/"):]
            if not mode:
                mode = "off"
        elif raw_model.startswith("orbital/"):
            raw_model = raw_model[len("orbital/"):]
            if not mode:
                mode = "on"

        if mode in ("bypass", "false", "0", "none", "disabled"):
            mode = "off"
        elif mode not in ("on", "off", "force"):
            mode = "on"

        catalog = self.refresh_catalog(force=False)
        if raw_model and raw_model not in catalog:
            catalog = self.refresh_catalog(force=True)

        if not raw_model and catalog:
            raw_model = next(iter(catalog.keys()))

        if raw_model in catalog:
            if self.prefer_orbital_suffix and mode != "off":
                orb_candidate = f"{raw_model}-orbital"
                if orb_candidate in catalog:
                    up_base, _meta, ctx = catalog[orb_candidate]
                    return up_base, orb_candidate, mode, ctx
            up_base, _meta, ctx = catalog[raw_model]
            return up_base, raw_model, mode, ctx

        return self.upstreams[0].base_url.rstrip("/"), raw_model, mode, None

    def get_effective_backend_context(
        self,
        detected_ctx: Optional[int],
        header_override: Optional[int] = None,
    ) -> int:
        if header_override and header_override >= 1024:
            return int(header_override)
        if self.backend_context_override and self.backend_context_override >= 1024:
            return int(self.backend_context_override)
        if detected_ctx and detected_ctx >= 1024:
            return int(detected_ctx)
        return self.cfg.default_backend_context_tokens

    def record_request_stats(self, orbital_meta: Dict[str, Any]) -> None:
        with self._stats_lock:
            self._stats["requests_total"] += 1
            if orbital_meta.get("active"):
                self._stats["requests_orbital_active"] += 1
            else:
                self._stats["requests_passthrough"] += 1
            if orbital_meta.get("budget_enforced"):
                self._stats["requests_budget_enforced"] += 1
            self._stats["total_original_chars"] += int(orbital_meta.get("original_chars", 0))
            self._stats["total_sent_chars"] += int(orbital_meta.get("sent_chars", 0))
            self._stats["total_proxy_ms"] += float(orbital_meta.get("proxy_ms", 0.0))

    def get_status(self, include_sessions: bool = False) -> Dict[str, Any]:
        self.refresh_catalog(force=True)
        with self._stats_lock:
            st = dict(self._stats)
        ratio = (
            round(st["total_original_chars"] / max(st["total_sent_chars"], 1), 2)
            if st["total_sent_chars"] > 0
            else 1.0
        )
        sessions = self.sessions.list_sessions()
        payload: Dict[str, Any] = {
            "status": "ok",
            "uptime_s": round(time.time() - st["started_at"], 1),
            "config": {
                "default_backend_context_tokens": self.cfg.default_backend_context_tokens,
                "backend_context_override": self.backend_context_override,
                "output_reserve_tokens": self.cfg.output_reserve_tokens,
                "adaptive_trigger_ratio": self.cfg.adaptive_trigger_ratio,
                "single_doc_trigger_tokens": self.cfg.single_doc_trigger_tokens,
                "max_recall_records": self.cfg.max_recall_records,
                "max_recall_chars": self.cfg.max_recall_chars,
                "keep_recent_messages": self.cfg.keep_recent_messages,
                "prefer_orbital_suffix": self.prefer_orbital_suffix,
                "admin_endpoints_enabled": bool(self.admin_token or self.allow_unauthenticated_admin),
                "api_key_required": bool(self.api_keys),
                "max_request_bytes": self.max_request_bytes,
                "request_timeout_s": self.request_timeout,
                "use_backend_tokenizer": self.use_backend_tokenizer,
                "dense_embeddings_enabled": self.embedding_client is not None,
                "recall_exclude_roles": list(self.cfg.recall_exclude_roles),
                "session_ttl_seconds": self.cfg.session_ttl_seconds,
                "max_disk_mb": self.cfg.max_disk_mb,
            },
            "telemetry": {
                **st,
                "overall_compression_ratio": ratio,
            },
            "upstreams": {
                name: {"ok": info.get("ok", False), "models": info.get("models", 0)}
                for name, info in self._upstream_health.items()
            },
            "sessions_count": len(sessions),
        }
        if include_sessions:
            payload["sessions"] = sessions
        return payload

    def list_models_response(self) -> Dict[str, Any]:
        catalog = self.refresh_catalog(force=True)
        data: List[Dict[str, Any]] = []
        for mid, (_base, meta, detected_ctx) in catalog.items():
            if self.prefer_orbital_suffix and mid.endswith("-orbital") and mid[: -len("-orbital")] in catalog:
                continue
            native_ctx = self.get_effective_backend_context(detected_ctx)
            base_name = meta.get("name", mid)
            honest_ctx = detected_ctx or native_ctx

            # 1. Explicit orbital/<id> entry (honest native context_window + orbital metadata)
            orb_meta = dict(meta)
            orb_meta.update({
                "id": f"orbital/{mid}",
                "owned_by": "orbital-memory",
                "name": f"[Orbital] {base_name}",
                "context_window": honest_ctx,
                "orbital_memory": True,
                "orbital_native_context": honest_ctx,
            })
            data.append(orb_meta)

            # 2. Default <id> entry (adaptive Orbital Memory enabled)
            def_meta = dict(meta)
            def_meta.update({
                "id": mid,
                "owned_by": f"orbital+{meta.get('owned_by', 'local')}",
                "name": f"[Orbital] {base_name}",
                "context_window": honest_ctx,
                "orbital_memory": True,
                "orbital_native_context": honest_ctx,
            })
            data.append(def_meta)

            # 3. Explicit direct/<id> bypass entry for A/B benchmarking
            dir_meta = dict(meta)
            dir_meta.update({
                "id": f"direct/{mid}",
                "owned_by": meta.get("owned_by", "local"),
                "name": f"{base_name} (Direct)",
                "context_window": honest_ctx,
                "orbital_memory": False,
            })
            data.append(dir_meta)
        return {"object": "list", "data": data}


def make_handler_class(app: OrbitalProxyApp) -> type[http.server.BaseHTTPRequestHandler]:
    """Bind an OrbitalProxyApp instance to a BaseHTTPRequestHandler subclass."""

    class OrbitalProxyHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            if app.quiet:
                return
            ts = time.strftime("%Y-%m-%d %H:%M:%S")
            sys.stdout.write(f"[{ts}] {self.address_string()} {fmt % args}\n")
            sys.stdout.flush()

        def _extract_bearer(self) -> Optional[str]:
            auth = (self.headers.get("Authorization") or "").strip()
            if auth.lower().startswith("bearer "):
                return auth[7:].strip() or None
            return None

        def _check_admin_auth(self) -> Tuple[bool, Optional[Tuple[int, str]]]:
            if app.admin_token:
                supplied = (self.headers.get("X-Orbital-Admin-Token") or "").strip() or (self._extract_bearer() or "")
                if supplied and hmac.compare_digest(supplied, app.admin_token):
                    return True, None
                return False, (401, "Unauthorized: valid X-Orbital-Admin-Token required")
            if app.allow_unauthenticated_admin:
                return True, None
            return False, (
                403,
                "Admin endpoints disabled by default; set --admin-token / ORBITAL_ADMIN_TOKEN "
                "(or --allow-unauthenticated-admin on loopback) to enable.",
            )

        def _check_api_auth(self) -> Tuple[bool, Optional[str]]:
            """Check optional --api-key auth and return (authorized, caller_namespace)."""
            bearer = self._extract_bearer()
            x_api_key = (self.headers.get("X-API-Key") or "").strip() or None
            explicit_ns = (self.headers.get("X-Orbital-Namespace") or "").strip() or None

            if app.api_keys:
                candidate = x_api_key or bearer or ""
                matched_key: Optional[str] = None
                for k in app.api_keys:
                    if candidate and hmac.compare_digest(candidate, k):
                        matched_key = k
                        break
                if matched_key is None:
                    return False, None
                ns = f"key:{matched_key}"
                if explicit_ns:
                    ns = f"{ns}:{explicit_ns}"
                return True, ns

            auth_raw = (self.headers.get("Authorization") or "").strip()
            if auth_raw and explicit_ns:
                return True, f"auth:{auth_raw}:ns:{explicit_ns}"
            if auth_raw:
                return True, f"auth:{auth_raw}"
            if explicit_ns:
                return True, f"ns:{explicit_ns}"
            return True, None

        def _send_json(
            self,
            code: int,
            obj: Any,
            extra_headers: Optional[Dict[str, str]] = None,
            allow_cors: bool = True,
        ) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if allow_cors and app.cors_origin:
                self.send_header("Access-Control-Allow-Origin", app.cors_origin)
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, str(v))
            self.end_headers()
            self.wfile.write(body)

        def setup(self) -> None:
            super().setup()
            try:
                self.connection.settimeout(app.request_timeout)
            except OSError:
                pass

        def _read_json_body(self) -> Tuple[Optional[Dict[str, Any]], Optional[Tuple[int, str]]]:
            raw_len = self.headers.get("Content-Length", "0") or "0"
            try:
                length = int(raw_len)
            except ValueError:
                return None, (400, "Invalid Content-Length header")
            if length < 0:
                return None, (400, "Invalid negative Content-Length header")
            if app.max_request_bytes > 0 and length > app.max_request_bytes:
                self.close_connection = True
                return None, (413, f"Payload too large ({length} bytes > limit {app.max_request_bytes} bytes)")
            try:
                raw = self.rfile.read(length) if length > 0 else b"{}"
            except (socket.timeout, TimeoutError):
                self.close_connection = True
                return None, (408, "Request body read timed out")
            except OSError as exc:
                self.close_connection = True
                return None, (400, f"Failed to read request body: {exc}")
            try:
                parsed = json.loads(raw.decode("utf-8"))
                if not isinstance(parsed, dict):
                    return None, (400, "JSON body must be an object")
                return parsed, None
            except Exception:
                return None, (400, "Invalid JSON body")

        def do_OPTIONS(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            is_admin_path = parsed.path.startswith("/v1/orbital/") or parsed.path == "/status"
            self.send_response(204)
            if not is_admin_path and app.cors_origin:
                self.send_header("Access-Control-Allow-Origin", app.cors_origin)
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header(
                    "Access-Control-Allow-Headers",
                    "Content-Type, Authorization, X-API-Key, X-Orbital-Mode, X-Orbital-Session, "
                    "X-Orbital-Backend-Context, X-Orbital-Max-Recall, X-Orbital-Namespace",
                )
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            if path == "/health":
                catalog = app.refresh_catalog(force=False)
                self._send_json(200, {
                    "status": "ok",
                    "service": "orbital-memory-proxy",
                    "port": app.port,
                    "models_discovered": len(catalog),
                    "upstreams": {
                        name: {"ok": info.get("ok", False), "models": info.get("models", 0)}
                        for name, info in app._upstream_health.items()
                    },
                })
                return

            if path == "/status":
                is_admin, _ = self._check_admin_auth()
                self._send_json(200, app.get_status(include_sessions=is_admin), allow_cors=False)
                return

            if path == "/v1/models":
                ok, _ = self._check_api_auth()
                if not ok:
                    self._send_json(401, {"error": "Unauthorized: valid API key required"})
                    return
                self._send_json(200, app.list_models_response())
                return

            if path == "/v1/orbital/sessions":
                ok, err = self._check_admin_auth()
                if not ok:
                    code, msg = err  # type: ignore[misc]
                    self._send_json(code, {"error": msg}, allow_cors=False)
                    return
                self._send_json(200, {"sessions": app.sessions.list_sessions()}, allow_cors=False)
                return

            if path == "/v1/orbital/inspect":
                ok, err = self._check_admin_auth()
                if not ok:
                    code, msg = err  # type: ignore[misc]
                    self._send_json(code, {"error": msg}, allow_cors=False)
                    return
                qs = urllib.parse.parse_qs(parsed.query)
                sid = (qs.get("session") or [""])[0]
                q = (qs.get("q") or [""])[0]
                if not sid:
                    self._send_json(400, {"error": "Missing ?session=<id>"}, allow_cors=False)
                    return
                if not app.sessions.store_exists(sid):
                    self._send_json(404, {"error": f"Session not found: {sid}"}, allow_cors=False)
                    return
                with app.sessions.borrow_store(sid) as store:
                    stats = store.storage_stats()
                    if q:
                        recs = store.select(q)
                    else:
                        with store.lock:
                            rows = store.conn.execute(
                                "SELECT rec_id FROM records ORDER BY rec_id DESC LIMIT 25"
                            ).fetchall()
                        recs = [store.fetch_record(r[0]) for r in reversed(rows)]
                self._send_json(200, {
                    "session_id": sid,
                    "stats": stats,
                    "query": q or None,
                    "records": [
                        {
                            "rec_id": r.rec_id,
                            "turn_idx": r.turn_idx,
                            "role": r.role,
                            "surprisal": round(r.surprisal, 2),
                            "retired_by": r.retired_by,
                            "is_summary": r.is_summary,
                            "text": r.text,
                        }
                        for r in recs
                    ],
                }, allow_cors=False)
                return

            self._send_json(404, {"error": f"Unknown endpoint: {path}"})

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            if path == "/v1/orbital/reset":
                ok, err = self._check_admin_auth()
                if not ok:
                    code, msg = err  # type: ignore[misc]
                    self._send_json(code, {"error": msg}, allow_cors=False)
                    return
                body, body_err = self._read_json_body()
                if body_err is not None:
                    self._send_json(body_err[0], {"error": body_err[1]}, allow_cors=False)
                    return
                body = body or {}
                res = app.sessions.reset_session(
                    session_id=body.get("session") or body.get("session_id"),
                    reset_all=bool(body.get("all", False)),
                )
                self._send_json(200, res, allow_cors=False)
                return

            ok, caller_namespace = self._check_api_auth()
            if not ok:
                self._send_json(401, {"error": "Unauthorized: valid API key required"})
                return

            if path == "/v1/chat/completions":
                self._handle_chat_completions(caller_namespace=caller_namespace)
                return

            self._handle_generic_post(path)

        def _handle_generic_post(self, path: str) -> None:
            body, body_err = self._read_json_body()
            if body_err is not None or body is None:
                code, msg = body_err or (400, "Invalid JSON body")
                self._send_json(code, {"error": msg})
                return
            req_model = str(body.get("model", ""))
            upstream_base, up_model, _, _ = app.resolve_model(req_model)
            if up_model:
                body["model"] = up_model
            self._forward_upstream(
                upstream_base,
                path,
                body,
                stream=bool(body.get("stream", False)),
                orbital_meta=None,
            )

        def _parse_int_opt(self, val: Any) -> Optional[int]:
            if val is None or val == "":
                return None
            try:
                return int(val)
            except (TypeError, ValueError):
                return None

        def _handle_chat_completions(self, caller_namespace: Optional[str] = None) -> None:
            body, body_err = self._read_json_body()
            if body_err is not None or body is None:
                code, msg = body_err or (400, "Invalid JSON body")
                self._send_json(code, {"error": msg})
                return

            req_model = str(body.get("model", ""))
            header_mode = self.headers.get("X-Orbital-Mode", "")
            orbital_opts = body.pop("orbital", None)
            if not isinstance(orbital_opts, dict):
                orbital_opts = {}
            if not header_mode and "mode" in orbital_opts:
                header_mode = str(orbital_opts["mode"])

            upstream_base, up_model, orbital_mode, detected_ctx = app.resolve_model(
                req_model, header_mode=header_mode
            )
            session_id = self.headers.get("X-Orbital-Session") or orbital_opts.get("session_id")
            max_recall = self._parse_int_opt(
                self.headers.get("X-Orbital-Max-Recall") or orbital_opts.get("max_recall")
            )
            ctx_override = self._parse_int_opt(
                self.headers.get("X-Orbital-Backend-Context") or orbital_opts.get("backend_context")
            )
            backend_ctx = app.get_effective_backend_context(detected_ctx, header_override=ctx_override)

            messages = body.get("messages")
            if not isinstance(messages, list):
                self._send_json(400, {"error": "Missing or invalid 'messages' array"})
                return

            tools = body.get("tools") if isinstance(body.get("tools"), list) else None
            req_max_tokens = self._parse_int_opt(
                body.get("max_completion_tokens") or body.get("max_tokens")
            )

            orbital_meta: Dict[str, Any]
            if orbital_mode == "off":
                orig_chars = sum(message_char_len(m) for m in messages if isinstance(m, dict))
                orbital_meta = {
                    "active": False,
                    "mode": "bypass",
                    "reason": "bypass",
                    "original_chars": orig_chars,
                    "sent_chars": orig_chars,
                    "backend_context_tokens": backend_ctx,
                    "compression_ratio": 1.0,
                    "budget_enforced": False,
                    "proxy_ms": 0.0,
                }
                rewritten_msgs = messages
            else:
                token_counter = app.get_token_counter(upstream_base)
                rewritten_msgs, orbital_meta = app.sessions.rewrite_chat_messages(
                    messages,
                    session_id=session_id,
                    force=(orbital_mode == "force"),
                    max_recall=max_recall,
                    has_tools=bool(tools),
                    tools=tools,
                    backend_context_tokens=backend_ctx,
                    requested_max_tokens=req_max_tokens,
                    namespace=caller_namespace,
                    token_counter=token_counter,
                    model=up_model,
                )

            orbital_meta["backend_model"] = up_model
            app.record_request_stats(orbital_meta)

            forward_body = dict(body)
            if up_model:
                forward_body["model"] = up_model
            forward_body["messages"] = rewritten_msgs

            stream = bool(forward_body.get("stream", False))
            self._forward_upstream(
                upstream_base,
                "/v1/chat/completions",
                forward_body,
                stream=stream,
                orbital_meta=orbital_meta,
            )

        def _build_orbital_headers(self, meta: Optional[Dict[str, Any]]) -> Dict[str, str]:
            if not meta:
                return {}
            hdrs = {
                "X-Orbital-Active": "1" if meta.get("active") else "0",
                "X-Orbital-Mode": str(meta.get("mode", meta.get("reason", "off"))),
                "X-Orbital-Reason": str(meta.get("reason", meta.get("mode", "off"))),
                "X-Orbital-Original-Chars": str(meta.get("original_chars", 0)),
                "X-Orbital-Sent-Chars": str(meta.get("sent_chars", 0)),
                "X-Orbital-Compression": str(meta.get("compression_ratio", 1.0)),
                "X-Orbital-Proxy-Ms": str(meta.get("proxy_ms", 0.0)),
                "X-Orbital-Budget-Enforced": "1" if meta.get("budget_enforced") else "0",
            }
            if meta.get("backend_model"):
                hdrs["X-Orbital-Backend-Model"] = str(meta["backend_model"])
            if meta.get("backend_context_tokens") is not None:
                hdrs["X-Orbital-Backend-Context"] = str(meta["backend_context_tokens"])
            if meta.get("effective_input_budget") is not None:
                hdrs["X-Orbital-Input-Budget"] = str(meta["effective_input_budget"])
            if meta.get("estimated_original_tokens") is not None:
                hdrs["X-Orbital-Est-Orig-Tokens"] = str(meta["estimated_original_tokens"])
            if meta.get("estimated_sent_tokens") is not None:
                hdrs["X-Orbital-Est-Sent-Tokens"] = str(meta["estimated_sent_tokens"])
            if meta.get("tokenizer_mode"):
                hdrs["X-Orbital-Tokenizer"] = str(meta["tokenizer_mode"])
            if meta.get("session_id"):
                hdrs["X-Orbital-Session"] = str(meta["session_id"])
            if "recalled_count" in meta:
                hdrs["X-Orbital-Recalled"] = str(meta["recalled_count"])
            if "records_total" in meta:
                hdrs["X-Orbital-Total-Records"] = str(meta["records_total"])
            return hdrs

        def _forward_upstream(
            self,
            upstream_base: str,
            path: str,
            payload: Dict[str, Any],
            stream: bool,
            orbital_meta: Optional[Dict[str, Any]],
        ) -> None:
            scheme, host, port, base_path = parse_upstream_connection(upstream_base)
            target_path = f"{base_path}{path}" if base_path else path
            encoded = json.dumps(payload).encode("utf-8")
            conn_cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
            conn = conn_cls(host, port, timeout=600)
            try:
                fwd_headers = {
                    "Content-Type": "application/json",
                    "Content-Length": str(len(encoded)),
                    "Accept": "text/event-stream" if stream else "application/json",
                }
                upstream_auth = self.headers.get("X-Upstream-Authorization")
                if upstream_auth:
                    fwd_headers["Authorization"] = upstream_auth
                elif not app.api_keys:
                    auth_hdr = self.headers.get("Authorization")
                    if auth_hdr:
                        fwd_headers["Authorization"] = auth_hdr

                conn.request("POST", target_path, body=encoded, headers=fwd_headers)
                resp = conn.getresponse()
                extra = self._build_orbital_headers(orbital_meta)

                if stream and resp.status == 200:
                    self.send_response(200)
                    self.send_header("Content-Type", resp.getheader("Content-Type", "text/event-stream"))
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    if app.cors_origin:
                        self.send_header("Access-Control-Allow-Origin", app.cors_origin)
                    for k, v in extra.items():
                        self.send_header(k, v)
                    self.end_headers()

                    while True:
                        line = resp.readline()
                        if not line:
                            break
                        self.wfile.write(line)
                        self.wfile.flush()
                    self.close_connection = True
                    return

                raw = resp.read()
                ct = resp.getheader("Content-Type", "application/json")
                if resp.status == 200 and orbital_meta is not None and "json" in ct.lower():
                    try:
                        data = json.loads(raw.decode("utf-8"))
                        if isinstance(data, dict):
                            data["orbital"] = orbital_meta
                            raw = json.dumps(data).encode("utf-8")
                    except Exception:
                        pass

                self.send_response(resp.status)
                self.send_header("Content-Type", ct)
                self.send_header("Content-Length", str(len(raw)))
                if app.cors_origin:
                    self.send_header("Access-Control-Allow-Origin", app.cors_origin)
                for k, v in extra.items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(raw)
            except Exception as exc:
                self._send_json(502, {"error": f"Upstream error ({upstream_base}): {exc}"})
            finally:
                conn.close()

    return OrbitalProxyHandler


class OrbitalProxyServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address: Tuple[str, int], app: OrbitalProxyApp):
        self.app = app
        super().__init__(server_address, make_handler_class(app))
        self.app.port = self.server_address[1]


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="orbital-memory-proxy",
        description="Zero-dependency OpenAI-compatible proxy with adaptive SQLite Orbital Memory & Recall.",
    )
    p.add_argument("--host", default=os.environ.get("ORBITAL_HOST", "127.0.0.1"), help="Listen host (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=int(os.environ.get("ORBITAL_PORT", "18094")), help="Listen port (default: 18094)")
    p.add_argument(
        "--upstream",
        action="append",
        dest="upstreams",
        default=None,
        help="Upstream OpenAI-compatible base URL ('http://127.0.0.1:8080' or 'name=url'). Repeatable.",
    )
    p.add_argument(
        "--data-dir",
        default=os.environ.get("ORBITAL_DATA_DIR", str(Path.cwd() / ".orbital-memory-data")),
        help="Directory for SQLite session databases",
    )
    p.add_argument(
        "--backend-context",
        type=int,
        default=int(os.environ.get("ORBITAL_BACKEND_CONTEXT", "0")),
        help="Force backend native context window in tokens (0 = auto-detect from upstream)",
    )
    p.add_argument(
        "--fallback-context",
        type=int,
        default=int(os.environ.get("ORBITAL_FALLBACK_CONTEXT", "16384")),
        help="Fallback backend context tokens when upstream omits context metadata (default: 16384)",
    )
    p.add_argument(
        "--output-reserve",
        type=int,
        default=int(os.environ.get("ORBITAL_OUTPUT_RESERVE", "1024")),
        help="Minimum output token headroom reserved inside backend context (default: 1024)",
    )
    p.add_argument(
        "--adaptive-ratio",
        type=float,
        default=float(os.environ.get("ORBITAL_ADAPTIVE_RATIO", "0.65")),
        help="Fraction of effective input budget above which multi-turn compression engages (default: 0.65)",
    )
    p.add_argument(
        "--single-doc-trigger-tokens",
        type=int,
        default=int(os.environ.get("ORBITAL_SINGLE_DOC_TRIGGER_TOKENS", "4096")),
        help="Compress single pasted documents exceeding this token estimate (0 = follow adaptive-ratio)",
    )
    p.add_argument("--max-recall", type=int, default=int(os.environ.get("ORBITAL_MAX_RECALL", "12")))
    p.add_argument("--max-recall-chars", type=int, default=int(os.environ.get("ORBITAL_MAX_RECALL_CHARS", "2600")))
    p.add_argument("--keep-recent", type=int, default=int(os.environ.get("ORBITAL_KEEP_RECENT", "6")))
    p.add_argument(
        "--recall-exclude-roles",
        default=os.environ.get("ORBITAL_RECALL_EXCLUDE_ROLES", ""),
        help="Comma-separated roles excluded from Orbital recall (e.g. 'tool' to never recall tool outputs)",
    )
    p.add_argument(
        "--session-ttl-hours",
        type=float,
        default=float(os.environ.get("ORBITAL_SESSION_TTL_HOURS", "24")),
        help="Expire idle SQLite sessions after N hours (0 disables expiry; default: 24)",
    )
    p.add_argument(
        "--max-disk-mb",
        type=float,
        default=float(os.environ.get("ORBITAL_MAX_DISK_MB", "256")),
        help="Max total SQLite disk usage in MiB before evicting oldest idle sessions (0 disables; default: 256)",
    )
    p.add_argument(
        "--max-request-bytes",
        type=int,
        default=int(os.environ.get("ORBITAL_MAX_REQUEST_BYTES", str(16 * 1024 * 1024))),
        help="Maximum incoming HTTP request body size in bytes (0 disables; default: 16777216)",
    )
    p.add_argument(
        "--request-timeout",
        type=float,
        default=float(os.environ.get("ORBITAL_REQUEST_TIMEOUT", "30")),
        help="Socket read timeout in seconds for incoming client requests (default: 30)",
    )
    p.add_argument(
        "--no-backend-tokenizer",
        action="store_true",
        default=os.environ.get("ORBITAL_USE_BACKEND_TOKENIZER", "1").lower() in ("0", "false", "no"),
        help="Disable exact backend /tokenize probing and always use the script-aware heuristic",
    )
    p.add_argument(
        "--embedding-url",
        default=os.environ.get("ORBITAL_EMBEDDING_URL", ""),
        help="Optional OpenAI-compatible /v1/embeddings server URL for semantic paraphrase fallback",
    )
    p.add_argument(
        "--embedding-model",
        default=os.environ.get("ORBITAL_EMBEDDING_MODEL", ""),
        help="Optional model name sent to --embedding-url",
    )
    p.add_argument(
        "--embedding-api-key",
        default=os.environ.get("ORBITAL_EMBEDDING_API_KEY", ""),
        help="Optional Bearer token for --embedding-url",
    )
    p.add_argument(
        "--dense-min-score",
        type=float,
        default=float(os.environ.get("ORBITAL_DENSE_MIN_SCORE", "0.52")),
        help="Minimum cosine similarity for optional dense semantic recall (default: 0.52)",
    )
    p.add_argument(
        "--dense-top-k",
        type=int,
        default=int(os.environ.get("ORBITAL_DENSE_TOP_K", "4")),
        help="Maximum dense semantic chunks merged into recall (default: 4)",
    )
    p.add_argument(
        "--admin-token",
        default=os.environ.get("ORBITAL_ADMIN_TOKEN", ""),
        help="Secret token required for /v1/orbital/sessions, /inspect, /reset, and full /status",
    )
    p.add_argument(
        "--allow-unauthenticated-admin",
        action="store_true",
        default=os.environ.get("ORBITAL_ALLOW_UNAUTH_ADMIN", "").lower() in ("1", "true", "yes"),
        help="Loopback-only opt-in to enable /v1/orbital/* admin routes without --admin-token",
    )
    p.add_argument(
        "--api-key",
        default=os.environ.get("ORBITAL_API_KEY", ""),
        help="Optional comma-separated API key(s) required for /v1/chat/completions and /v1/models (also namespaces sessions per key)",
    )
    p.add_argument(
        "--cors-origin",
        default=os.environ.get("ORBITAL_CORS_ORIGIN", ""),
        help="Optional Access-Control-Allow-Origin header for /v1/* chat/model endpoints (never applied to admin endpoints)",
    )
    p.add_argument(
        "--prefer-orbital-suffix",
        action="store_true",
        default=os.environ.get("ORBITAL_PREFER_SUFFIX", "").lower() in ("1", "true", "yes"),
        help="Opt-in: route '<model>' to '<model>-orbital' when present in upstream catalog",
    )
    p.add_argument("--quiet", action="store_true", help="Suppress per-request access logs")
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    raw_upstreams = args.upstreams
    if not raw_upstreams:
        env_multi = os.environ.get("ORBITAL_UPSTREAMS", "").strip()
        env_single = os.environ.get("ORBITAL_UPSTREAM", "").strip()
        if env_multi:
            raw_upstreams = [x.strip() for x in env_multi.split(",") if x.strip()]
        elif env_single:
            raw_upstreams = [env_single]
        else:
            raw_upstreams = ["default=http://127.0.0.1:8080"]

    upstreams = parse_upstreams(raw_upstreams)
    exclude_roles = tuple(r.strip().lower() for r in (args.recall_exclude_roles or "").split(",") if r.strip())
    cfg = OrbitalConfig(
        default_backend_context_tokens=args.fallback_context,
        output_reserve_tokens=args.output_reserve,
        adaptive_trigger_ratio=args.adaptive_ratio,
        single_doc_trigger_tokens=args.single_doc_trigger_tokens,
        max_recall_records=args.max_recall,
        max_recall_chars=args.max_recall_chars,
        keep_recent_messages=args.keep_recent,
        recall_exclude_roles=exclude_roles,
        session_ttl_seconds=max(0.0, float(args.session_ttl_hours) * 3600.0),
        max_disk_mb=max(0.0, float(args.max_disk_mb)),
        dense_min_score=float(args.dense_min_score),
        dense_top_k=max(1, int(args.dense_top_k)),
    )
    embedding_client = (
        EmbeddingClient(
            base_url=args.embedding_url,
            model=args.embedding_model,
            api_key=args.embedding_api_key or None,
        )
        if args.embedding_url and args.embedding_url.strip()
        else None
    )
    api_keys = [k.strip() for k in (args.api_key or "").split(",") if k.strip()]
    try:
        app = OrbitalProxyApp(
            upstreams=upstreams,
            data_dir=Path(args.data_dir),
            cfg=cfg,
            backend_context_override=args.backend_context or None,
            prefer_orbital_suffix=args.prefer_orbital_suffix,
            quiet=args.quiet,
            host=args.host,
            port=args.port,
            admin_token=args.admin_token or None,
            allow_unauthenticated_admin=args.allow_unauthenticated_admin,
            api_keys=api_keys or None,
            cors_origin=args.cors_origin or None,
            max_request_bytes=args.max_request_bytes,
            request_timeout=args.request_timeout,
            use_backend_tokenizer=not args.no_backend_tokenizer,
            embedding_client=embedding_client,
        )
    except ValueError as exc:
        parser.error(str(exc))
    app.refresh_catalog(force=True)
    server = OrbitalProxyServer((args.host, args.port), app)

    def _shutdown(signum: int, _frame: Any) -> None:
        if not args.quiet:
            sys.stdout.write(f"[orbital-memory-proxy] received signal {signum}, shutting down...\n")
            sys.stdout.flush()
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    if not args.quiet:
        up_summary = ", ".join(f"{u.name}={u.base_url}" for u in upstreams)
        sys.stdout.write(
            f"[orbital-memory-proxy] listening on http://{args.host}:{server.server_address[1]} "
            f"| data={app.data_dir} | upstreams=[{up_summary}] | models={len(app._model_to_upstream)}\n"
        )
        sys.stdout.flush()
    try:
        server.serve_forever()
    finally:
        server.server_close()
        app.close()


if __name__ == "__main__":
    main()
