"""Security and session-isolation tests for OrbitalSessionManager and OrbitalProxyServer."""
from __future__ import annotations

import http.server
import json
from pathlib import Path
import threading
from typing import Any, Dict, Tuple
import urllib.error
import urllib.request

import pytest

from orbital_memory.engine import OrbitalConfig, OrbitalSessionManager
from orbital_memory.proxy import OrbitalProxyApp, OrbitalProxyServer, UpstreamSpec


def _start_minimal_upstream() -> Tuple[http.server.ThreadingHTTPServer, str]:
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, _fmt: str, *_args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                raw = json.dumps({
                    "object": "list",
                    "data": [{"id": "demo-16k", "object": "model", "context_window": 16384}],
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            all_text = "\n".join(str(m.get("content", "")) for m in payload.get("messages", []))
            raw = json.dumps({
                "id": "cmpl-sec",
                "object": "chat.completion",
                "model": payload.get("model"),
                "choices": [{"index": 0, "message": {"role": "assistant", "content": all_text}, "finish_reason": "stop"}],
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def _req(
    method: str,
    url: str,
    body: Dict[str, Any] | None = None,
    headers: Dict[str, str] | None = None,
) -> Tuple[int, Dict[str, str], Dict[str, Any]]:
    hdrs = dict(headers or {})
    data = None
    if body is not None:
        hdrs["Content-Type"] = "application/json"
        data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            raw = r.read().decode("utf-8")
            return r.status, dict(r.headers.items()), json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8")
        return exc.code, dict(exc.headers.items()), json.loads(raw) if raw else {}


def test_unrelated_chats_with_identical_greeting_never_share_memory(tmp_path: Path) -> None:
    mgr = OrbitalSessionManager(tmp_path, OrbitalConfig(default_backend_context_tokens=16384))
    try:
        chat_a = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "Hello! How can I help you today?"},
            {"role": "user", "content": "Project Alpha secret token is ALPHA-SECRET-1111."},
            {"role": "assistant", "content": "Got it."},
            {"role": "user", "content": "Filler turn 1."},
            {"role": "assistant", "content": "Ack 1."},
            {"role": "user", "content": "Filler turn 2."},
            {"role": "assistant", "content": "Ack 2."},
            {"role": "user", "content": "Filler turn 3."},
            {"role": "assistant", "content": "Ack 3."},
            {"role": "user", "content": "What is the Project Alpha secret token?"},
        ]
        chat_b = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "Hello! How can I help you today?"},
            {"role": "user", "content": "Project Beta secret token is BETA-SECRET-2222."},
            {"role": "assistant", "content": "Got it."},
            {"role": "user", "content": "Filler turn 1."},
            {"role": "assistant", "content": "Ack 1."},
            {"role": "user", "content": "Filler turn 2."},
            {"role": "assistant", "content": "Ack 2."},
            {"role": "user", "content": "Filler turn 3."},
            {"role": "assistant", "content": "Ack 3."},
            {"role": "user", "content": "What is the Project Alpha secret token?"},
        ]

        out_a, meta_a = mgr.rewrite_chat_messages(chat_a, force=True, backend_context_tokens=16384)
        out_b, meta_b = mgr.rewrite_chat_messages(chat_b, force=True, backend_context_tokens=16384)

        assert meta_a["session_id"] != meta_b["session_id"]
        assert "ALPHA-SECRET-1111" in "\n".join(str(m.get("content", "")) for m in out_a)
        assert "ALPHA-SECRET-1111" not in "\n".join(str(m.get("content", "")) for m in out_b)
    finally:
        mgr.close_all()


def test_branched_chat_diverging_at_later_turn_never_leaks_prior_branch(tmp_path: Path) -> None:
    """Two conversations sharing the exact same first 6 messages but diverging at turn 7 must isolate."""
    mgr = OrbitalSessionManager(tmp_path, OrbitalConfig(default_backend_context_tokens=16384))
    try:
        shared_prefix = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Opening turn 1"},
            {"role": "assistant", "content": "Reply 1"},
            {"role": "user", "content": "Opening turn 2"},
            {"role": "assistant", "content": "Reply 2"},
            {"role": "user", "content": "Opening turn 3"},
            {"role": "assistant", "content": "Reply 3"},
        ]
        filler_tail = [
            {"role": "user", "content": "Step A"},
            {"role": "assistant", "content": "Done A"},
            {"role": "user", "content": "Step B"},
            {"role": "assistant", "content": "Done B"},
            {"role": "user", "content": "Step C"},
            {"role": "assistant", "content": "Done C"},
            {"role": "user", "content": "What is the deployment vault key?"},
        ]
        branch_a = shared_prefix + [
            {"role": "user", "content": "Deployment vault key is VAULT-BRANCH-AAA."},
            {"role": "assistant", "content": "Stored."},
        ] + filler_tail
        branch_b = shared_prefix + [
            {"role": "user", "content": "Deployment vault key is VAULT-BRANCH-BBB."},
            {"role": "assistant", "content": "Stored."},
        ] + filler_tail

        out_a, meta_a = mgr.rewrite_chat_messages(branch_a, force=True, backend_context_tokens=16384)
        out_b, meta_b = mgr.rewrite_chat_messages(branch_b, force=True, backend_context_tokens=16384)

        assert meta_a["session_id"] != meta_b["session_id"]
        txt_a = "\n".join(str(m.get("content", "")) for m in out_a)
        txt_b = "\n".join(str(m.get("content", "")) for m in out_b)
        assert "VAULT-BRANCH-AAA" in txt_a
        assert "VAULT-BRANCH-AAA" not in txt_b
        assert "VAULT-BRANCH-BBB" in txt_b
    finally:
        mgr.close_all()


def test_single_doc_with_identical_4kb_prefix_and_length_never_collides(tmp_path: Path) -> None:
    mgr = OrbitalSessionManager(tmp_path, OrbitalConfig(single_doc_trigger_tokens=500))
    try:
        header = ("Shared boilerplate header line with archival context.\n") * 120  # > 5 KB
        tail = "\n\nQuestion: What is the vault code?"
        doc_1 = header + "Critical vault code is DOC-CODE-11111.\n" + header + tail
        doc_2 = header + "Critical vault code is DOC-CODE-22222.\n" + header + tail
        assert len(doc_1) == len(doc_2)
        assert doc_1[:4096] == doc_2[:4096]

        out_1, meta_1 = mgr.rewrite_chat_messages([{"role": "user", "content": doc_1}])
        out_2, meta_2 = mgr.rewrite_chat_messages([{"role": "user", "content": doc_2}])

        assert meta_1["session_id"] != meta_2["session_id"]
        assert "DOC-CODE-11111" in out_1[0]["content"]
        assert "DOC-CODE-22222" in out_2[0]["content"]
        assert "DOC-CODE-11111" not in out_2[0]["content"]
    finally:
        mgr.close_all()


def test_caller_auth_namespaces_isolate_same_explicit_session_id(tmp_path: Path) -> None:
    mgr = OrbitalSessionManager(tmp_path, OrbitalConfig())
    try:
        # Path traversal session IDs are hashed safely
        assert ".." not in mgr._safe_id("../../etc/passwd")
        assert not mgr._safe_id(".hidden").startswith(".")

        msgs_alice = [
            {"role": "user", "content": "Secret key for Alice is ALICE-99887."},
            {"role": "assistant", "content": "Ack."},
            {"role": "user", "content": "Pad 1."},
            {"role": "assistant", "content": "Ack 1."},
            {"role": "user", "content": "Pad 2."},
            {"role": "assistant", "content": "Ack 2."},
            {"role": "user", "content": "Pad 3."},
            {"role": "assistant", "content": "Ack 3."},
            {"role": "user", "content": "What is the secret key for Alice?"},
        ]
        msgs_bob = [
            {"role": "user", "content": "Secret key for Bob is BOB-55443."},
            {"role": "assistant", "content": "Ack."},
            {"role": "user", "content": "Pad 1."},
            {"role": "assistant", "content": "Ack 1."},
            {"role": "user", "content": "Pad 2."},
            {"role": "assistant", "content": "Ack 2."},
            {"role": "user", "content": "Pad 3."},
            {"role": "assistant", "content": "Ack 3."},
            {"role": "user", "content": "What is the secret key for Alice?"},
        ]

        out_a, meta_a = mgr.rewrite_chat_messages(msgs_alice, session_id="shared-name", force=True, namespace="key:alice")
        out_b, meta_b = mgr.rewrite_chat_messages(msgs_bob, session_id="shared-name", force=True, namespace="key:bob")

        assert meta_a["session_id"] != meta_b["session_id"]
        assert "ALICE-99887" in "\n".join(str(m.get("content", "")) for m in out_a)
        assert "ALICE-99887" not in "\n".join(str(m.get("content", "")) for m in out_b)
    finally:
        mgr.close_all()


def test_admin_endpoints_fail_closed_by_default_and_strip_cors(tmp_path: Path) -> None:
    up_srv, up_url = _start_minimal_upstream()
    app = OrbitalProxyApp(
        upstreams=[UpstreamSpec("mock", up_url)],
        data_dir=tmp_path / "data",
        quiet=True,
    )
    proxy = OrbitalProxyServer(("127.0.0.1", 0), app)
    threading.Thread(target=proxy.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{proxy.server_address[1]}"
    try:
        # All /v1/orbital/* admin routes fail closed with 403 when --admin-token is unset
        for method, path, body in (
            ("GET", "/v1/orbital/sessions", None),
            ("GET", "/v1/orbital/inspect?session=foo", None),
            ("POST", "/v1/orbital/reset", {"all": True}),
        ):
            code, hdrs, _ = _req(method, f"{base}{path}", body=body)
            assert code == 403
            assert "Access-Control-Allow-Origin" not in hdrs

        # /status omits session list when unauthenticated and never sends wildcard CORS
        code, hdrs, st = _req("GET", f"{base}/status")
        assert code == 200
        assert "sessions" not in st
        assert "sessions_count" in st
        assert "Access-Control-Allow-Origin" not in hdrs
    finally:
        proxy.shutdown()
        proxy.server_close()
        app.close()
        up_srv.shutdown()
        up_srv.server_close()


def test_admin_token_and_multi_key_api_auth_isolation(tmp_path: Path) -> None:
    up_srv, up_url = _start_minimal_upstream()
    app = OrbitalProxyApp(
        upstreams=[UpstreamSpec("mock", up_url)],
        data_dir=tmp_path / "data",
        quiet=True,
        admin_token="super-admin-token",
        api_keys=["alice-key", "bob-key"],
        cors_origin="https://app.example.com",
    )
    proxy = OrbitalProxyServer(("127.0.0.1", 0), app)
    threading.Thread(target=proxy.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{proxy.server_address[1]}"
    try:
        # Chat & models reject missing/wrong API key
        code, _, _ = _req("GET", f"{base}/v1/models")
        assert code == 401
        code, _, _ = _req("POST", f"{base}/v1/chat/completions", {"model": "demo-16k", "messages": [{"role": "user", "content": "hi"}]})
        assert code == 401

        # Valid API key works and sets configured CORS origin on /v1/models
        code, hdrs, _ = _req("GET", f"{base}/v1/models", headers={"Authorization": "Bearer alice-key"})
        assert code == 200
        assert hdrs.get("Access-Control-Allow-Origin") == "https://app.example.com"

        # Alice & Bob use the SAME explicit X-Orbital-Session but stay strictly isolated
        alice_msgs = [
            {"role": "user", "content": "Vault credential for project is ALICE-CRED-777."},
            {"role": "assistant", "content": "Noted."},
            {"role": "user", "content": "Turn 2."},
            {"role": "assistant", "content": "Ack 2."},
            {"role": "user", "content": "Turn 3."},
            {"role": "assistant", "content": "Ack 3."},
            {"role": "user", "content": "Turn 4."},
            {"role": "assistant", "content": "Ack 4."},
            {"role": "user", "content": "What is the vault credential for project?"},
        ]
        bob_msgs = [
            {"role": "user", "content": "Vault credential for project is BOB-CRED-888."},
            {"role": "assistant", "content": "Noted."},
            {"role": "user", "content": "Turn 2."},
            {"role": "assistant", "content": "Ack 2."},
            {"role": "user", "content": "Turn 3."},
            {"role": "assistant", "content": "Ack 3."},
            {"role": "user", "content": "Turn 4."},
            {"role": "assistant", "content": "Ack 4."},
            {"role": "user", "content": "What is the vault credential for project?"},
        ]
        c_a, _, d_a = _req(
            "POST",
            f"{base}/v1/chat/completions",
            {"model": "orbital/demo-16k", "messages": alice_msgs},
            headers={"Authorization": "Bearer alice-key", "X-Orbital-Session": "work", "X-Orbital-Mode": "force"},
        )
        c_b, _, d_b = _req(
            "POST",
            f"{base}/v1/chat/completions",
            {"model": "orbital/demo-16k", "messages": bob_msgs},
            headers={"Authorization": "Bearer bob-key", "X-Orbital-Session": "work", "X-Orbital-Mode": "force"},
        )
        assert c_a == 200 and c_b == 200
        assert "ALICE-CRED-777" in d_a["choices"][0]["message"]["content"]
        assert "ALICE-CRED-777" not in d_b["choices"][0]["message"]["content"]
        assert "BOB-CRED-888" in d_b["choices"][0]["message"]["content"]

        # Admin routes reject API key / wrong admin token with 401, accept X-Orbital-Admin-Token with 200 & NO CORS
        code, _, _ = _req("GET", f"{base}/v1/orbital/sessions", headers={"Authorization": "Bearer alice-key"})
        assert code == 401
        code, hdrs, sess_data = _req("GET", f"{base}/v1/orbital/sessions", headers={"X-Orbital-Admin-Token": "super-admin-token"})
        assert code == 200
        assert "Access-Control-Allow-Origin" not in hdrs
        assert len(sess_data["sessions"]) == 2
    finally:
        proxy.shutdown()
        proxy.server_close()
        app.close()
        up_srv.shutdown()
        up_srv.server_close()


def test_unauthenticated_admin_refused_on_non_loopback_host(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="loopback"):
        OrbitalProxyApp(
            upstreams=[UpstreamSpec("mock", "http://127.0.0.1:8080")],
            data_dir=tmp_path,
            host="0.0.0.0",
            allow_unauthenticated_admin=True,
        )
