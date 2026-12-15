"""End-to-end HTTP and SSE streaming integration tests for OrbitalProxyServer."""
from __future__ import annotations

import http.server
import json
from pathlib import Path
import threading
from typing import Any, Dict, List, Tuple
import urllib.request

import pytest

from orbital_memory.engine import OrbitalConfig
from orbital_memory.proxy import OrbitalProxyApp, OrbitalProxyServer, UpstreamSpec


class _MockUpstreamState:
    def __init__(self) -> None:
        self.received_requests: List[Dict[str, Any]] = []
        self.received_auth_headers: List[str] = []


def _start_mock_upstream() -> Tuple[http.server.ThreadingHTTPServer, _MockUpstreamState, str]:
    state = _MockUpstreamState()

    class MockHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, _fmt: str, *_args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                body = json.dumps({
                    "object": "list",
                    "data": [
                        {
                            "id": "test-model-16k",
                            "object": "model",
                            "owned_by": "mock-engine",
                            "context_window": 16384,
                        },
                        {
                            "id": "props-model",
                            "object": "model",
                            "owned_by": "mock-engine",
                        },
                    ],
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/props":
                body = json.dumps({"default_generation_settings": {"n_ctx": 8192}}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            state.received_requests.append(payload)
            state.received_auth_headers.append(self.headers.get("Authorization", ""))

            if payload.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                chunks = [
                    {"id": "cmpl-1", "choices": [{"index": 0, "delta": {"content": "hello "}}]},
                    {"id": "cmpl-1", "choices": [{"index": 0, "delta": {"content": "orbital"}}]},
                ]
                for ch in chunks:
                    self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                self.close_connection = True
                return

            last_content = payload["messages"][-1]["content"]
            resp = {
                "id": "cmpl-test",
                "object": "chat.completion",
                "model": payload.get("model"),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": f"ECHO:{len(str(last_content))}"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 5, "total_tokens": 105},
            }
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
    srv.daemon_threads = True
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, state, f"http://127.0.0.1:{srv.server_address[1]}"


@pytest.fixture()
def proxy_env(tmp_path: Path):
    up_srv, up_state, up_url = _start_mock_upstream()
    cfg = OrbitalConfig(
        default_backend_context_tokens=16384,
        single_doc_trigger_tokens=1000,
    )
    app = OrbitalProxyApp(
        upstreams=[UpstreamSpec("mock", up_url)],
        data_dir=tmp_path / "data",
        cfg=cfg,
        admin_token="test-admin-secret",
        quiet=True,
    )
    proxy_srv = OrbitalProxyServer(("127.0.0.1", 0), app)
    t = threading.Thread(target=proxy_srv.serve_forever, daemon=True)
    t.start()
    proxy_url = f"http://127.0.0.1:{proxy_srv.server_address[1]}"
    try:
        yield proxy_url, up_state
    finally:
        proxy_srv.shutdown()
        proxy_srv.server_close()
        app.close()
        up_srv.shutdown()
        up_srv.server_close()


def _get_json(url: str) -> Tuple[int, Dict[str, Any]]:
    with urllib.request.urlopen(url, timeout=5) as r:
        return r.status, json.loads(r.read().decode("utf-8"))


def _post_json(url: str, body: Dict[str, Any], headers: Dict[str, str] | None = None) -> Tuple[int, Dict[str, str], Dict[str, Any]]:
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=hdrs)
    with urllib.request.urlopen(req, timeout=5) as r:
        return r.status, dict(r.headers.items()), json.loads(r.read().decode("utf-8"))


def test_models_reports_honest_native_context_and_health_status(proxy_env) -> None:
    proxy_url, _ = proxy_env

    code, health = _get_json(f"{proxy_url}/health")
    assert code == 200
    assert health["status"] == "ok"
    assert health["models_discovered"] == 2

    code, models = _get_json(f"{proxy_url}/v1/models")
    assert code == 200
    by_id = {m["id"]: m for m in models["data"]}

    # Honest native context window reported (NOT hardcoded 1,048,576!)
    assert by_id["orbital/test-model-16k"]["context_window"] == 16384
    assert by_id["orbital/test-model-16k"]["orbital_memory"] is True
    assert by_id["direct/test-model-16k"]["orbital_memory"] is False

    # Model without context_window in /v1/models falls back to /props n_ctx (8192)
    assert by_id["orbital/props-model"]["context_window"] == 8192

    code, status = _get_json(f"{proxy_url}/status")
    assert code == 200
    assert status["status"] == "ok"
    assert status["upstreams"]["mock"]["ok"] is True


def test_adaptive_passthrough_single_doc_bypass_inspect_reset_and_sse(proxy_env) -> None:
    proxy_url, up_state = proxy_env

    # 1. Short chat passes through verbatim + forwards Authorization header
    code, hdrs, data = _post_json(
        f"{proxy_url}/v1/chat/completions",
        {
            "model": "orbital/test-model-16k",
            "messages": [{"role": "user", "content": "Hello, short turn!"}],
        },
        headers={"Authorization": "Bearer sk-test-token"},
    )
    assert code == 200
    assert hdrs["X-Orbital-Active"] == "0"
    assert hdrs["X-Orbital-Reason"] == "within_native_budget"
    assert hdrs["X-Orbital-Backend-Context"] == "16384"
    assert data["orbital"]["active"] is False
    assert up_state.received_auth_headers[-1] == "Bearer sk-test-token"
    assert up_state.received_requests[-1]["model"] == "test-model-16k"

    # 2. Oversized single document triggers Orbital Memory & recalls needle
    filler = "\n".join(
        f"Entry {i}: Routine environmental telemetry recorded across monitoring stations."
        for i in range(260)
    )
    huge_doc = (
        "Incident dossier.\n\n"
        + filler
        + "\nCritical finding: checkout-api raised ERR_PG_POOL_9042 on pg-eu2-primary.\n"
        + filler
        + "\n\nQuestion: Which ERR_* code did checkout-api raise?"
    )
    code, hdrs, data = _post_json(
        f"{proxy_url}/v1/chat/completions",
        {
            "model": "orbital/test-model-16k",
            "messages": [{"role": "user", "content": huge_doc}],
        },
        headers={"X-Orbital-Session": "incident-1"},
    )
    assert code == 200
    assert hdrs["X-Orbital-Active"] == "1"
    assert hdrs["X-Orbital-Session"] == "incident-1"
    assert data["orbital"]["compression_ratio"] > 5.0
    sent_msg = up_state.received_requests[-1]["messages"][-1]["content"]
    assert "ERR_PG_POOL_9042" in sent_msg
    assert len(sent_msg) < len(huge_doc) / 4

    # 3. Inspect & reset endpoints work with valid admin token on the stored session
    admin_hdrs = {"X-Orbital-Admin-Token": "test-admin-secret"}
    req_inspect = urllib.request.Request(
        f"{proxy_url}/v1/orbital/inspect?session=incident-1&q=checkout-api",
        headers=admin_hdrs,
    )
    with urllib.request.urlopen(req_inspect, timeout=5) as r:
        assert r.status == 200
        inspected = json.loads(r.read().decode("utf-8"))
    assert any("ERR_PG_POOL_9042" in r["text"] for r in inspected["records"])

    code, _, reset_res = _post_json(
        f"{proxy_url}/v1/orbital/reset",
        {"session": "incident-1"},
        headers=admin_hdrs,
    )
    assert code == 200
    assert reset_res["reset"] == "incident-1"

    # 4. direct/<model> bypasses Orbital even for huge docs
    code, hdrs, data = _post_json(
        f"{proxy_url}/v1/chat/completions",
        {
            "model": "direct/test-model-16k",
            "messages": [{"role": "user", "content": huge_doc}],
        },
    )
    assert code == 200
    assert hdrs["X-Orbital-Active"] == "0"
    assert hdrs["X-Orbital-Mode"] == "bypass"
    assert up_state.received_requests[-1]["messages"][-1]["content"] == huge_doc

    # 5. SSE streaming passes chunks through transparently with Orbital headers
    req = urllib.request.Request(
        f"{proxy_url}/v1/chat/completions",
        data=json.dumps({
            "model": "orbital/test-model-16k",
            "messages": [{"role": "user", "content": "Stream test"}],
            "stream": True,
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=5) as r:
        assert r.status == 200
        assert r.headers.get("X-Orbital-Active") == "0"
        stream_body = r.read().decode("utf-8")
    assert "hello " in stream_body
    assert "orbital" in stream_body
    assert "[DONE]" in stream_body


def test_per_request_header_and_inline_orbital_overrides(proxy_env) -> None:
    proxy_url, _ = proxy_env

    # Header override for backend context + inline orbital force option
    code, hdrs, data = _post_json(
        f"{proxy_url}/v1/chat/completions",
        {
            "model": "test-model-16k",
            "orbital": {"mode": "force", "session_id": "inline-sess"},
            "messages": [
                {"role": "user", "content": "Early fact: deployment region is ap-northeast-1."},
                {"role": "assistant", "content": "Noted."},
                {"role": "user", "content": "Turn 2."},
                {"role": "assistant", "content": "Ack 2."},
                {"role": "user", "content": "Turn 3."},
                {"role": "assistant", "content": "Ack 3."},
                {"role": "user", "content": "Turn 4."},
                {"role": "assistant", "content": "Ack 4."},
                {"role": "user", "content": "What is the deployment region?"},
            ],
        },
        headers={"X-Orbital-Backend-Context": "8192"},
    )
    assert code == 200
    assert hdrs["X-Orbital-Active"] == "1"
    assert hdrs["X-Orbital-Backend-Context"] == "8192"
    assert hdrs["X-Orbital-Session"] == "inline-sess"
    assert data["orbital"]["backend_context_tokens"] == 8192
    assert data["orbital"]["active"] is True


def test_parse_upstreams_and_cli_help() -> None:
    from orbital_memory.proxy import build_arg_parser, parse_upstreams

    ups = parse_upstreams(["llama=http://127.0.0.1:8080/", "http://127.0.0.1:8000"])
    assert len(ups) == 2
    assert ups[0].name == "llama" and ups[0].base_url == "http://127.0.0.1:8080"
    assert ups[1].name == "upstream-2" and ups[1].base_url == "http://127.0.0.1:8000"

    args = build_arg_parser().parse_args([
        "--port", "19000",
        "--upstream", "vllm=http://127.0.0.1:8000",
        "--backend-context", "32768",
        "--adaptive-ratio", "0.70",
    ])
    assert args.port == 19000
    assert args.backend_context == 32768
    assert args.adaptive_ratio == pytest.approx(0.70)
