"""Tests for adaptive native-context gating, token budgeting, and tool-call group integrity."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from orbital_memory.engine import (
    OrbitalConfig,
    OrbitalSessionManager,
    estimate_json_tokens,
    estimate_messages_tokens,
)


def _assert_valid_tool_pairing(messages: List[Dict[str, Any]]) -> None:
    """Verify every role='tool' message is preceded by an assistant(tool_calls) message."""
    seen_tool_call = False
    for m in messages:
        role = m.get("role")
        if role == "assistant" and m.get("tool_calls"):
            seen_tool_call = True
        elif role == "tool":
            assert seen_tool_call, "Orphan role='tool' message without preceding assistant(tool_calls)!"
        else:
            seen_tool_call = False


def test_short_multiturn_passes_through_verbatim_for_kv_cache(tmp_path: Path) -> None:
    """Short/medium multi-turn chats fitting inside adaptive_trigger_ratio must stay untouched."""
    cfg = OrbitalConfig(
        default_backend_context_tokens=16384,
        output_reserve_tokens=1024,
        adaptive_trigger_ratio=0.65,
    )
    mgr = OrbitalSessionManager(tmp_path, cfg)
    try:
        messages = [{"role": "system", "content": "You are a helpful assistant."}]
        for i in range(12):
            messages.append({"role": "user", "content": f"Day {i + 1}: Routine check-in note number {i + 1}."})
            messages.append({"role": "assistant", "content": f"Noted check-in {i + 1}."})
        messages.append({"role": "user", "content": "Summarize our status."})

        out_msgs, meta = mgr.rewrite_chat_messages(messages, backend_context_tokens=16384)
        assert meta["active"] is False
        assert meta["reason"] == "within_native_budget"
        assert out_msgs == messages
        assert meta["compression_ratio"] == 1.0
    finally:
        mgr.close_all()


def test_single_oversized_document_compresses_and_recalls_needle(tmp_path: Path) -> None:
    cfg = OrbitalConfig(
        default_backend_context_tokens=16384,
        single_doc_trigger_tokens=1000,
    )
    mgr = OrbitalSessionManager(tmp_path, cfg)
    try:
        filler = "\n".join(
            f"Paragraph {i}: Regional weather buoys report barometric pressure and ocean swell every hour."
            for i in range(300)
        )
        needle = "Audit finding: settlement service auth token is KESTREL-91842."
        doc = (
            "System audit archive.\n\n"
            + filler
            + "\n"
            + needle
            + "\n"
            + filler
            + "\n\nQuestion: What is the settlement service auth token?"
        )
        messages = [{"role": "user", "content": doc}]
        out_msgs, meta = mgr.rewrite_chat_messages(messages, backend_context_tokens=16384)

        assert meta["active"] is True
        assert meta["mode"] == "single_document"
        assert meta["compression_ratio"] > 5.0
        assert "KESTREL-91842" in out_msgs[0]["content"]
        assert meta["estimated_sent_tokens"] <= meta["effective_input_budget"]
    finally:
        mgr.close_all()


def test_hard_backend_budget_prevents_22k_on_16k_overflow_with_tools(tmp_path: Path) -> None:
    """Regression test: a ~22K-token agentic conversation + tool schemas targeting a 16K backend
    must stay strictly inside `16384 - output_reserve - tools_tokens` while keeping tool_call pairs intact.
    """
    cfg = OrbitalConfig(
        default_backend_context_tokens=16384,
        output_reserve_tokens=2048,
        adaptive_trigger_ratio=0.65,
    )
    mgr = OrbitalSessionManager(tmp_path, cfg)
    try:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": f"tool_{i}",
                    "description": "Inspect workspace files and execute targeted checks. " * 6,
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Absolute or relative file path"},
                            "pattern": {"type": "string", "description": "Search regex pattern"},
                        },
                        "required": ["path"],
                    },
                },
            }
            for i in range(12)
        ]

        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": "You are a coding assistant. " * 80},
            {"role": "user", "content": "Early fact: billing reconciliation uses Redis lock key kestrel:lock:v9."},
            {"role": "assistant", "content": "Understood, I will remember the Redis lock key."},
        ]
        # Build ~22K+ tokens of multi-turn tool calls & large file reads
        for i in range(10):
            messages.append({
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"call_{i}",
                        "type": "function",
                        "function": {"name": "tool_0", "arguments": f'{{"path": "src/mod_{i}.py"}}'},
                    }
                ],
            })
            messages.append({
                "role": "tool",
                "tool_call_id": f"call_{i}",
                "content": (f"def helper_{i}(x):\n    # routine implementation line {i}\n    return x + {i}\n") * 85,
            })
            messages.append({"role": "assistant", "content": f"Reviewed src/mod_{i}.py and found no blockers."})

        messages.append({"role": "user", "content": "Which Redis lock key does billing reconciliation use?"})

        orig_tokens = estimate_messages_tokens(messages, cfg.chars_per_token)
        tools_tokens = estimate_json_tokens(tools, cfg.chars_per_token)
        assert orig_tokens + tools_tokens > 16384  # confirms input would overflow a 16K engine directly!

        out_msgs, meta = mgr.rewrite_chat_messages(
            messages,
            tools=tools,
            has_tools=True,
            backend_context_tokens=16384,
            requested_max_tokens=2048,
        )
        assert meta["active"] is True
        assert meta["mode"] == "multiturn"
        assert meta["estimated_sent_tokens"] <= meta["effective_input_budget"]
        assert meta["estimated_sent_tokens"] + meta["tools_tokens"] <= 16384 - 2048
        _assert_valid_tool_pairing(out_msgs)

        # Early fact evicted from recent window must be recalled into the final user message
        joined_out = "\n".join(str(m.get("content", "")) for m in out_msgs)
        assert "kestrel:lock:v9" in joined_out
    finally:
        mgr.close_all()


def test_force_mode_overrides_adaptive_passthrough(tmp_path: Path) -> None:
    mgr = OrbitalSessionManager(tmp_path, OrbitalConfig(default_backend_context_tokens=32768))
    try:
        messages = [
            {"role": "user", "content": "Early fact: server port is 9911."},
            {"role": "assistant", "content": "Got it."},
            {"role": "user", "content": "Turn 2 filler."},
            {"role": "assistant", "content": "Ack 2."},
            {"role": "user", "content": "Turn 3 filler."},
            {"role": "assistant", "content": "Ack 3."},
            {"role": "user", "content": "Turn 4 filler."},
            {"role": "assistant", "content": "Ack 4."},
            {"role": "user", "content": "What is the server port?"},
        ]
        # Default adaptive mode passes through verbatim
        _, meta_adaptive = mgr.rewrite_chat_messages(messages, backend_context_tokens=32768, force=False)
        assert meta_adaptive["active"] is False

        # Explicit force mode engages Orbital Memory
        out_force, meta_force = mgr.rewrite_chat_messages(messages, backend_context_tokens=32768, force=True)
        assert meta_force["active"] is True
        assert any("9911" in str(m.get("content", "")) for m in out_force)
    finally:
        mgr.close_all()


def test_giant_tool_output_on_tight_backend_stays_in_budget_and_recalls(tmp_path: Path) -> None:
    """A single giant tool dump exceeding backend context is indexed and bounded while preserving tool pairing."""
    cfg = OrbitalConfig(default_backend_context_tokens=8192, output_reserve_tokens=1024)
    mgr = OrbitalSessionManager(tmp_path, cfg)
    try:
        filler = "\n".join(
            f"2026-12-15T10:{i % 60:02d}:00Z INFO worker-node heartbeat status=ok queue_depth=0"
            for i in range(600)
        )
        giant_log = (
            "=== BEGIN SERVER LOG ===\n"
            + filler
            + "\n2026-12-15T10:42:17Z ERROR payment-gateway raised ERR_LEDGER_LOCK_7741 on shard-eu3\n"
            + filler
            + "\n=== END SERVER LOG ==="
        )
        messages = [
            {"role": "system", "content": "You are an incident responder."},
            {"role": "user", "content": "Inspect the server log and tell me which ERR_* code payment-gateway raised."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "call_log", "type": "function", "function": {"name": "read_log", "arguments": '{"file":"srv.log"}'}}
                ],
            },
            {"role": "tool", "tool_call_id": "call_log", "content": giant_log},
        ]

        out_msgs, meta = mgr.rewrite_chat_messages(
            messages,
            has_tools=True,
            backend_context_tokens=8192,
            requested_max_tokens=1024,
        )
        assert meta["active"] is True
        assert meta["estimated_sent_tokens"] <= meta["effective_input_budget"]
        _assert_valid_tool_pairing(out_msgs)
        joined = "\n".join(str(m.get("content", "")) for m in out_msgs)
        assert "ERR_LEDGER_LOCK_7741" in joined
    finally:
        mgr.close_all()


def test_multipart_list_content_preserved_with_recall(tmp_path: Path) -> None:
    mgr = OrbitalSessionManager(tmp_path, OrbitalConfig(default_backend_context_tokens=16384))
    try:
        messages = [
            {"role": "user", "content": "Critical reference: failover cluster is eu-north-4."},
            {"role": "assistant", "content": "Noted."},
            {"role": "user", "content": "Turn 2."},
            {"role": "assistant", "content": "Ack 2."},
            {"role": "user", "content": "Turn 3."},
            {"role": "assistant", "content": "Ack 3."},
            {"role": "user", "content": "Turn 4."},
            {"role": "assistant", "content": "Ack 4."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Which failover cluster did we configure?"},
                ],
            },
        ]
        out_msgs, meta = mgr.rewrite_chat_messages(messages, force=True, backend_context_tokens=16384)
        assert meta["active"] is True
        last_content = out_msgs[-1]["content"]
        assert isinstance(last_content, list)
        assert "eu-north-4" in last_content[0]["text"]
    finally:
        mgr.close_all()
