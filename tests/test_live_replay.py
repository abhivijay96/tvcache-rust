#!/usr/bin/env python3
"""Exercises live_replay.py end to end against the real server binary. Follows
this directory's existing convention (plain asserts, run as a script) rather
than a test framework, since live_replay.py manages its own server lifecycle
and doesn't need a server already running in another terminal.

Run from the tests/ directory:
    uv run test_live_replay.py
or:
    python3 test_live_replay.py
"""
import json
import socket
import sys
import tempfile
from pathlib import Path

from live_replay import (
    LiveServer,
    ReplayCall,
    export_csv,
    load_calls_jsonl,
    run_live_sweep,
)

BINARY = Path(__file__).resolve().parents[1] / "target" / "release" / "tvcache"


def port_is_open(host="127.0.0.1", port=7878, timeout=0.3) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def test_server_lifecycle():
    assert not port_is_open(), "server should not be running before the test starts"
    with LiveServer(BINARY, "ttl_and_watermark", high_watermark_mb=1, low_watermark_mb=0):
        assert port_is_open(), "server should be reachable inside the context manager"
    assert not port_is_open(), "server should be stopped after the context manager exits"
    print("PASS test_server_lifecycle")


def test_load_calls_jsonl_filters_direct_mode():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "calls.jsonl"
        rows = [
            {"mode": "direct", "repetition": 0, "call_index": 0, "arguments": {"sql": "A"},
             "elapsed_ms": 1.0, "result": {"ok": True}},
            {"mode": "cold", "repetition": 0, "call_index": 1, "arguments": {"sql": "B"},
             "elapsed_ms": 2.0, "result": {"ok": True}},
            {"mode": "direct", "repetition": 0, "call_index": 2, "arguments": {"sql": "C"},
             "elapsed_ms": 3.0, "result": {"ok": True}},
        ]
        path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        calls = load_calls_jsonl(path)
        assert len(calls) == 2, f"expected 2 direct-mode calls, got {len(calls)}"
        assert all(isinstance(c, ReplayCall) for c in calls)
    print("PASS test_load_calls_jsonl_filters_direct_mode")


def test_repeated_call_is_a_hit_against_the_real_server():
    calls = [
        ReplayCall(task_id="t", key="k1", cost_ms=10.0, result={"ok": True}),
        ReplayCall(task_id="t", key="k1", cost_ms=10.0, result={"ok": True}),
        ReplayCall(task_id="t", key="k2", cost_ms=5.0, result={"ok": True}),
    ]
    results = run_live_sweep(
        calls, BINARY, ["ttl_and_watermark"], budgets_bytes=[100_000_000],
        pace_every=None, settle_seconds=0.2,
    )
    assert len(results) == 1
    r = results[0]
    assert (r.hits, r.misses) == (1, 2), f"expected 1 hit/2 misses, got {r.hits}/{r.misses}"
    assert r.time_saved_ms == 10.0
    assert len(r.call_latencies_ms) == 3, "one latency sample per call"
    assert r.median_call_latency_ms <= r.p95_call_latency_ms
    print("PASS test_repeated_call_is_a_hit_against_the_real_server")


def test_budget_actually_constrains_real_server_memory():
    # Large unique payloads so the budget difference is unambiguous, matching
    # the manual verification already done: ~100KB x 40 unique entries.
    calls = [
        ReplayCall(task_id="synthetic", key=f"key-{i}", cost_ms=50.0,
                   result={"ok": True, "rows": [["x" * 1000]] * 100})
        for i in range(40)
    ]
    results = run_live_sweep(
        calls, BINARY, ["ttl_and_watermark"], budgets_bytes=[1_000_000, 8_000_000],
        pace_every=None, settle_seconds=5.5,
    )
    tight, loose = results
    assert tight.final_used_bytes < loose.final_used_bytes, (
        f"tighter budget should retain less data: {tight.final_used_bytes} "
        f"was not less than {loose.final_used_bytes}"
    )
    assert tight.final_used_bytes <= 1_100_000, "tight budget should be roughly honored"
    print("PASS test_budget_actually_constrains_real_server_memory")


def test_export_csv_has_expected_shape(tmp_path=None):
    calls = [ReplayCall(task_id="t", key="k", cost_ms=1.0, result={"ok": True})]
    results = run_live_sweep(calls, BINARY, ["ttl_and_watermark"], budgets_bytes=[1_000_000],
                             pace_every=None, settle_seconds=0.2)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "out.csv"
        export_csv(results, out)
        rows = out.read_text().splitlines()
        assert len(rows) == 2, "header + one result row"
        header = rows[0].split(",")
        assert "median_call_latency_ms" in header
        assert "p95_call_latency_ms" in header
    print("PASS test_export_csv_has_expected_shape")


if __name__ == "__main__":
    if not BINARY.exists():
        sys.exit(f"Server binary not found at {BINARY}; run `cargo build --release` first")
    test_server_lifecycle()
    test_load_calls_jsonl_filters_direct_mode()
    test_repeated_call_is_a_hit_against_the_real_server()
    test_budget_actually_constrains_real_server_memory()
    test_export_csv_has_expected_shape()
    print("All live_replay tests passed")
