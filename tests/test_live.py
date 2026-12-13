"""Tests for worldloom.live (LiveTrafficRunner against a local HTTP server)."""

from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from worldloom.live import HttpStep, LiveActorSpec, LiveTrafficRunner


class _FlakyState:
    def __init__(self, fail_indices: set[int]) -> None:
        self.lock = threading.Lock()
        self.count = 0
        self.fail_indices = fail_indices


def _start_test_server(state: _FlakyState) -> tuple[ThreadingHTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            with state.lock:
                idx = state.count
                state.count += 1
            if idx in state.fail_indices:
                self.send_response(503)
                self.end_headers()
                self.wfile.write(b"unavailable")
            else:
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}"


def test_live_traffic_runner_healthy_service() -> None:
    server, base_url = _start_test_server(_FlakyState(set()))
    try:
        actors = [
            LiveActorSpec(
                actor_id="user-1",
                steps=(HttpStep(method="GET", path="/health"),),
                think_time_s=0.002,
            ),
            LiveActorSpec(
                actor_id="user-2",
                steps=(HttpStep(method="GET", path="/api"),),
                think_time_s=0.002,
            ),
        ]
        runner = LiveTrafficRunner(base_url, actors, seed=1)
        report = runner.run(max_requests=12)

        assert report.total_requests == 12
        assert report.succeeded == 12
        assert report.failed == 0
        assert report.uptime_ratio == pytest.approx(1.0)
        assert report.max_consecutive_failures == 0
        assert report.outage_windows == ()
        assert report.p50_ms >= 0.0
        assert report.p95_ms >= report.p50_ms
    finally:
        server.shutdown()
        server.server_close()


def test_live_traffic_runner_detects_outage_windows() -> None:
    # Single worker so request order is strictly deterministic:
    # requests 3, 4, 5 fail with 503 -> 1 outage window of 3 consecutive failures
    server, base_url = _start_test_server(_FlakyState({3, 4, 5}))
    try:
        actors = [
            LiveActorSpec(
                actor_id="probe",
                steps=(HttpStep(method="GET", path="/status"),),
                think_time_s=0.002,
            )
        ]
        runner = LiveTrafficRunner(base_url, actors, seed=2)
        report = runner.run(max_requests=10)

        assert report.total_requests == 10
        assert report.succeeded == 7
        assert report.failed == 3
        assert report.uptime_ratio == pytest.approx(0.7)
        assert report.max_consecutive_failures == 3
        assert len(report.outage_windows) == 1
        assert report.outage_windows[0].failed_requests == 3
    finally:
        server.shutdown()
        server.server_close()
