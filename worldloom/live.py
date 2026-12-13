"""Live HTTP traffic runner for evaluating real local or Docker services
(inspired by LARIAT and Locust)."""

from __future__ import annotations

import math
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Sequence

from .des import SeededRNG


@dataclass(frozen=True)
class HttpStep:
    """Single HTTP request step executed by a live simulated actor."""

    method: str = "GET"
    path: str = "/"
    headers: dict[str, str] = field(default_factory=dict)
    body: bytes | str | None = None
    expected_status: tuple[int, ...] = (200,)
    timeout_s: float = 5.0


@dataclass(frozen=True)
class LiveActorSpec:
    """Specification for a background live-traffic actor."""

    actor_id: str
    steps: tuple[HttpStep, ...]
    think_time_s: float = 0.02

    def __post_init__(self) -> None:
        if isinstance(self.steps, list):
            object.__setattr__(self, "steps", tuple(self.steps))


@dataclass(frozen=True)
class OutageWindow:
    """Contiguous window of failed requests observed during live traffic."""

    start_s: float
    end_s: float
    duration_s: float
    failed_requests: int


@dataclass(frozen=True)
class LiveAvailabilityReport:
    """Summary report of live HTTP availability and latency metrics."""

    total_requests: int
    succeeded: int
    failed: int
    uptime_ratio: float
    max_consecutive_failures: int
    outage_windows: tuple[OutageWindow, ...]
    p50_ms: float
    p95_ms: float


@dataclass(frozen=True)
class _RequestSample:
    ts_s: float
    ok: bool
    latency_ms: float
    status_code: int | None
    actor_id: str


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return sorted_vals[lo]
    frac = rank - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


class LiveTrafficRunner:
    """Background thread driver executing simulated actor HTTP workflows
    against real local or Docker HTTP endpoints."""

    def __init__(
        self,
        base_url: str,
        actors: Sequence[LiveActorSpec],
        *,
        seed: int | str = 0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.actors = list(actors)
        self.seed = seed

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._threads: list[threading.Thread] = []
        self._samples: list[_RequestSample] = []
        self._started_at: float | None = None
        self._max_requests: int | None = None
        self._request_counter: int = 0

    def _claim_request_slot(self) -> bool:
        with self._lock:
            if self._max_requests is not None and self._request_counter >= self._max_requests:
                self._stop_event.set()
                return False
            self._request_counter += 1
            return True

    def _execute_step(self, actor_id: str, step: HttpStep) -> None:
        url = f"{self.base_url}/{step.path.lstrip('/')}" if step.path else self.base_url
        data: bytes | None = None
        if isinstance(step.body, str):
            data = step.body.encode("utf-8")
        elif isinstance(step.body, bytes):
            data = step.body

        req = urllib.request.Request(
            url=url,
            data=data,
            headers=dict(step.headers),
            method=step.method.upper(),
        )

        t0 = time.monotonic()
        status_code: int | None = None
        ok = False
        try:
            with urllib.request.urlopen(req, timeout=step.timeout_s) as resp:
                status_code = getattr(resp, "status", resp.getcode())
                resp.read()
                ok = status_code in step.expected_status
        except urllib.error.HTTPError as exc:
            status_code = exc.code
            ok = status_code in step.expected_status
        except Exception:
            ok = False

        elapsed_ms = (time.monotonic() - t0) * 1000.0
        rel_ts = t0 - (self._started_at if self._started_at is not None else t0)

        with self._lock:
            self._samples.append(
                _RequestSample(
                    ts_s=rel_ts,
                    ok=ok,
                    latency_ms=elapsed_ms,
                    status_code=status_code,
                    actor_id=actor_id,
                )
            )

    def _worker_loop(self, spec: LiveActorSpec, deadline: float | None) -> None:
        rng = SeededRNG.derive(f"live:{spec.actor_id}", self.seed)
        step_idx = 0
        while not self._stop_event.is_set():
            if deadline is not None and time.monotonic() >= deadline:
                break
            if not spec.steps:
                break
            if not self._claim_request_slot():
                break
            step = spec.steps[step_idx % len(spec.steps)]
            step_idx += 1
            self._execute_step(spec.actor_id, step)

            if spec.think_time_s > 0 and not self._stop_event.is_set():
                jitter = spec.think_time_s * (0.8 + 0.4 * rng.random())
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    jitter = min(jitter, remaining)
                self._stop_event.wait(timeout=max(0.0, jitter))

    def start(
        self,
        *,
        duration_s: float | None = None,
        max_requests: int | None = None,
    ) -> None:
        """Start background actor threads."""
        if self._threads:
            raise RuntimeError("LiveTrafficRunner is already running")
        self._stop_event.clear()
        with self._lock:
            self._samples.clear()
            self._request_counter = 0
            self._max_requests = max_requests
            self._started_at = time.monotonic()

        deadline = (
            self._started_at + duration_s if duration_s is not None else None
        )
        for spec in self.actors:
            t = threading.Thread(
                target=self._worker_loop,
                args=(spec, deadline),
                name=f"worldloom-live-{spec.actor_id}",
                daemon=True,
            )
            self._threads.append(t)
            t.start()

    def stop(self, timeout_s: float = 5.0) -> LiveAvailabilityReport:
        """Signal actors to stop, join threads, and return the report."""
        self._stop_event.set()
        for t in self._threads:
            t.join(timeout=timeout_s)
        self._threads.clear()
        return self.report()

    def wait(self, timeout_s: float | None = None) -> LiveAvailabilityReport:
        """Wait for all actor threads to finish naturally and return the report."""
        for t in self._threads:
            t.join(timeout=timeout_s)
        self._threads.clear()
        return self.report()

    def run(
        self,
        *,
        duration_s: float | None = None,
        max_requests: int | None = None,
    ) -> LiveAvailabilityReport:
        """Start traffic, wait for completion, and return the availability report."""
        if duration_s is None and max_requests is None:
            raise ValueError("Provide duration_s and/or max_requests")
        self.start(duration_s=duration_s, max_requests=max_requests)
        return self.wait()

    def report(self) -> LiveAvailabilityReport:
        """Compute a :class:`LiveAvailabilityReport` from collected samples."""
        with self._lock:
            samples = sorted(self._samples, key=lambda s: s.ts_s)

        total = len(samples)
        if total == 0:
            return LiveAvailabilityReport(
                total_requests=0,
                succeeded=0,
                failed=0,
                uptime_ratio=1.0,
                max_consecutive_failures=0,
                outage_windows=(),
                p50_ms=0.0,
                p95_ms=0.0,
            )

        succeeded = sum(1 for s in samples if s.ok)
        failed = total - succeeded
        uptime_ratio = succeeded / total

        latencies = sorted(s.latency_ms for s in samples)
        p50_ms = _percentile(latencies, 50.0)
        p95_ms = _percentile(latencies, 95.0)

        max_consec = 0
        curr_consec = 0
        outages: list[OutageWindow] = []
        win_start: float | None = None
        win_end: float = 0.0

        for s in samples:
            if not s.ok:
                curr_consec += 1
                if curr_consec > max_consec:
                    max_consec = curr_consec
                if win_start is None:
                    win_start = s.ts_s
                win_end = s.ts_s
            else:
                if win_start is not None:
                    outages.append(
                        OutageWindow(
                            start_s=win_start,
                            end_s=win_end,
                            duration_s=max(0.0, win_end - win_start),
                            failed_requests=curr_consec,
                        )
                    )
                    win_start = None
                    curr_consec = 0

        if win_start is not None:
            outages.append(
                OutageWindow(
                    start_s=win_start,
                    end_s=win_end,
                    duration_s=max(0.0, win_end - win_start),
                    failed_requests=curr_consec,
                )
            )

        return LiveAvailabilityReport(
            total_requests=total,
            succeeded=succeeded,
            failed=failed,
            uptime_ratio=uptime_ratio,
            max_consecutive_failures=max_consec,
            outage_windows=tuple(outages),
            p50_ms=p50_ms,
            p95_ms=p95_ms,
        )
