"""Deterministic discrete-event simulation primitives.

Combines SimPy-style capacity resources and event scheduling with WorldLoom's
cryptographically keyed substreams, counterfactual forking, and non-homogeneous
Poisson processes (Lewis-Shedler thinning with diurnal curves, cron spikes, and
Hawkes-style self-exciting bursts).
"""

from __future__ import annotations

import copy
import hashlib
import heapq
import math
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

NS_PER_SEC: int = 1_000_000_000


class SeededRNG:
    """Deterministic PRNG with SHA-256 keyed independent substreams.

    Deriving a substream via :meth:`derive` hashes ``(namespace, seed)`` with
    SHA-256 so that adding, removing, or reordering actors/observers never
    perturbs any other stream.
    """

    def __init__(self, seed: int | str = 0, *, namespace: str = "root") -> None:
        self._seed_material = f"{namespace}:{seed}"
        self._namespace = namespace
        digest = hashlib.sha256(self._seed_material.encode("utf-8")).digest()
        # Use 256-bit integer seed derived from SHA-256 digest.
        self._int_seed = int.from_bytes(digest, "big")
        self._rng = random.Random(self._int_seed)

    @classmethod
    def derive(cls, namespace: str, seed: int | str) -> "SeededRNG":
        """Create an independent substream keyed by ``(namespace, seed)``."""
        return cls(seed=seed, namespace=namespace)

    def substream(self, namespace: str) -> "SeededRNG":
        """Derive a child substream from this RNG's seed material without
        advancing this RNG's internal state."""
        return SeededRNG.derive(f"{self._namespace}/{namespace}", self._seed_material)

    @property
    def namespace(self) -> str:
        return self._namespace

    @property
    def seed_material(self) -> str:
        return self._seed_material

    def clone(self) -> "SeededRNG":
        """Return an exact copy preserving the current PRNG state."""
        cloned = object.__new__(SeededRNG)
        cloned._seed_material = self._seed_material
        cloned._namespace = self._namespace
        cloned._int_seed = self._int_seed
        cloned._rng = random.Random()
        cloned._rng.setstate(self._rng.getstate())
        return cloned

    def getstate(self) -> Any:
        return self._rng.getstate()

    def setstate(self, state: Any) -> None:
        self._rng.setstate(state)

    # Delegated sampling methods
    def random(self) -> float:
        return self._rng.random()

    def uniform(self, a: float, b: float) -> float:
        return self._rng.uniform(a, b)

    def randint(self, a: int, b: int) -> int:
        return self._rng.randint(a, b)

    def gauss(self, mu: float = 0.0, sigma: float = 1.0) -> float:
        return self._rng.gauss(mu, sigma)

    def lognormvariate(self, mu: float, sigma: float) -> float:
        return self._rng.lognormvariate(mu, sigma)

    def expovariate(self, lambd: float) -> float:
        return self._rng.expovariate(lambd)

    def choice(self, seq: Sequence[Any]) -> Any:
        return self._rng.choice(seq)

    def choices(
        self,
        population: Sequence[Any],
        weights: Sequence[float] | None = None,
        *,
        k: int = 1,
    ) -> list[Any]:
        return self._rng.choices(population, weights=weights, k=k)

    def shuffle(self, x: list[Any]) -> None:
        self._rng.shuffle(x)

    def sample(self, population: Sequence[Any], k: int) -> list[Any]:
        return self._rng.sample(population, k)


@dataclass
class SimClock:
    """Monotonic simulation clock tracked in integer nanoseconds."""

    start_ns: int = 0
    now_ns: int = 0

    def __post_init__(self) -> None:
        if self.now_ns < self.start_ns:
            self.now_ns = self.start_ns

    @property
    def now_s(self) -> float:
        """Elapsed simulation time in seconds since ``start_ns``."""
        return (self.now_ns - self.start_ns) / NS_PER_SEC

    @property
    def epoch_s(self) -> float:
        """Absolute timestamp in seconds."""
        return self.now_ns / NS_PER_SEC

    def advance_to(self, ts_ns: int) -> None:
        if ts_ns < self.now_ns:
            raise ValueError(
                f"Cannot move SimClock backwards: {ts_ns} < {self.now_ns}"
            )
        self.now_ns = ts_ns

    def to_ns(self, elapsed_s: float) -> int:
        return self.start_ns + round(elapsed_s * NS_PER_SEC)

    def clone(self) -> "SimClock":
        return SimClock(start_ns=self.start_ns, now_ns=self.now_ns)


@dataclass
class EventHandle:
    """Handle returned by :meth:`Environment.schedule` allowing cancellation."""

    ts_ns: int
    seq_id: int
    cancelled: bool = False

    def cancel(self) -> None:
        self.cancelled = True


@dataclass(order=True)
class _QueueItem:
    ts_ns: int
    seq_id: int
    handle: EventHandle = field(compare=False)
    fn: Callable[..., Any] = field(compare=False)
    args: tuple[Any, ...] = field(compare=False, default=())
    kwargs: dict[str, Any] = field(compare=False, default_factory=dict)


@dataclass
class EnvSnapshot:
    """Point-in-time snapshot of an :class:`Environment`."""

    clock: SimClock
    rng_state: Any
    seed: int | str
    seq: int
    queue: list[_QueueItem]
    state: dict[str, Any]
    events_executed: int


class Environment:
    """Deterministic discrete-event simulation environment.

    Events are ordered in a min-heap keyed strictly by ``(ts_ns, seq_id)``,
    guaranteeing deterministic tie-breaking across platforms and runs.
    Supports :meth:`snapshot` / :meth:`restore` and counterfactual
    :meth:`fork`.
    """

    def __init__(
        self,
        seed: int | str = 0,
        *,
        start_ns: int = 0,
        state: dict[str, Any] | None = None,
    ) -> None:
        self.seed = seed
        self.clock = SimClock(start_ns=start_ns, now_ns=start_ns)
        self.rng = SeededRNG.derive("env", seed)
        self.state: dict[str, Any] = dict(state) if state is not None else {}
        self._queue: list[_QueueItem] = []
        self._seq: int = 0
        self._events_executed: int = 0

    @property
    def now_ns(self) -> int:
        return self.clock.now_ns

    @property
    def now_s(self) -> float:
        return self.clock.now_s

    @property
    def pending_count(self) -> int:
        return sum(1 for item in self._queue if not item.handle.cancelled)

    @property
    def events_executed(self) -> int:
        return self._events_executed

    def derive_rng(self, namespace: str) -> SeededRNG:
        """Derive an independent :class:`SeededRNG` keyed by ``(namespace, self.seed)``."""
        return SeededRNG.derive(namespace, self.seed)

    def schedule(
        self,
        delay_s: float,
        fn: Callable[..., Any],
        *args: Any,
        **kwargs: Any,
    ) -> EventHandle:
        """Schedule ``fn(*args, **kwargs)`` to execute after ``delay_s`` seconds."""
        if delay_s < 0:
            raise ValueError(f"delay_s must be non-negative, got {delay_s}")
        ts_ns = self.clock.now_ns + round(delay_s * NS_PER_SEC)
        return self._enqueue(ts_ns, fn, args, kwargs)

    def schedule_at(
        self,
        ts_s: float,
        fn: Callable[..., Any],
        *args: Any,
        **kwargs: Any,
    ) -> EventHandle:
        """Schedule ``fn(*args, **kwargs)`` at elapsed time ``ts_s`` seconds."""
        ts_ns = self.clock.to_ns(ts_s)
        if ts_ns < self.clock.now_ns:
            raise ValueError(
                f"Cannot schedule in the past: {ts_ns} < {self.clock.now_ns}"
            )
        return self._enqueue(ts_ns, fn, args, kwargs)

    def _enqueue(
        self,
        ts_ns: int,
        fn: Callable[..., Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> EventHandle:
        seq_id = self._seq
        self._seq += 1
        handle = EventHandle(ts_ns=ts_ns, seq_id=seq_id)
        heapq.heappush(
            self._queue,
            _QueueItem(
                ts_ns=ts_ns,
                seq_id=seq_id,
                handle=handle,
                fn=fn,
                args=args,
                kwargs=kwargs,
            ),
        )
        return handle

    def step(self) -> bool:
        """Pop and execute the next non-cancelled event.

        Returns ``True`` if an event was executed, ``False`` if the queue is empty.
        """
        while self._queue:
            item = heapq.heappop(self._queue)
            if item.handle.cancelled:
                continue
            self.clock.advance_to(item.ts_ns)
            self._events_executed += 1
            item.fn(*item.args, **item.kwargs)
            return True
        return False

    def run(
        self,
        until_s: float | None = None,
        *,
        max_events: int | None = None,
    ) -> int:
        """Run the simulation until ``until_s`` (elapsed seconds) or queue exhaustion.

        Returns the number of events executed during this call.
        """
        until_ns = self.clock.to_ns(until_s) if until_s is not None else None
        executed = 0

        while self._queue:
            if max_events is not None and executed >= max_events:
                break
            nxt = self._queue[0]
            if nxt.handle.cancelled:
                heapq.heappop(self._queue)
                continue
            if until_ns is not None and nxt.ts_ns > until_ns:
                break
            heapq.heappop(self._queue)
            self.clock.advance_to(nxt.ts_ns)
            self._events_executed += 1
            executed += 1
            nxt.fn(*nxt.args, **nxt.kwargs)

        if until_ns is not None and until_ns > self.clock.now_ns:
            self.clock.advance_to(until_ns)

        return executed

    def snapshot(self) -> EnvSnapshot:
        """Capture a restorable snapshot of the environment."""
        copied_queue = [
            _QueueItem(
                ts_ns=item.ts_ns,
                seq_id=item.seq_id,
                handle=EventHandle(
                    ts_ns=item.handle.ts_ns,
                    seq_id=item.handle.seq_id,
                    cancelled=item.handle.cancelled,
                ),
                fn=item.fn,
                args=copy.deepcopy(item.args),
                kwargs=copy.deepcopy(item.kwargs),
            )
            for item in self._queue
        ]
        return EnvSnapshot(
            clock=self.clock.clone(),
            rng_state=copy.deepcopy(self.rng.getstate()),
            seed=self.seed,
            seq=self._seq,
            queue=copied_queue,
            state=copy.deepcopy(self.state),
            events_executed=self._events_executed,
        )

    def restore(self, snap: EnvSnapshot) -> None:
        """Restore the environment to a previously captured :class:`EnvSnapshot`."""
        self.clock = snap.clock.clone()
        self.seed = snap.seed
        self.rng = SeededRNG.derive("env", snap.seed)
        self.rng.setstate(copy.deepcopy(snap.rng_state))
        self._seq = snap.seq
        self._events_executed = snap.events_executed
        self.state = copy.deepcopy(snap.state)
        self._queue = [
            _QueueItem(
                ts_ns=item.ts_ns,
                seq_id=item.seq_id,
                handle=EventHandle(
                    ts_ns=item.handle.ts_ns,
                    seq_id=item.handle.seq_id,
                    cancelled=item.handle.cancelled,
                ),
                fn=item.fn,
                args=copy.deepcopy(item.args),
                kwargs=copy.deepcopy(item.kwargs),
            )
            for item in snap.queue
        ]
        heapq.heapify(self._queue)

    def fork(self, branch_seed: int | str | None = None) -> "Environment":
        """Create an independent counterfactual branch of this environment.

        The forked environment starts from an exact copy of the current clock,
        pending queue, and ``state``. If ``branch_seed`` is supplied, the
        branch receives a fresh deterministically derived RNG keyed by
        ``(self.seed, branch_seed)`` so trajectories diverge cleanly while
        the parent remains untouched.
        """
        snap = self.snapshot()
        branch = Environment(seed=self.seed, start_ns=self.clock.start_ns)
        branch.restore(snap)
        if branch_seed is not None:
            branch.seed = f"{self.seed}:fork:{branch_seed}"
            branch.rng = SeededRNG.derive("env", branch.seed)
        return branch


@dataclass
class ResourceLease:
    """Represents a single request/grant against a :class:`Resource`."""

    request_id: int
    requested_ns: int
    acquired_ns: int | None = None
    released_ns: int | None = None
    _on_acquire: Callable[["ResourceLease"], Any] | None = field(
        default=None, repr=False
    )
    _hold_s: float | None = field(default=None, repr=False)
    _on_release: Callable[[], Any] | None = field(default=None, repr=False)

    @property
    def wait_s(self) -> float:
        if self.acquired_ns is None:
            return 0.0
        return (self.acquired_ns - self.requested_ns) / NS_PER_SEC


class Resource:
    """SimPy-style capacity-constrained resource with FIFO queueing and
    utilization metrics."""

    def __init__(
        self,
        env: Environment,
        capacity: int = 1,
        name: str = "resource",
    ) -> None:
        if capacity < 1:
            raise ValueError(f"Resource capacity must be >= 1, got {capacity}")
        self.env = env
        self.capacity = capacity
        self.name = name

        self._in_use: int = 0
        self._waiters: deque[ResourceLease] = deque()
        self._active: dict[int, ResourceLease] = {}
        self._next_id: int = 0

        # Metrics
        self._created_ns: int = env.now_ns
        self._last_change_ns: int = env.now_ns
        self._busy_area_ns: int = 0  # integral of in_use * dt_ns
        self._total_requests: int = 0
        self._completed_requests: int = 0
        self._total_wait_ns: int = 0
        self._acquired_count: int = 0
        self._max_queue_length: int = 0

    @property
    def in_use(self) -> int:
        return self._in_use

    @property
    def available(self) -> int:
        return self.capacity - self._in_use

    @property
    def queue_length(self) -> int:
        return len(self._waiters)

    @property
    def total_requests(self) -> int:
        return self._total_requests

    @property
    def completed_requests(self) -> int:
        return self._completed_requests

    @property
    def max_queue_length(self) -> int:
        return self._max_queue_length

    @property
    def average_wait_s(self) -> float:
        if self._acquired_count == 0:
            return 0.0
        return (self._total_wait_ns / self._acquired_count) / NS_PER_SEC

    def _accumulate_busy(self, now_ns: int) -> None:
        dt = now_ns - self._last_change_ns
        if dt > 0:
            self._busy_area_ns += self._in_use * dt
            self._last_change_ns = now_ns

    def utilization(self, until_s: float | None = None) -> float:
        """Time-weighted average utilization in ``[0.0, 1.0]``."""
        end_ns = (
            self.env.clock.to_ns(until_s)
            if until_s is not None
            else self.env.now_ns
        )
        elapsed_ns = end_ns - self._created_ns
        if elapsed_ns <= 0:
            return 0.0
        extra_area = self._in_use * max(0, end_ns - self._last_change_ns)
        return (self._busy_area_ns + extra_area) / (self.capacity * elapsed_ns)

    def request(
        self,
        *,
        on_acquire: Callable[[ResourceLease], Any] | None = None,
        hold_s: float | None = None,
        on_release: Callable[[], Any] | None = None,
    ) -> ResourceLease:
        """Request one unit of capacity.

        If capacity is available, grants immediately; otherwise enqueues in FIFO
        order. When ``hold_s`` is provided, automatically schedules release
        after ``hold_s`` seconds from acquisition.
        """
        lease = ResourceLease(
            request_id=self._next_id,
            requested_ns=self.env.now_ns,
            _on_acquire=on_acquire,
            _hold_s=hold_s,
            _on_release=on_release,
        )
        self._next_id += 1
        self._total_requests += 1

        if self._in_use < self.capacity:
            self._grant(lease)
        else:
            self._waiters.append(lease)
            if len(self._waiters) > self._max_queue_length:
                self._max_queue_length = len(self._waiters)
        return lease

    def _grant(self, lease: ResourceLease) -> None:
        now_ns = self.env.now_ns
        self._accumulate_busy(now_ns)
        self._in_use += 1
        lease.acquired_ns = now_ns
        self._active[lease.request_id] = lease
        self._acquired_count += 1
        self._total_wait_ns += now_ns - lease.requested_ns

        if lease._on_acquire is not None:
            lease._on_acquire(lease)
        if lease._hold_s is not None:
            self.env.schedule(lease._hold_s, self.release, lease)

    def release(self, lease: ResourceLease) -> None:
        """Release a previously acquired :class:`ResourceLease`."""
        if lease.request_id not in self._active:
            raise ValueError(f"Lease {lease.request_id} is not currently active")
        now_ns = self.env.now_ns
        self._accumulate_busy(now_ns)
        del self._active[lease.request_id]
        self._in_use -= 1
        lease.released_ns = now_ns
        self._completed_requests += 1

        if lease._on_release is not None:
            lease._on_release()

        if self._waiters and self._in_use < self.capacity:
            next_lease = self._waiters.popleft()
            self._grant(next_lease)


@dataclass(frozen=True)
class CronSpike:
    """Periodic cron/batch arrival-rate spike for :class:`NHPPProcess`."""

    period_s: float
    offset_s: float = 0.0
    width_s: float = 60.0
    rate_boost: float = 1.0

    def intensity_at(self, t_s: float) -> float:
        if self.period_s <= 0 or self.width_s <= 0 or self.rate_boost <= 0:
            return 0.0
        phase = (t_s - self.offset_s) % self.period_s
        dist = min(phase, self.period_s - phase)
        # Smooth Gaussian pulse centered at offset_s (mod period_s)
        sigma = self.width_s / 2.0
        return self.rate_boost * math.exp(-0.5 * (dist / sigma) ** 2)


@dataclass
class NHPPProcess:
    """Non-homogeneous Poisson process with Lewis-Shedler thinning.

    Supports:
    - Diurnal cosine modulation (``diurnal_amplitude``, ``diurnal_peak_hour``)
    - Periodic cron/batch spikes (``cron_spikes``)
    - Hawkes-style self-exciting bursty clusters (``hawkes_alpha``, ``hawkes_beta``)
    """

    base_rate: float
    diurnal_amplitude: float = 0.0
    diurnal_peak_hour: float = 14.0
    period_s: float = 86400.0
    cron_spikes: tuple[CronSpike, ...] = ()
    hawkes_alpha: float = 0.0
    hawkes_beta: float = 1.0

    def __post_init__(self) -> None:
        if self.base_rate < 0:
            raise ValueError("base_rate must be non-negative")
        if not (0.0 <= self.diurnal_amplitude <= 1.0):
            raise ValueError("diurnal_amplitude must be in [0.0, 1.0]")
        if self.hawkes_alpha < 0 or self.hawkes_beta <= 0:
            raise ValueError("hawkes_alpha must be >= 0 and hawkes_beta > 0")
        if isinstance(self.cron_spikes, list):
            self.cron_spikes = tuple(self.cron_spikes)

    def background_intensity(self, t_s: float) -> float:
        """Deterministic background intensity (diurnal + cron spikes)."""
        rate = self.base_rate
        if self.diurnal_amplitude > 0.0 and self.period_s > 0.0:
            peak_s = self.diurnal_peak_hour * 3600.0
            angle = 2.0 * math.pi * (t_s - peak_s) / self.period_s
            rate *= 1.0 + self.diurnal_amplitude * math.cos(angle)
        for spike in self.cron_spikes:
            rate += spike.intensity_at(t_s)
        return max(0.0, rate)

    def intensity(self, t_s: float, history: Sequence[float] = ()) -> float:
        """Total instantaneous intensity including Hawkes self-excitation."""
        rate = self.background_intensity(t_s)
        if self.hawkes_alpha > 0.0 and history:
            excitation = 0.0
            for prev_t in history:
                dt = t_s - prev_t
                if dt >= 0.0:
                    val = math.exp(-self.hawkes_beta * dt)
                    if val > 1e-12:
                        excitation += val
            rate += self.hawkes_alpha * excitation
        return max(0.0, rate)

    def background_upper_bound(self) -> float:
        """Exact analytical upper bound for the background intensity."""
        bound = self.base_rate * (1.0 + self.diurnal_amplitude)
        for spike in self.cron_spikes:
            bound += max(0.0, spike.rate_boost)
        return bound

    def sample_arrivals(
        self,
        t_start_s: float,
        t_end_s: float,
        rng: SeededRNG,
        *,
        max_arrivals: int = 100_000,
    ) -> list[float]:
        """Sample arrival timestamps in ``[t_start_s, t_end_s)`` via
        Lewis-Shedler / Ogata thinning."""
        if t_end_s <= t_start_s:
            return []
        bg_max = self.background_upper_bound()
        if bg_max <= 0.0 and self.hawkes_alpha <= 0.0:
            return []

        arrivals: list[float] = []
        t = t_start_s
        # Track running Hawkes excitation S(t) = sum exp(-beta * (t - t_i))
        hawkes_s = 0.0

        while t < t_end_s and len(arrivals) < max_arrivals:
            lam_bar = bg_max + self.hawkes_alpha * hawkes_s
            if lam_bar <= 0.0:
                break
            dt = rng.expovariate(lam_bar)
            t_cand = t + dt
            if t_cand >= t_end_s:
                break

            if self.hawkes_alpha > 0.0 and hawkes_s > 0.0:
                hawkes_s *= math.exp(-self.hawkes_beta * dt)

            lam_t = self.background_intensity(t_cand) + self.hawkes_alpha * hawkes_s
            t = t_cand

            if rng.random() * lam_bar <= lam_t:
                arrivals.append(t)
                if self.hawkes_alpha > 0.0:
                    hawkes_s += 1.0

        return arrivals

    def next_arrival(
        self,
        t_now_s: float,
        t_end_s: float,
        rng: SeededRNG,
        history: Sequence[float] = (),
    ) -> float | None:
        """Sample the single next arrival in ``[t_now_s, t_end_s)``."""
        if t_end_s <= t_now_s:
            return None
        bg_max = self.background_upper_bound()
        hawkes_s = 0.0
        if self.hawkes_alpha > 0.0 and history:
            for prev_t in history:
                dt = t_now_s - prev_t
                if dt >= 0.0:
                    hawkes_s += math.exp(-self.hawkes_beta * dt)

        t = t_now_s
        while t < t_end_s:
            lam_bar = bg_max + self.hawkes_alpha * hawkes_s
            if lam_bar <= 0.0:
                return None
            dt = rng.expovariate(lam_bar)
            t_cand = t + dt
            if t_cand >= t_end_s:
                return None
            if self.hawkes_alpha > 0.0 and hawkes_s > 0.0:
                hawkes_s *= math.exp(-self.hawkes_beta * dt)
            lam_t = self.background_intensity(t_cand) + self.hawkes_alpha * hawkes_s
            t = t_cand
            if rng.random() * lam_bar <= lam_t:
                return t
        return None
