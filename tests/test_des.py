"""Tests for worldloom.des (SeededRNG, SimClock, Environment, Resource, NHPPProcess)."""

from __future__ import annotations

import pytest

from worldloom.des import (
    CronSpike,
    Environment,
    NHPPProcess,
    Resource,
    SeededRNG,
    SimClock,
)


def test_seeded_rng_independence_and_determinism() -> None:
    a1 = SeededRNG.derive("actor:alice", seed=42)
    b1 = SeededRNG.derive("actor:bob", seed=42)

    seq_a1 = [a1.random() for _ in range(10)]
    seq_b1 = [b1.random() for _ in range(10)]
    assert seq_a1 != seq_b1

    # Adding another actor ("charlie") before deriving alice/bob must not perturb them
    _ = SeededRNG.derive("actor:charlie", seed=42)
    a2 = SeededRNG.derive("actor:alice", seed=42)
    b2 = SeededRNG.derive("actor:bob", seed=42)
    assert [a2.random() for _ in range(10)] == seq_a1
    assert [b2.random() for _ in range(10)] == seq_b1

    # Cloning preserves exact stream position
    a_clone = a2.clone()
    assert [a2.random() for _ in range(5)] == [a_clone.random() for _ in range(5)]


def test_sim_clock_monotonic() -> None:
    clk = SimClock(start_ns=1_000_000_000)
    assert clk.now_s == 0.0
    clk.advance_to(2_500_000_000)
    assert clk.now_s == pytest.approx(1.5)
    with pytest.raises(ValueError):
        clk.advance_to(2_000_000_000)


def test_environment_deterministic_ordering_and_cancellation() -> None:
    env = Environment(seed=7)
    order: list[str] = []

    env.schedule(1.0, order.append, "first-at-1s")
    h_cancel = env.schedule(1.0, order.append, "cancelled")
    env.schedule(1.0, order.append, "second-at-1s")
    env.schedule(0.5, order.append, "at-0.5s")
    h_cancel.cancel()

    executed = env.run(until_s=2.0)
    assert executed == 3
    assert env.now_s == pytest.approx(2.0)
    assert order == ["at-0.5s", "first-at-1s", "second-at-1s"]


def test_environment_snapshot_restore_and_fork() -> None:
    env = Environment(seed=99, state={"log": []})

    def record(tag: str) -> None:
        env.state["log"].append((env.now_s, tag, round(env.rng.random(), 6)))

    env.schedule(1.0, record, "a")
    env.run(until_s=1.0)
    snap = env.snapshot()

    # Fork with two different branch seeds
    b1 = env.fork(branch_seed="branch-1")
    b2 = env.fork(branch_seed="branch-2")

    b1.schedule(1.0, lambda: b1.state["log"].append(("b1", b1.rng.random())))
    b2.schedule(1.0, lambda: b2.state["log"].append(("b2", b2.rng.random())))

    b1.run(until_s=5.0)
    b2.run(until_s=5.0)

    # Parent is completely untouched
    assert env.now_s == pytest.approx(1.0)
    assert len(env.state["log"]) == 1
    assert b1.now_s == pytest.approx(5.0)
    assert b2.now_s == pytest.approx(5.0)
    assert b1.state["log"][-1][1] != b2.state["log"][-1][1]

    # Advance parent then restore snapshot
    env.schedule(2.0, record, "after-snap")
    env.run(until_s=4.0)
    assert len(env.state["log"]) == 2
    env.restore(snap)
    assert env.now_s == pytest.approx(1.0)
    assert len(env.state["log"]) == 1


def test_resource_fifo_queue_and_utilization() -> None:
    env = Environment(seed=1)
    res = Resource(env, capacity=1, name="db-conn")
    acquired_order: list[tuple[int, float]] = []

    for i in range(3):
        idx = i
        res.request(
            hold_s=2.0,
            on_acquire=lambda lease, j=idx: acquired_order.append((j, env.now_s)),
        )

    assert res.in_use == 1
    assert res.queue_length == 2
    assert res.max_queue_length == 2

    env.run(until_s=10.0)
    assert acquired_order == [(0, 0.0), (1, 2.0), (2, 4.0)]
    assert res.completed_requests == 3
    assert res.in_use == 0
    # Wait times: 0s, 2s, 4s -> average 2.0s
    assert res.average_wait_s == pytest.approx(2.0)
    # Busy for 6s out of 10s with capacity=1 -> utilization 0.6
    assert res.utilization() == pytest.approx(0.6)


def test_nhpp_diurnal_cron_and_hawkes() -> None:
    # Diurnal curve peaking at hour 14, trough at hour 2
    diurnal = NHPPProcess(
        base_rate=0.02,
        diurnal_amplitude=0.8,
        diurnal_peak_hour=14.0,
    )
    rng = SeededRNG.derive("nhpp:diurnal", 123)
    arrivals = diurnal.sample_arrivals(0.0, 86400.0, rng)
    peak_window = [t for t in arrivals if 12 * 3600 <= t < 16 * 3600]
    trough_window = [t for t in arrivals if 0 <= t < 4 * 3600]
    assert len(peak_window) > len(trough_window) * 2

    # Cron spike every 3600s at offset 1800s
    cron = NHPPProcess(
        base_rate=0.0001,
        cron_spikes=(CronSpike(period_s=3600.0, offset_s=1800.0, width_s=60.0, rate_boost=0.5),),
    )
    cron_arrivals = cron.sample_arrivals(0.0, 3600.0, SeededRNG.derive("nhpp:cron", 5))
    assert len(cron_arrivals) > 10
    near_spike = [t for t in cron_arrivals if abs(t - 1800.0) <= 180.0]
    assert len(near_spike) / len(cron_arrivals) > 0.85

    # Hawkes self-exciting process produces more events than background alone
    bg_only = NHPPProcess(base_rate=0.1)
    hawkes = NHPPProcess(base_rate=0.1, hawkes_alpha=0.5, hawkes_beta=1.0)
    n_bg = len(bg_only.sample_arrivals(0.0, 1000.0, SeededRNG.derive("h", 1)))
    n_hw = len(hawkes.sample_arrivals(0.0, 1000.0, SeededRNG.derive("h", 1)))
    assert n_hw > n_bg
