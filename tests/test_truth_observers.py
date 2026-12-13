"""Tests for worldloom.truth and worldloom.observers."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from worldloom.des import SeededRNG
from worldloom.observers import (
    MetricCollector,
    Observer,
    SIEMObserver,
    TableObserver,
)
from worldloom.truth import Cause, TruthLog


def test_truth_event_immutability_and_digest() -> None:
    log1 = TruthLog()
    log2 = TruthLog()

    c1 = Cause(label="phishing", campaign_id="camp-1", actor_id="red-1", correlation_id="corr-1")
    e1 = log1.emit(1_000, "email.send", {"nested": {"k": "v"}, "ports": [80, 443]}, c1)
    log2.emit(1_000, "email.send", {"nested": {"k": "v"}, "ports": [80, 443]}, c1)

    assert log1.digest() == log2.digest()

    # Frozen dataclass and frozen nested payload
    with pytest.raises(FrozenInstanceError):
        e1.kind = "mutated"  # type: ignore[misc]
    with pytest.raises(TypeError):
        e1.payload["nested"] = {}  # type: ignore[index]
    with pytest.raises(TypeError):
        e1.payload["nested"]["k"] = "hacked"  # type: ignore[index]

    # Causal chain & queries
    c2 = Cause(
        label="execution",
        campaign_id="camp-1",
        actor_id="red-1",
        parent_event_id=e1.event_id,
        correlation_id="corr-1",
    )
    e2 = log1.emit(2_000, "process.exec", {"cmd": "curl evil"}, c2)

    chain = log1.causal_chain(e2.event_id)
    assert [ev.event_id for ev in chain] == [e1.event_id, e2.event_id]
    assert len(log1.query(campaign_id="camp-1")) == 2
    assert set(log1.by_label().keys()) == {"phishing", "execution"}


def test_observer_scope_latency_drop_and_deception_isolation() -> None:
    truth = TruthLog()

    def tamper_hook(record: dict, event, rng: SeededRNG):
        # Attempt to spoof source IP and suppress one specific kind
        if event.payload.get("suppress"):
            return None
        record["src_ip"] = "192.0.2.99"
        record["tampered"] = True
        return record

    obs = Observer(
        name="edge-sensor",
        rng=SeededRNG.derive("obs:edge", 10),
        latency_mu=-1.0,
        latency_sigma=0.4,
        drop_prob=0.25,
        deception_hook=tamper_hook,
        kinds=("net.connect",),
    )
    obs.attach(truth)

    # Emit 40 net.connect + 5 ignored kinds + 2 suppressed
    for i in range(40):
        truth.emit(
            ts_ns=i * 1_000_000_000,
            kind="net.connect",
            payload={"src_ip": "10.0.0.5", "seq": i},
            cause=Cause(label="benign", actor_id="alice"),
        )
    for i in range(5):
        truth.emit(
            ts_ns=(50 + i) * 1_000_000_000,
            kind="file.read",
            payload={"path": "/etc/hosts"},
            cause=Cause(label="benign"),
        )
    truth.emit(
        ts_ns=60_000_000_000,
        kind="net.connect",
        payload={"src_ip": "10.0.0.9", "suppress": True},
        cause=Cause(label="attack"),
    )

    assert obs.seen_count == 41
    assert obs.dropped_count > 0
    assert len(obs.records) > 0

    # Latency jitter applied and deception altered observed record
    for rec in obs.records:
        assert rec.observed_ts_ns > rec.truth_ts_ns
        assert rec.data["src_ip"] == "192.0.2.99"
        assert rec.data["tampered"] is True

    # Ground truth MUST remain completely untouched!
    for ev in truth.query(kind="net.connect"):
        assert ev.payload["src_ip"] in ("10.0.0.5", "10.0.0.9")
        assert "tampered" not in ev.payload


def test_builtin_table_siem_and_metric_observers() -> None:
    truth = TruthLog()

    tbl = TableObserver(name="rows", columns=("event_id", "kind", "bytes"))
    zeek = SIEMObserver(name="zeek", format="zeek")
    ct = SIEMObserver(name="ct", format="cloudtrail")
    wazuh = SIEMObserver(name="wazuh", format="wazuh")
    metrics = MetricCollector(
        name="m",
        extractors={"bytes_sent": lambda ev: ev.payload.get("bytes")},
    )

    for o in (tbl, zeek, ct, wazuh, metrics):
        o.attach(truth)

    truth.emit(
        ts_ns=1_000_000_000,
        kind="net.connect",
        payload={"src_ip": "10.0.0.1", "dst_ip": "10.0.0.2", "dst_port": 443, "bytes": 512},
        cause=Cause(label="benign", actor_id="alice"),
    )
    truth.emit(
        ts_ns=2_000_000_000,
        kind="net.connect",
        payload={"src_ip": "10.0.0.1", "dst_ip": "10.0.0.2", "dst_port": 443, "bytes": 1024},
        cause=Cause(label="benign", actor_id="alice"),
    )

    assert len(tbl.rows) == 2
    assert set(tbl.rows[0].keys()) == {"event_id", "kind", "bytes"}

    assert zeek.records[0].data["id.orig_h"] == "10.0.0.1"
    assert zeek.records[0].data["id.resp_p"] == 443

    assert ct.records[0].data["userIdentity"]["userName"] == "alice"
    assert wazuh.records[0].data["rule"]["level"] == 3

    summary = metrics.summary("bytes_sent")
    assert summary["count"] == 2
    assert summary["min"] == 512.0
    assert summary["max"] == 1024.0
    assert summary["mean"] == 768.0
