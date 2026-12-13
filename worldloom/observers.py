"""Telemetry observers with scope filtering, log-normal latency jitter, drops,
and adversarial deception hooks.

Observers consume :class:`~worldloom.truth.TruthEvent` instances passively and
never mutate ground truth.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Literal, Sequence

from .des import NS_PER_SEC, SeededRNG
from .truth import TruthEvent, TruthLog, _thaw

DeceptionHook = Callable[
    [dict[str, Any], TruthEvent, SeededRNG], dict[str, Any] | None
]


@dataclass(frozen=True)
class ObservedRecord:
    """Single telemetry record emitted by an :class:`Observer`."""

    observed_ts_ns: int
    truth_ts_ns: int
    truth_event_id: str
    observer_name: str
    data: dict[str, Any]
    latency_ns: int


class Observer:
    """Base telemetry observer with partial visibility, ingestion latency
    jitter, random drops, and optional adversarial deception."""

    def __init__(
        self,
        name: str,
        *,
        rng: SeededRNG | None = None,
        latency_mu: float | None = None,
        latency_sigma: float = 0.0,
        drop_prob: float = 0.0,
        deception_hook: DeceptionHook | None = None,
        kinds: Sequence[str] | None = None,
    ) -> None:
        if not (0.0 <= drop_prob <= 1.0):
            raise ValueError(f"drop_prob must be in [0.0, 1.0], got {drop_prob}")
        if latency_sigma < 0.0:
            raise ValueError(f"latency_sigma must be >= 0.0, got {latency_sigma}")

        self.name = name
        self.rng = rng if rng is not None else SeededRNG.derive(f"observer:{name}", 0)
        self.latency_mu = latency_mu
        self.latency_sigma = latency_sigma
        self.drop_prob = drop_prob
        self.deception_hook = deception_hook
        self._kinds: frozenset[str] | None = (
            frozenset(kinds) if kinds is not None else None
        )

        self._records: list[ObservedRecord] = []
        self._seen_count: int = 0
        self._dropped_count: int = 0
        self._suppressed_count: int = 0

    @property
    def records(self) -> list[ObservedRecord]:
        return list(self._records)

    @property
    def seen_count(self) -> int:
        return self._seen_count

    @property
    def dropped_count(self) -> int:
        return self._dropped_count

    @property
    def suppressed_count(self) -> int:
        return self._suppressed_count

    def scope(self, event: TruthEvent) -> bool:
        """Return ``True`` if ``event`` is visible to this observer."""
        if self._kinds is not None:
            return event.kind in self._kinds
        return True

    def project(self, event: TruthEvent) -> dict[str, Any]:
        """Project an immutable :class:`TruthEvent` into a mutable telemetry dict."""
        data = _thaw(event.payload)
        if not isinstance(data, dict):
            data = {"value": data}
        data.setdefault("event_id", event.event_id)
        data.setdefault("kind", event.kind)
        data.setdefault("ts_ns", event.ts_ns)
        return data

    def _sample_latency_ns(self) -> int:
        if self.latency_mu is None:
            return 0
        delay_s = self.rng.lognormvariate(self.latency_mu, self.latency_sigma)
        return max(0, round(delay_s * NS_PER_SEC))

    def observe(self, event: TruthEvent) -> ObservedRecord | None:
        """Process a :class:`TruthEvent` through scope, drop, latency,
        projection, and optional deception hook."""
        if not self.scope(event):
            return None
        self._seen_count += 1

        if self.drop_prob > 0.0 and self.rng.random() < self.drop_prob:
            self._dropped_count += 1
            return None

        latency_ns = self._sample_latency_ns()
        projected = self.project(event)

        if self.deception_hook is not None:
            # Pass a deep copy so the hook can freely mutate without touching anything else.
            tampered = self.deception_hook(copy.deepcopy(projected), event, self.rng)
            if tampered is None:
                self._suppressed_count += 1
                return None
            projected = tampered

        rec = ObservedRecord(
            observed_ts_ns=event.ts_ns + latency_ns,
            truth_ts_ns=event.ts_ns,
            truth_event_id=event.event_id,
            observer_name=self.name,
            data=projected,
            latency_ns=latency_ns,
        )
        self._records.append(rec)
        return rec

    def attach(self, truth_log: TruthLog) -> None:
        """Subscribe this observer passively to ``truth_log``."""
        truth_log.subscribe(self.observe)

    def flush(self) -> list[ObservedRecord]:
        """Return all observed records sorted by ``observed_ts_ns``."""
        return sorted(self._records, key=lambda r: (r.observed_ts_ns, r.truth_event_id))

    def clear(self) -> None:
        self._records.clear()


class TableObserver(Observer):
    """Projects truth events into flat, structured tabular rows."""

    def __init__(
        self,
        name: str = "table",
        *,
        columns: Sequence[str] | None = None,
        include_meta: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(name=name, **kwargs)
        self.columns = tuple(columns) if columns is not None else None
        self.include_meta = include_meta

    def project(self, event: TruthEvent) -> dict[str, Any]:
        payload = _thaw(event.payload)
        if not isinstance(payload, dict):
            payload = {"value": payload}
        base: dict[str, Any] = {}
        if self.include_meta:
            base["event_id"] = event.event_id
            base["ts_ns"] = event.ts_ns
            base["kind"] = event.kind
            base["actor_id"] = event.cause.actor_id
        base.update(payload)

        if self.columns is None:
            return base
        return {col: base.get(col) for col in self.columns}

    @property
    def rows(self) -> list[dict[str, Any]]:
        return [rec.data for rec in self._records]


def _iso_utc(ts_ns: int) -> str:
    return datetime.fromtimestamp(ts_ns / NS_PER_SEC, tz=timezone.utc).isoformat()


class SIEMObserver(Observer):
    """Projects truth events into Zeek, CloudTrail, or Wazuh SIEM schemas."""

    def __init__(
        self,
        name: str = "siem",
        *,
        format: Literal["zeek", "cloudtrail", "wazuh"] = "zeek",
        **kwargs: Any,
    ) -> None:
        if format not in ("zeek", "cloudtrail", "wazuh"):
            raise ValueError(f"Unsupported SIEM format: {format!r}")
        super().__init__(name=name, **kwargs)
        self.format = format

    def project(self, event: TruthEvent) -> dict[str, Any]:
        p = _thaw(event.payload)
        if not isinstance(p, dict):
            p = {"value": p}

        if self.format == "zeek":
            return {
                "ts": event.ts_ns / NS_PER_SEC,
                "uid": event.event_id,
                "id.orig_h": p.get("src_ip", p.get("source", "0.0.0.0")),
                "id.orig_p": p.get("src_port", 0),
                "id.resp_h": p.get("dst_ip", p.get("target", "0.0.0.0")),
                "id.resp_p": p.get("dst_port", p.get("port", 0)),
                "proto": p.get("proto", "tcp"),
                "service": p.get("service", event.kind),
                "conn_state": p.get("status", "SF"),
            }

        if self.format == "cloudtrail":
            return {
                "eventVersion": "1.09",
                "eventTime": _iso_utc(event.ts_ns),
                "eventSource": p.get("service", "worldloom.amazonaws.com"),
                "eventName": p.get("action", event.kind),
                "sourceIPAddress": p.get("src_ip", p.get("source", "127.0.0.1")),
                "userIdentity": {
                    "type": "IAMUser",
                    "userName": p.get("username", event.cause.actor_id or "unknown"),
                },
                "requestParameters": {
                    k: v
                    for k, v in p.items()
                    if k not in ("src_ip", "username", "service", "action")
                },
            }

        # wazuh
        return {
            "timestamp": _iso_utc(event.ts_ns),
            "id": event.event_id,
            "agent": {
                "name": p.get("host", p.get("target", "agent-0")),
                "ip": p.get("src_ip", "127.0.0.1"),
            },
            "rule": {
                "id": p.get("rule_id", "100001"),
                "level": p.get("severity", 3),
                "description": p.get("description", event.kind),
            },
            "data": p,
        }


class MetricCollector(Observer):
    """Mesa-style time-series metric collector.

    Can collect per-event metrics via ``extractors`` (mapping metric name to
    ``(TruthEvent) -> float | None``) as well as periodic state snapshots via
    :meth:`record_metric`.
    """

    def __init__(
        self,
        name: str = "metrics",
        *,
        extractors: dict[str, Callable[[TruthEvent], float | None]] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(name=name, **kwargs)
        self._extractors: dict[str, Callable[[TruthEvent], float | None]] = (
            dict(extractors) if extractors is not None else {}
        )
        self._series: dict[str, list[tuple[int, float]]] = {
            k: [] for k in self._extractors
        }

    def add_extractor(
        self, metric_name: str, fn: Callable[[TruthEvent], float | None]
    ) -> None:
        self._extractors[metric_name] = fn
        self._series.setdefault(metric_name, [])

    def record_metric(self, metric_name: str, ts_ns: int, value: float) -> None:
        """Manually record a time-series point (e.g., periodic Mesa model reporter)."""
        self._series.setdefault(metric_name, []).append((ts_ns, float(value)))

    def observe(self, event: TruthEvent) -> ObservedRecord | None:
        rec = super().observe(event)
        if rec is None:
            return None
        for metric_name, fn in self._extractors.items():
            val = fn(event)
            if val is not None:
                self._series.setdefault(metric_name, []).append(
                    (rec.observed_ts_ns, float(val))
                )
        return rec

    def series(self, metric_name: str) -> list[tuple[int, float]]:
        return list(self._series.get(metric_name, ()))

    def metric_names(self) -> list[str]:
        return list(self._series.keys())

    def summary(self, metric_name: str) -> dict[str, float]:
        pts = self._series.get(metric_name, ())
        if not pts:
            return {"count": 0, "min": 0.0, "max": 0.0, "mean": 0.0, "last": 0.0}
        vals = [v for _, v in pts]
        return {
            "count": float(len(vals)),
            "min": min(vals),
            "max": max(vals),
            "mean": sum(vals) / len(vals),
            "last": vals[-1],
        }
