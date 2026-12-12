"""Immutable ground-truth causal event log.

Every simulated action emits a :class:`TruthEvent` with a structured
:class:`Cause` into an append-only :class:`TruthLog`. Observers subscribe to the
log passively and can never mutate ground truth.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, Iterator, Mapping, Sequence


def _freeze(value: Any) -> Any:
    """Recursively freeze dicts/lists/sets so TruthEvent payloads are immutable."""
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(v) for v in value)
    if isinstance(value, set):
        return frozenset(_freeze(v) for v in value)
    return value


def _thaw(value: Any) -> Any:
    """Recursively convert frozen structures back to plain JSON-serializable Python types."""
    if isinstance(value, Mapping):
        return {k: _thaw(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_thaw(v) for v in value]
    if isinstance(value, frozenset):
        return sorted(_thaw(v) for v in value)
    return value


@dataclass(frozen=True)
class Cause:
    """Causal attribution metadata attached to every :class:`TruthEvent`."""

    label: str
    campaign_id: str | None = None
    actor_id: str | None = None
    parent_event_id: str | None = None
    correlation_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "campaign_id": self.campaign_id,
            "actor_id": self.actor_id,
            "parent_event_id": self.parent_event_id,
            "correlation_id": self.correlation_id,
        }


@dataclass(frozen=True)
class TruthEvent:
    """Immutable ground-truth event record."""

    event_id: str
    ts_ns: int
    kind: str
    payload: Mapping[str, Any]
    cause: Cause
    tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "payload", _freeze(dict(self.payload)))
        object.__setattr__(self, "tags", tuple(self.tags))

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "ts_ns": self.ts_ns,
            "kind": self.kind,
            "payload": _thaw(self.payload),
            "cause": self.cause.to_dict(),
            "tags": list(self.tags),
        }

    def canonical_json(self) -> str:
        """Deterministic canonical JSON representation for hashing."""
        return json.dumps(
            self.to_dict(),
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )


class TruthLog:
    """Append-only ground-truth event log with deterministic SHA-256 digest
    and label/causal query helpers."""

    def __init__(self) -> None:
        self._events: list[TruthEvent] = []
        self._by_id: dict[str, TruthEvent] = {}
        self._subscribers: list[Callable[[TruthEvent], None]] = []
        self._seq: int = 0

    def __len__(self) -> int:
        return len(self._events)

    def __iter__(self) -> Iterator[TruthEvent]:
        return iter(self._events)

    @property
    def events(self) -> tuple[TruthEvent, ...]:
        """Immutable tuple view of all recorded truth events."""
        return tuple(self._events)

    def subscribe(self, callback: Callable[[TruthEvent], None]) -> None:
        """Register a passive subscriber notified whenever an event is appended."""
        self._subscribers.append(callback)

    def emit(
        self,
        ts_ns: int,
        kind: str,
        payload: Mapping[str, Any],
        cause: Cause,
        *,
        event_id: str | None = None,
        tags: Sequence[str] = (),
    ) -> TruthEvent:
        """Create and append a new :class:`TruthEvent`."""
        eid = event_id if event_id is not None else f"evt-{self._seq:08d}"
        self._seq += 1
        event = TruthEvent(
            event_id=eid,
            ts_ns=ts_ns,
            kind=kind,
            payload=payload,
            cause=cause,
            tags=tuple(tags),
        )
        return self.append(event)

    def append(self, event: TruthEvent) -> TruthEvent:
        """Append an existing immutable :class:`TruthEvent`."""
        if event.event_id in self._by_id:
            raise ValueError(f"Duplicate event_id in TruthLog: {event.event_id}")
        self._events.append(event)
        self._by_id[event.event_id] = event
        for cb in self._subscribers:
            cb(event)
        return event

    def get(self, event_id: str) -> TruthEvent | None:
        return self._by_id.get(event_id)

    def digest(self) -> str:
        """Compute deterministic SHA-256 hex digest over all events in order."""
        hasher = hashlib.sha256()
        for event in self._events:
            hasher.update(event.canonical_json().encode("utf-8"))
            hasher.update(b"\n")
        return hasher.hexdigest()

    def query(
        self,
        *,
        label: str | None = None,
        campaign_id: str | None = None,
        actor_id: str | None = None,
        correlation_id: str | None = None,
        kind: str | None = None,
        start_ns: int | None = None,
        end_ns: int | None = None,
        predicate: Callable[[TruthEvent], bool] | None = None,
    ) -> list[TruthEvent]:
        """Filter ground-truth events by causal/temporal criteria."""
        results: list[TruthEvent] = []
        for ev in self._events:
            if label is not None and ev.cause.label != label:
                continue
            if campaign_id is not None and ev.cause.campaign_id != campaign_id:
                continue
            if actor_id is not None and ev.cause.actor_id != actor_id:
                continue
            if correlation_id is not None and ev.cause.correlation_id != correlation_id:
                continue
            if kind is not None and ev.kind != kind:
                continue
            if start_ns is not None and ev.ts_ns < start_ns:
                continue
            if end_ns is not None and ev.ts_ns > end_ns:
                continue
            if predicate is not None and not predicate(ev):
                continue
            results.append(ev)
        return results

    def by_label(self) -> dict[str, list[TruthEvent]]:
        """Group all truth events by ``cause.label``."""
        grouped: dict[str, list[TruthEvent]] = {}
        for ev in self._events:
            grouped.setdefault(ev.cause.label, []).append(ev)
        return grouped

    def causal_chain(self, event_id: str) -> list[TruthEvent]:
        """Return the ancestor chain from root event to ``event_id``."""
        chain: list[TruthEvent] = []
        seen: set[str] = set()
        curr = self._by_id.get(event_id)
        while curr is not None and curr.event_id not in seen:
            seen.add(curr.event_id)
            chain.append(curr)
            parent_id = curr.cause.parent_event_id
            curr = self._by_id.get(parent_id) if parent_id is not None else None
        chain.reverse()
        return chain

    def clone(self) -> "TruthLog":
        """Create a detached copy of the truth log (without subscribers) for forking."""
        cloned = TruthLog()
        cloned._events = list(self._events)
        cloned._by_id = dict(self._by_id)
        cloned._seq = self._seq
        return cloned
