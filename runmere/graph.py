"""Network topology, credentials, compromise state, and lateral movement
helpers (inspired by CybORG, YAWNING-TITAN, and CyberBattleSim)."""

from __future__ import annotations

import copy
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Iterable

from .des import SeededRNG


@dataclass
class Service:
    """Network service exposed on a :class:`HostNode`."""

    name: str
    port: int
    vulnerable: bool = False
    version: str = "1.0"
    available: bool = True


@dataclass(frozen=True)
class Credential:
    """Credential stored on a host enabling lateral movement."""

    cred_id: str
    username: str
    target_hosts: tuple[str, ...] = ()
    privilege: str = "user"


@dataclass
class HostNode:
    """A host / asset in a :class:`NetworkGraph`."""

    host_id: str
    subnet: str = "default"
    os: str = "linux"
    services: dict[str, Service] = field(default_factory=dict)
    credentials: list[Credential] = field(default_factory=list)
    compromised: bool = False
    privilege: str = "none"
    available: bool = True
    isolated: bool = False
    value: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def has_vulnerable_service(self, service_name: str | None = None) -> bool:
        if service_name is not None:
            svc = self.services.get(service_name)
            return bool(svc and svc.available and svc.vulnerable)
        return any(svc.available and svc.vulnerable for svc in self.services.values())


class NetworkGraph:
    """Directed or undirected network graph modeling hosts, subnets, services,
    credentials, compromise state, availability, and lateral movement."""

    def __init__(self) -> None:
        self._hosts: dict[str, HostNode] = {}
        self._edges: dict[str, set[str]] = {}

    @property
    def hosts(self) -> dict[str, HostNode]:
        return self._hosts

    @property
    def edges(self) -> dict[str, set[str]]:
        return self._edges

    def add_host(self, host: HostNode) -> HostNode:
        self._hosts[host.host_id] = host
        self._edges.setdefault(host.host_id, set())
        return host

    def get_host(self, host_id: str) -> HostNode:
        if host_id not in self._hosts:
            raise KeyError(f"Unknown host_id: {host_id!r}")
        return self._hosts[host_id]

    def connect(
        self, src: str, dst: str, *, bidirectional: bool = True
    ) -> None:
        if src not in self._hosts or dst not in self._hosts:
            raise KeyError(f"Both hosts must exist before connecting: {src!r} -> {dst!r}")
        self._edges[src].add(dst)
        if bidirectional:
            self._edges[dst].add(src)

    def connect_subnet(self, subnet: str) -> None:
        """Fully connect all hosts belonging to ``subnet``."""
        members = [h.host_id for h in self._hosts.values() if h.subnet == subnet]
        for i, a in enumerate(members):
            for b in members[i + 1 :]:
                self.connect(a, b, bidirectional=True)

    def neighbors(self, host_id: str, *, require_available: bool = True) -> set[str]:
        if host_id not in self._hosts:
            raise KeyError(f"Unknown host_id: {host_id!r}")
        src = self._hosts[host_id]
        if require_available and (not src.available or src.isolated):
            return set()
        result: set[str] = set()
        for dst_id in self._edges.get(host_id, ()):
            dst = self._hosts[dst_id]
            if require_available and (not dst.available or dst.isolated):
                continue
            result.add(dst_id)
        return result

    def reachable_from(
        self, host_id: str, *, require_available: bool = True
    ) -> set[str]:
        """BFS returning all hosts reachable from ``host_id`` (excluding itself)."""
        if host_id not in self._hosts:
            raise KeyError(f"Unknown host_id: {host_id!r}")
        visited: set[str] = {host_id}
        q: deque[str] = deque([host_id])
        while q:
            curr = q.popleft()
            for nxt in self.neighbors(curr, require_available=require_available):
                if nxt not in visited:
                    visited.add(nxt)
                    q.append(nxt)
        visited.discard(host_id)
        return visited

    def lateral_targets(self, from_host: str | None = None) -> list[str]:
        """Return uncompromised, available hosts adjacent to compromised host(s)."""
        sources: Iterable[str]
        if from_host is not None:
            sources = [from_host] if self.get_host(from_host).compromised else []
        else:
            sources = self.compromised_hosts()

        targets: set[str] = set()
        for src in sources:
            for nxt in self.neighbors(src, require_available=True):
                if not self._hosts[nxt].compromised:
                    targets.add(nxt)
        return sorted(targets)

    def harvested_credentials(self) -> list[Credential]:
        """Return all credentials residing on currently compromised hosts."""
        creds: list[Credential] = []
        for host in self._hosts.values():
            if host.compromised:
                creds.extend(host.credentials)
        return creds

    def attempt_exploit(
        self,
        src_host: str,
        dst_host: str,
        *,
        service_name: str | None = None,
        rng: SeededRNG | None = None,
        success_prob: float = 1.0,
    ) -> bool:
        """Attempt to exploit a vulnerable service on ``dst_host`` from ``src_host``."""
        src = self.get_host(src_host)
        dst = self.get_host(dst_host)
        if not src.compromised or not src.available or src.isolated:
            return False
        if not dst.available or dst.isolated:
            return False
        if dst_host not in self._edges.get(src_host, ()):
            return False
        if not dst.has_vulnerable_service(service_name):
            return False

        roll = rng.random() if rng is not None else 0.0
        if roll < success_prob:
            dst.compromised = True
            dst.privilege = "user"
            return True
        return False

    def attempt_lateral_move(
        self,
        src_host: str,
        dst_host: str,
        *,
        cred_id: str | None = None,
    ) -> bool:
        """Attempt credentialed lateral movement from ``src_host`` to ``dst_host``."""
        src = self.get_host(src_host)
        dst = self.get_host(dst_host)
        if not src.compromised or not src.available or src.isolated:
            return False
        if not dst.available or dst.isolated:
            return False
        if dst_host not in self._edges.get(src_host, ()):
            return False

        creds = self.harvested_credentials()
        for cred in creds:
            if cred_id is not None and cred.cred_id != cred_id:
                continue
            if not cred.target_hosts or dst_host in cred.target_hosts:
                dst.compromised = True
                dst.privilege = cred.privilege
                return True
        return False

    def isolate_host(self, host_id: str) -> None:
        host = self.get_host(host_id)
        host.isolated = True

    def restore_host(self, host_id: str) -> None:
        host = self.get_host(host_id)
        host.compromised = False
        host.privilege = "none"
        host.available = True
        host.isolated = False

    def patch_service(self, host_id: str, service_name: str) -> bool:
        host = self.get_host(host_id)
        svc = host.services.get(service_name)
        if svc is None:
            return False
        svc.vulnerable = False
        return True

    def compromised_hosts(self) -> list[str]:
        return sorted(h.host_id for h in self._hosts.values() if h.compromised)

    def available_hosts(self) -> list[str]:
        return sorted(
            h.host_id
            for h in self._hosts.values()
            if h.available and not h.isolated
        )

    def availability_ratio(self) -> float:
        if not self._hosts:
            return 1.0
        return len(self.available_hosts()) / len(self._hosts)

    def clone(self) -> "NetworkGraph":
        return copy.deepcopy(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "hosts": {
                hid: {
                    "subnet": h.subnet,
                    "os": h.os,
                    "compromised": h.compromised,
                    "privilege": h.privilege,
                    "available": h.available,
                    "isolated": h.isolated,
                    "value": h.value,
                    "services": {
                        sname: {
                            "port": s.port,
                            "vulnerable": s.vulnerable,
                            "available": s.available,
                        }
                        for sname, s in h.services.items()
                    },
                }
                for hid, h in sorted(self._hosts.items())
            },
            "edges": {
                hid: sorted(nbrs) for hid, nbrs in sorted(self._edges.items())
            },
        }
