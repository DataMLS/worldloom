"""Declarative YAML world specification loader."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import yaml

from .actors import Actor, ActorState, Scheduler, WorkflowStep, WorkingHours
from .des import CronSpike, Environment, NHPPProcess
from .graph import Credential, HostNode, NetworkGraph, Service
from .observers import MetricCollector, Observer, SIEMObserver, TableObserver
from .truth import TruthLog


@dataclass
class WorldSpec:
    """Hydrated simulation world loaded from a declarative YAML spec."""

    env: Environment
    truth_log: TruthLog
    scheduler: Scheduler
    graph: NetworkGraph
    actors: dict[str, Actor] = field(default_factory=dict)
    observers: dict[str, Observer] = field(default_factory=dict)
    nhpp_profiles: dict[str, NHPPProcess] = field(default_factory=dict)
    until_s: float | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    def run(self, until_s: float | None = None) -> int:
        """Schedule all registered actors and run the simulation."""
        horizon = until_s if until_s is not None else self.until_s
        if horizon is None:
            raise ValueError("Provide until_s either in YAML clock.until_s or run(until_s=...)")
        self.scheduler.schedule_all(until_s=horizon)
        return self.env.run(until_s=horizon)


def load_world_dict(data: Mapping[str, Any]) -> WorldSpec:
    """Build a :class:`WorldSpec` from a parsed YAML/dict configuration."""
    raw = dict(data)
    clock_cfg = dict(raw.get("clock", {}))
    seed = clock_cfg.get("seed", 0)
    start_ns = int(clock_cfg.get("start_ns", 0))
    until_s = (
        float(clock_cfg["until_s"])
        if clock_cfg.get("until_s") is not None
        else None
    )

    env = Environment(seed=seed, start_ns=start_ns)
    truth_log = TruthLog()
    scheduler = Scheduler(env=env, truth_log=truth_log)

    # 1. NHPP profiles
    nhpp_profiles: dict[str, NHPPProcess] = {}
    for pname, pcfg in dict(raw.get("nhpp_profiles", {})).items():
        spikes = tuple(
            CronSpike(
                period_s=float(s["period_s"]),
                offset_s=float(s.get("offset_s", 0.0)),
                width_s=float(s.get("width_s", 60.0)),
                rate_boost=float(s.get("rate_boost", 1.0)),
            )
            for s in pcfg.get("cron_spikes", ())
        )
        nhpp_profiles[pname] = NHPPProcess(
            base_rate=float(pcfg.get("base_rate", 0.01)),
            diurnal_amplitude=float(pcfg.get("diurnal_amplitude", 0.0)),
            diurnal_peak_hour=float(pcfg.get("diurnal_peak_hour", 14.0)),
            period_s=float(pcfg.get("period_s", 86400.0)),
            cron_spikes=spikes,
            hawkes_alpha=float(pcfg.get("hawkes_alpha", 0.0)),
            hawkes_beta=float(pcfg.get("hawkes_beta", 1.0)),
        )

    # 2. Network graph
    graph = NetworkGraph()
    net_cfg = dict(raw.get("network", raw.get("graph", {})))
    for hcfg in net_cfg.get("hosts", ()):
        services: dict[str, Service] = {}
        for scfg in hcfg.get("services", ()):
            svc = Service(
                name=str(scfg["name"]),
                port=int(scfg["port"]),
                vulnerable=bool(scfg.get("vulnerable", False)),
                version=str(scfg.get("version", "1.0")),
                available=bool(scfg.get("available", True)),
            )
            services[svc.name] = svc

        creds = [
            Credential(
                cred_id=str(ccfg["cred_id"]),
                username=str(ccfg["username"]),
                target_hosts=tuple(ccfg.get("target_hosts", ())),
                privilege=str(ccfg.get("privilege", "user")),
            )
            for ccfg in hcfg.get("credentials", ())
        ]

        host = HostNode(
            host_id=str(hcfg["host_id"]),
            subnet=str(hcfg.get("subnet", "default")),
            os=str(hcfg.get("os", "linux")),
            services=services,
            credentials=creds,
            compromised=bool(hcfg.get("compromised", False)),
            privilege=str(hcfg.get("privilege", "none")),
            available=bool(hcfg.get("available", True)),
            value=float(hcfg.get("value", 1.0)),
            metadata=dict(hcfg.get("metadata", {})),
        )
        graph.add_host(host)

    for edge in net_cfg.get("edges", ()):
        if isinstance(edge, Mapping):
            graph.connect(
                str(edge["src"]),
                str(edge["dst"]),
                bidirectional=bool(edge.get("bidirectional", True)),
            )
        else:
            src, dst = edge
            graph.connect(str(src), str(dst), bidirectional=True)

    # 3. Observers
    observers: dict[str, Observer] = {}
    for ocfg in raw.get("observers", ()):
        otype = str(ocfg.get("type", "table")).lower()
        name = str(ocfg["name"])
        obs_rng = env.derive_rng(f"observer:{name}")
        common_kwargs: dict[str, Any] = {
            "name": name,
            "rng": obs_rng,
            "latency_mu": (
                float(ocfg["latency_mu"])
                if ocfg.get("latency_mu") is not None
                else None
            ),
            "latency_sigma": float(ocfg.get("latency_sigma", 0.0)),
            "drop_prob": float(ocfg.get("drop_prob", 0.0)),
            "kinds": ocfg.get("kinds"),
        }

        obs: Observer
        if otype == "table":
            obs = TableObserver(
                columns=ocfg.get("columns"),
                include_meta=bool(ocfg.get("include_meta", True)),
                **common_kwargs,
            )
        elif otype == "siem":
            obs = SIEMObserver(
                format=ocfg.get("format", "zeek"),
                **common_kwargs,
            )
        elif otype == "metric":
            obs = MetricCollector(**common_kwargs)
        else:
            obs = Observer(**common_kwargs)

        obs.attach(truth_log)
        observers[name] = obs

    # 4. Actors
    actors: dict[str, Actor] = {}
    for acfg in raw.get("actors", ()):
        actor_id = str(acfg["actor_id"])
        wh_cfg = acfg.get("working_hours")
        working_hours = (
            WorkingHours(
                start_hour=float(wh_cfg.get("start_hour", 9.0)),
                end_hour=float(wh_cfg.get("end_hour", 17.0)),
                active_days=tuple(wh_cfg.get("active_days", (0, 1, 2, 3, 4))),
                tz_offset_s=int(wh_cfg.get("tz_offset_s", 0)),
            )
            if wh_cfg is not None
            else None
        )

        steps = [
            WorkflowStep(
                name=str(scfg["name"]),
                kind=str(scfg["kind"]),
                delay_s=float(scfg.get("delay_s", 0.0)),
                payload=dict(scfg.get("payload", {})),
                require_session=bool(scfg.get("require_session", False)),
                cause_label=scfg.get("cause_label"),
            )
            for scfg in acfg.get("workflow", ())
        ]

        state_cfg = dict(acfg.get("state", {}))
        state = ActorState(
            session_valid=bool(state_cfg.get("session_valid", True)),
            credentials_valid=bool(state_cfg.get("credentials_valid", True)),
            active=bool(state_cfg.get("active", True)),
            attributes=dict(state_cfg.get("attributes", {})),
        )

        actor = Actor(
            actor_id=actor_id,
            role=str(acfg.get("role", "user")),
            label=str(acfg.get("label", "benign")),
            campaign_id=acfg.get("campaign_id"),
            state=state,
            working_hours=working_hours,
            workflow=steps,
            rng=env.derive_rng(f"actor:{actor_id}"),
        )
        actors[actor_id] = actor

        profile_name = acfg.get("nhpp_profile")
        interval_s = acfg.get("interval_s")
        if profile_name is not None:
            if profile_name not in nhpp_profiles:
                raise KeyError(
                    f"Actor {actor_id!r} references unknown nhpp_profile {profile_name!r}"
                )
            scheduler.register(
                actor,
                process=nhpp_profiles[profile_name],
                defer_working_hours=bool(acfg.get("defer_working_hours", True)),
            )
        elif interval_s is not None:
            scheduler.register(
                actor,
                interval_s=float(interval_s),
                defer_working_hours=bool(acfg.get("defer_working_hours", True)),
            )

    return WorldSpec(
        env=env,
        truth_log=truth_log,
        scheduler=scheduler,
        graph=graph,
        actors=actors,
        observers=observers,
        nhpp_profiles=nhpp_profiles,
        until_s=until_s,
        raw=raw,
    )


def load_world_yaml(source: str | Path) -> WorldSpec:
    """Load a :class:`WorldSpec` from a YAML file path or YAML string."""
    if isinstance(source, Path):
        text = source.read_text(encoding="utf-8")
    else:
        maybe_path = Path(source)
        if "\n" not in source and maybe_path.exists() and maybe_path.is_file():
            text = maybe_path.read_text(encoding="utf-8")
        else:
            text = source

    parsed = yaml.safe_load(text)
    if not isinstance(parsed, Mapping):
        raise ValueError("YAML world specification must parse to a mapping")
    return load_world_dict(parsed)
