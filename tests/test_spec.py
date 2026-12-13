"""Tests for worldloom.spec (YAML world loader)."""

from __future__ import annotations

from pathlib import Path

from worldloom.observers import MetricCollector, SIEMObserver, TableObserver
from worldloom.spec import load_world_yaml

SAMPLE_WORLD_YAML = """
clock:
  seed: 2026
  until_s: 3600

nhpp_profiles:
  steady_web:
    base_rate: 0.02
    diurnal_amplitude: 0.4
    diurnal_peak_hour: 14.0
    cron_spikes:
      - period_s: 1800
        offset_s: 900
        width_s: 30
        rate_boost: 0.1

network:
  hosts:
    - host_id: web-1
      subnet: dmz
      compromised: true
      services:
        - name: https
          port: 443
      credentials:
        - cred_id: c1
          username: svc
          target_hosts: [db-1]
          privilege: admin
    - host_id: db-1
      subnet: prod
      value: 5.0
      services:
        - name: postgres
          port: 5432
          vulnerable: true
  edges:
    - [web-1, db-1]

observers:
  - name: flat_table
    type: table
    columns: [event_id, kind, actor_id, path]
  - name: zeek_sensor
    type: siem
    format: zeek
    latency_mu: -2.0
    latency_sigma: 0.2
    drop_prob: 0.0
  - name: perf_metrics
    type: metric

actors:
  - actor_id: alice
    role: engineer
    label: benign
    nhpp_profile: steady_web
    defer_working_hours: false
    workflow:
      - name: browse
        kind: http.request
        delay_s: 0.0
        payload:
          path: /dashboard
          src_ip: 10.0.1.5
      - name: api_fetch
        kind: http.request
        delay_s: 1.5
        payload:
          path: /api/v1/items
          src_ip: 10.0.1.5
"""


def test_load_world_yaml_string_and_deterministic_run() -> None:
    w1 = load_world_yaml(SAMPLE_WORLD_YAML)
    w2 = load_world_yaml(SAMPLE_WORLD_YAML)

    assert "steady_web" in w1.nhpp_profiles
    assert set(w1.graph.hosts.keys()) == {"web-1", "db-1"}
    assert "db-1" in w1.graph.neighbors("web-1")
    assert isinstance(w1.observers["flat_table"], TableObserver)
    assert isinstance(w1.observers["zeek_sensor"], SIEMObserver)
    assert isinstance(w1.observers["perf_metrics"], MetricCollector)

    w1.run()
    w2.run()

    assert len(w1.truth_log) > 10
    assert w1.truth_log.digest() == w2.truth_log.digest()
    assert len(w1.observers["flat_table"].rows) == len(w1.truth_log)
    assert len(w1.observers["zeek_sensor"].records) == len(w1.truth_log)


def test_load_world_yaml_from_file(tmp_path: Path) -> None:
    yaml_file = tmp_path / "world.yaml"
    yaml_file.write_text(SAMPLE_WORLD_YAML, encoding="utf-8")

    world = load_world_yaml(yaml_file)
    world.run(until_s=600.0)
    assert len(world.truth_log) > 0
