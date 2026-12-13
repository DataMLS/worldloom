# WorldLoom

**Deterministic discrete-event, actor, graph, and live-traffic simulation engine in pure Python.**

WorldLoom unifies proven primitives from top simulation engines into one lightweight, zero-bloat package (`pyyaml` is the only runtime dependency):

- **Deterministic DES (`worldloom.des`)**: SHA-256 keyed independent RNG substreams (`SeededRNG.derive`), nanosecond `SimClock`, `(ts_ns, seq_id)` min-heap `Environment` with `snapshot()` and counterfactual `fork()`, SimPy-style capacity `Resource` with FIFO queues & utilization metrics, and Lewis-Shedler `NHPPProcess` (diurnal curves, cron spikes, Hawkes bursts).
- **Immutable Ground Truth & Telemetry Observers (`worldloom.truth`, `worldloom.observers`)**: Append-only `TruthLog` with causal attribution (`Cause`), deterministic SHA-256 digest, and passive `Observer`s featuring scope filtering, log-normal ingestion latency jitter, packet/log drops, and adversarial deception hooks that **never** mutate ground truth. Includes `TableObserver`, `SIEMObserver` (Zeek / CloudTrail / Wazuh), and `MetricCollector`.
- **Stateful Actors, Hybrid Markov–LLM Personas & Working-Hours Scheduling (`worldloom.actors`)**: `Actor` / `Persona` with persistent `ActorState` (session/credential validity), multi-step causal workflows, optional `cognitive_hook` + `inflection_events` (so routine steps run deterministically at zero LLM cost while designated inflection points invoke an LLM/policy hook), and `Scheduler` with working-hours deferral.
- **Network Graph & Gymnasium-Compatible RL (`worldloom.graph`, `worldloom.gym`)**: `NetworkGraph` (hosts, subnets, services, credentials, lateral movement, isolation/restore/patch) and `WorldEnv` with `reset(seed)`, `step(action)`, and `fork()` — zero hard dependency on `gymnasium`.
- **Live HTTP Traffic Driver (`worldloom.live`)**: `LiveTrafficRunner` executes simulated actor HTTP workflows against real local or Docker services, emitting `LiveAvailabilityReport` (`uptime_ratio`, `outage_windows`, `max_consecutive_failures`, `p50_ms`, `p95_ms`).
- **Declarative YAML Worlds (`worldloom.spec`)**: `load_world_yaml()` hydrates clock, NHPP profiles, network topology, observers, and actors from a single YAML file.

---

## Installation

```bash
pip install worldloom

# Optional extras
pip install "worldloom[rl]"      # gymnasium
pip install "worldloom[duckdb]"  # duckdb
pip install "worldloom[dev]"     # pytest
```

---

## Quickstart

### 1. Deterministic DES, Counterfactual Forking & Truth/Observer Isolation

```python
from worldloom import (
    Cause,
    Environment,
    SIEMObserver,
    TruthLog,
)

env = Environment(seed=42)
truth = TruthLog()

zeek = SIEMObserver(
    name="zeek-edge",
    format="zeek",
    rng=env.derive_rng("observer:zeek"),
    latency_mu=-2.0,
    latency_sigma=0.3,
    drop_prob=0.05,
)
zeek.attach(truth)

def emit_conn():
    truth.emit(
        ts_ns=env.now_ns,
        kind="net.connect",
        payload={"src_ip": "10.0.1.5", "dst_ip": "10.0.2.10", "dst_port": 443},
        cause=Cause(label="benign", actor_id="alice"),
    )

env.schedule(1.5, emit_conn)
env.run(until_s=5.0)

print("Truth digest:", truth.digest())
print("Zeek records:", len(zeek.records))

# Counterfactual branch without mutating the parent environment
branch = env.fork(branch_seed="counterfactual-a")
branch.schedule(1.0, lambda: None)
branch.run(until_s=10.0)
assert env.now_s == 5.0 and branch.now_s == 10.0
```

### 2. Network Graph + RL `WorldEnv`

```python
from worldloom import Action, HostNode, NetworkGraph, Service, WorldEnv

g = NetworkGraph()
g.add_host(HostNode("web-1", subnet="dmz", compromised=True, services={"http": Service("http", 80)}))
g.add_host(HostNode("db-1", subnet="prod", value=5.0, services={"pg": Service("pg", 5432, vulnerable=True)}))
g.connect("web-1", "db-1")

env = WorldEnv(g, role="red", max_steps=20, seed=7)
obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step(
    Action(kind="exploit", source="web-1", target="db-1", params={"service": "pg"})
)
```

### 3. Declarative YAML World

```python
from worldloom import load_world_yaml

world = load_world_yaml("""
clock:
  seed: 123
  until_s: 3600
nhpp_profiles:
  office_hours:
    base_rate: 0.01
    diurnal_amplitude: 0.5
observers:
  - name: wazuh
    type: siem
    format: wazuh
actors:
  - actor_id: alice
    nhpp_profile: office_hours
    workflow:
      - name: login
        kind: auth.login
        delay_s: 0.0
      - name: query
        kind: db.query
        delay_s: 2.0
""")
world.run()
print("Truth events:", len(world.truth_log))
```

### 4. Hybrid Markov–LLM Persona with Sev-1 Escalation Fallback

```python
from worldloom import (
    Environment, OpenAICompatibleCognitiveHook, Persona, TruthLog,
    WorkflowStep, default_sev1_escalation_hook,
)

hook = OpenAICompatibleCognitiveHook(
    base_url="http://localhost:11434/v1", model="llama3.2",
    fallback=default_sev1_escalation_hook,
)
coworker = Persona(
    "dana-sre", role="sre", cognitive_hook=hook,
    inflection_events={"action_blocked", "service_outage"},
    workflow=[WorkflowStep("browse", "ui.view"), WorkflowStep("checkout", "service_outage", delay_s=2.0)],
)
env, truth = Environment(seed=7), TruthLog()
coworker.run_workflow(env, truth, defer_working_hours=False)
env.run(until_s=10.0)
```

---

## Architecture

```
                     ┌────────────────────────┐
                     │    YAML World Spec     │
                     │   (worldloom.spec)     │
                     └───────────┬────────────┘
                                 ▼
┌───────────────────┐   ┌─────────────────┐   ┌────────────────────┐
│  Actors/Personas  │──▶│ DES Environment │◀──│ NetworkGraph / RL  │
│(worldloom.actors) │   │ (worldloom.des) │   │ (graph.py, gym.py) │
└─────────┬─────────┘   └────────┬────────┘   └─────────┬──────────┘
          │                      │                      │
          └──────────────────────▼──────────────────────┘
                     ┌────────────────────────┐
                     │  Immutable TruthLog    │  (SHA-256 digest,
                     │   (worldloom.truth)    │   causal chains)
                     └───────────┬────────────┘
                                 │ passive subscribe (read-only)
                                 ▼
                     ┌────────────────────────┐
                     │   Telemetry Observers  │  (scope, latency,
                     │ (worldloom.observers)  │   drops, deception)
                     └────────────────────────┘

Standalone live driver:  worldloom.live.LiveTrafficRunner ──▶ Real HTTP Services
```

---

## Comparison with Other Simulation Engines

| Capability | **WorldLoom** | SimPy | Mesa | CybORG | CyberBattleSim | YAWNING-TITAN | LARIAT |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Deterministic DES + `Resource` queues | Yes | Yes | No | Partial | No | No | No |
| SHA-256 independent RNG substreams | Yes | No | No | No | No | No | No |
| Counterfactual `snapshot()` & `fork()` | Yes | No | No | Partial | No | No | No |
| NHPP (diurnal, cron spikes, Hawkes) | Yes | No | No | No | No | No | Partial |
| Immutable `TruthLog` + causal chains | Yes | No | No | No | No | No | No |
| Noisy/deceptive SIEM & table observers | Yes | No | Metrics | Partial | No | No | Partial |
| Stateful actors & working-hours deferral | Yes | No | Yes | Partial | No | No | Yes |
| Network graph + Gym-compatible RL env | Yes | No | No | Yes | Yes | Yes | No |
| Live HTTP traffic & outage reporting | Yes | No | No | No | No | No | Yes |
| Declarative YAML world specs | Yes | No | No | Yes | No | Yes | Partial |
| Minimal runtime deps (`pyyaml` only) | Yes | Yes | No | No | No | No | No |

---

## Acknowledgments

WorldLoom's Truth/Observer architecture and simulation primitives are inspired by Finic's Runmere, SimPy, Mesa, CybORG, CyberBattleSim, YAWNING-TITAN, and LARIAT.

---

## License

Apache License 2.0 — see [LICENSE](LICENSE).
