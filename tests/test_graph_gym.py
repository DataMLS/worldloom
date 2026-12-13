"""Tests for worldloom.graph and worldloom.gym."""

from __future__ import annotations

import pytest

from worldloom.des import SeededRNG
from worldloom.graph import Credential, HostNode, NetworkGraph, Service
from worldloom.gym import Action, WorldEnv


def _sample_graph() -> NetworkGraph:
    g = NetworkGraph()
    g.add_host(
        HostNode(
            host_id="bastion",
            subnet="dmz",
            compromised=True,
            privilege="user",
            services={"ssh": Service("ssh", 22, vulnerable=False)},
            credentials=[
                Credential(
                    cred_id="cred-app",
                    username="deploy",
                    target_hosts=("app-1",),
                    privilege="admin",
                )
            ],
        )
    )
    g.add_host(
        HostNode(
            host_id="app-1",
            subnet="app",
            services={"http": Service("http", 8080, vulnerable=True)},
            value=2.0,
        )
    )
    g.add_host(
        HostNode(
            host_id="db-1",
            subnet="data",
            services={"pg": Service("pg", 5432, vulnerable=True)},
            value=5.0,
        )
    )
    g.connect("bastion", "app-1")
    g.connect("app-1", "db-1")
    return g


def test_network_graph_lateral_movement_and_containment() -> None:
    g = _sample_graph()

    assert g.reachable_from("bastion") == {"app-1", "db-1"}
    assert g.lateral_targets() == ["app-1"]

    # Credentialed lateral move from bastion -> app-1
    assert g.attempt_lateral_move("bastion", "app-1", cred_id="cred-app")
    assert g.get_host("app-1").compromised
    assert g.get_host("app-1").privilege == "admin"

    # Now db-1 is a lateral target; exploit vulnerable pg service
    assert g.lateral_targets() == ["db-1"]
    assert g.attempt_exploit(
        "app-1", "db-1", service_name="pg", rng=SeededRNG.derive("exp", 1), success_prob=1.0
    )
    assert g.compromised_hosts() == ["app-1", "bastion", "db-1"]

    # Isolate db-1 -> availability drops to 2/3
    g.isolate_host("db-1")
    assert g.availability_ratio() == pytest.approx(2 / 3)
    assert "db-1" not in g.neighbors("app-1")

    # Restore & patch db-1
    g.restore_host("db-1")
    assert g.patch_service("db-1", "pg")
    assert not g.get_host("db-1").compromised
    assert not g.get_host("db-1").has_vulnerable_service("pg")
    assert g.availability_ratio() == pytest.approx(1.0)


def test_world_env_rl_loop_determinism_and_fork() -> None:
    g = _sample_graph()

    def simple_red_policy(env: WorldEnv, rng: SeededRNG):
        targets = env.graph.lateral_targets()
        if not targets:
            return Action(kind="noop")
        dst = targets[0]
        for src in env.graph.compromised_hosts():
            if dst in env.graph.neighbors(src):
                return Action(kind="exploit", source=src, target=dst, params={"success_prob": 1.0})
        return Action(kind="noop")

    env1 = WorldEnv(g, role="blue", max_steps=10, seed=42, opponent_policy=simple_red_policy)
    env2 = WorldEnv(g, role="blue", max_steps=10, seed=42, opponent_policy=simple_red_policy)

    obs1, info1 = env1.reset(seed=42)
    obs2, info2 = env2.reset(seed=42)
    assert obs1 == obs2
    assert info1["truth_digest"] == info2["truth_digest"]

    # Step both identically
    r1 = env1.step(Action(kind="scan", target="app-1"))
    r2 = env2.step(Action(kind="scan", target="app-1"))
    assert r1[0] == r2[0]
    assert r1[1] == r2[1]
    assert r1[4]["truth_digest"] == r2[4]["truth_digest"]

    # Fork before taking divergent actions
    branch_isolate = env1.fork(branch_seed="iso")
    branch_noop = env1.fork(branch_seed="noop")

    obs_iso, rew_iso, _, _, _ = branch_isolate.step(Action(kind="isolate", target="db-1"))
    obs_noop, rew_noop, _, _, _ = branch_noop.step(Action(kind="noop"))

    assert obs_iso["hosts"]["db-1"]["isolated"] is True
    assert obs_noop["hosts"]["db-1"]["isolated"] is False
    # Parent env1 unaffected by forks
    assert env1.step_count == 1
    assert env1.graph.get_host("db-1").isolated is False
