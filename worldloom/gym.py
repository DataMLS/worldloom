"""Gymnasium-compatible RL environment over WorldLoom's DES, NetworkGraph, and
TruthLog — without requiring ``gymnasium`` as a hard dependency."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

from .des import Environment, SeededRNG
from .graph import NetworkGraph
from .truth import Cause, TruthLog


@dataclass(frozen=True)
class Action:
    """Structured agent action for :class:`WorldEnv`."""

    kind: str  # "noop", "scan", "exploit", "lateral_move", "isolate", "restore", "patch"
    target: str | None = None
    source: str | None = None
    params: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_raw(cls, raw: "Action | dict[str, Any]") -> "Action":
        if isinstance(raw, Action):
            return raw
        return cls(
            kind=str(raw.get("kind", "noop")),
            target=raw.get("target"),
            source=raw.get("source"),
            params=dict(raw.get("params", {})),
        )


OpponentPolicy = Callable[["WorldEnv", SeededRNG], Action | dict[str, Any] | None]
RewardFn = Callable[["WorldEnv", Action, bool], float]


def _default_reward(env: "WorldEnv", action: Action, success: bool) -> float:
    compromised_val = sum(
        h.value for h in env.graph.hosts.values() if h.compromised
    )
    unavailable_penalty = sum(
        0.5 * h.value
        for h in env.graph.hosts.values()
        if (not h.available or h.isolated)
    )
    if env.role == "blue":
        return -compromised_val - unavailable_penalty + (0.2 if success and action.kind in ("restore", "patch") else 0.0)
    # red role
    return compromised_val + (0.5 if success and action.kind in ("exploit", "lateral_move") else -0.1)


class WorldEnv:
    """Gymnasium-compatible simulation environment supporting counterfactual
    :meth:`fork` for MCTS, rollouts, and RL evaluation.

    Does not require ``gymnasium`` to be installed.
    """

    def __init__(
        self,
        graph: NetworkGraph,
        *,
        role: Literal["blue", "red"] = "blue",
        max_steps: int = 100,
        step_duration_s: float = 1.0,
        seed: int | str = 0,
        opponent_policy: OpponentPolicy | None = None,
        reward_fn: RewardFn | None = None,
    ) -> None:
        if role not in ("blue", "red"):
            raise ValueError(f"role must be 'blue' or 'red', got {role!r}")
        self._initial_graph = graph.clone()
        self.graph = graph.clone()
        self.role: Literal["blue", "red"] = role
        self.max_steps = max_steps
        self.step_duration_s = step_duration_s
        self.seed: int | str = seed
        self.opponent_policy = opponent_policy
        self.reward_fn = reward_fn if reward_fn is not None else _default_reward

        self.des = Environment(seed=seed)
        self.truth_log = TruthLog()
        self.rng = SeededRNG.derive("world_env", seed)
        self.step_count: int = 0
        self._last_scan: dict[str, Any] = {}

    def reset(
        self,
        *,
        seed: int | str | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Reset environment state and return ``(observation, info)``."""
        if seed is not None:
            self.seed = seed
        self.graph = self._initial_graph.clone()
        self.des = Environment(seed=self.seed)
        self.truth_log = TruthLog()
        self.rng = SeededRNG.derive("world_env", self.seed)
        self.step_count = 0
        self._last_scan = {}

        if options and "initial_compromised" in options:
            for hid in options["initial_compromised"]:
                if hid in self.graph.hosts:
                    self.graph.hosts[hid].compromised = True
                    self.graph.hosts[hid].privilege = "user"

        obs = self._build_observation()
        info = {
            "step": self.step_count,
            "truth_digest": self.truth_log.digest(),
            "compromised_hosts": self.graph.compromised_hosts(),
        }
        return obs, info

    def _apply_action(self, action: Action, actor_role: str) -> bool:
        success = False
        kind = action.kind

        if kind == "noop":
            success = True
        elif kind == "scan":
            if action.target and action.target in self.graph.hosts:
                host = self.graph.get_host(action.target)
                self._last_scan[action.target] = {
                    "available": host.available and not host.isolated,
                    "services": {
                        n: {"port": s.port, "vulnerable": s.vulnerable}
                        for n, s in host.services.items()
                    },
                    "neighbors": sorted(self.graph.neighbors(action.target)),
                }
                success = True
        elif kind == "exploit":
            if action.source and action.target:
                prob = float(action.params.get("success_prob", 0.85))
                svc = action.params.get("service")
                success = self.graph.attempt_exploit(
                    action.source,
                    action.target,
                    service_name=svc,
                    rng=self.rng,
                    success_prob=prob,
                )
        elif kind == "lateral_move":
            if action.source and action.target:
                cred_id = action.params.get("cred_id")
                success = self.graph.attempt_lateral_move(
                    action.source, action.target, cred_id=cred_id
                )
        elif kind == "isolate":
            if action.target and action.target in self.graph.hosts:
                self.graph.isolate_host(action.target)
                success = True
        elif kind == "restore":
            if action.target and action.target in self.graph.hosts:
                self.graph.restore_host(action.target)
                success = True
        elif kind == "patch":
            svc = action.params.get("service")
            if action.target and svc and action.target in self.graph.hosts:
                success = self.graph.patch_service(action.target, str(svc))

        self.truth_log.emit(
            ts_ns=self.des.now_ns,
            kind=f"action.{kind}",
            payload={
                "role": actor_role,
                "source": action.source,
                "target": action.target,
                "params": dict(action.params),
                "success": success,
            },
            cause=Cause(
                label="attack" if actor_role == "red" else "defense",
                actor_id=f"{actor_role}_agent",
            ),
        )
        return success

    def step(
        self, action: Action | dict[str, Any]
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        """Execute one environment step and return
        ``(obs, reward, terminated, truncated, info)``."""
        act = Action.from_raw(action)
        self.step_count += 1
        self.des.run(until_s=self.des.now_s + self.step_duration_s)

        agent_success = self._apply_action(act, self.role)

        opp_action_dict: dict[str, Any] | None = None
        if self.opponent_policy is not None:
            opp_role = "red" if self.role == "blue" else "blue"
            opp_raw = self.opponent_policy(self, self.rng)
            if opp_raw is not None:
                opp_act = Action.from_raw(opp_raw)
                opp_ok = self._apply_action(opp_act, opp_role)
                opp_action_dict = {
                    "kind": opp_act.kind,
                    "source": opp_act.source,
                    "target": opp_act.target,
                    "success": opp_ok,
                }

        reward = float(self.reward_fn(self, act, agent_success))

        total_hosts = len(self.graph.hosts)
        compromised_count = len(self.graph.compromised_hosts())
        terminated = bool(total_hosts > 0 and compromised_count == total_hosts)
        truncated = bool(self.step_count >= self.max_steps and not terminated)

        obs = self._build_observation()
        info = {
            "step": self.step_count,
            "action_success": agent_success,
            "opponent_action": opp_action_dict,
            "compromised_hosts": self.graph.compromised_hosts(),
            "availability_ratio": self.graph.availability_ratio(),
            "truth_digest": self.truth_log.digest(),
        }
        return obs, reward, terminated, truncated, info

    def _build_observation(self) -> dict[str, Any]:
        return {
            "step": self.step_count,
            "now_s": self.des.now_s,
            "availability_ratio": self.graph.availability_ratio(),
            "compromised_count": len(self.graph.compromised_hosts()),
            "hosts": {
                hid: {
                    "subnet": h.subnet,
                    "compromised": h.compromised,
                    "available": h.available,
                    "isolated": h.isolated,
                    "privilege": h.privilege,
                }
                for hid, h in sorted(self.graph.hosts.items())
            },
            "last_scan": copy.deepcopy(self._last_scan),
        }

    def fork(self, branch_seed: int | str | None = None) -> "WorldEnv":
        """Create an independent counterfactual branch of this environment."""
        branch = object.__new__(WorldEnv)
        branch._initial_graph = self._initial_graph.clone()
        branch.graph = self.graph.clone()
        branch.role = self.role
        branch.max_steps = self.max_steps
        branch.step_duration_s = self.step_duration_s
        branch.seed = (
            f"{self.seed}:fork:{branch_seed}"
            if branch_seed is not None
            else self.seed
        )
        branch.opponent_policy = self.opponent_policy
        branch.reward_fn = self.reward_fn
        branch.des = self.des.fork(branch_seed=branch_seed)
        branch.truth_log = self.truth_log.clone()
        branch.rng = (
            SeededRNG.derive("world_env", branch.seed)
            if branch_seed is not None
            else self.rng.clone()
        )
        branch.step_count = self.step_count
        branch._last_scan = copy.deepcopy(self._last_scan)
        return branch
