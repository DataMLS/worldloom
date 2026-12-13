"""Stateful actors, personas, causal multi-step workflows, hybrid Markov-LLM
cognitive hooks, and working-hours scheduling."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

from .des import Environment, NHPPProcess, SeededRNG
from .truth import Cause, TruthEvent, TruthLog

SECONDS_PER_HOUR: float = 3600.0
SECONDS_PER_DAY: float = 86400.0


@dataclass(frozen=True)
class WorkingHours:
    """Working-hours schedule in simulation time (day 0 = Monday by default)."""

    start_hour: float = 9.0
    end_hour: float = 17.0
    active_days: tuple[int, ...] = (0, 1, 2, 3, 4)
    tz_offset_s: int = 0

    def __post_init__(self) -> None:
        if not (0.0 <= self.start_hour < self.end_hour <= 24.0):
            raise ValueError(
                f"Expected 0 <= start_hour < end_hour <= 24, got "
                f"({self.start_hour}, {self.end_hour})"
            )
        if not self.active_days:
            raise ValueError("active_days must not be empty")

    def _local_day_and_hour(self, ts_s: float) -> tuple[int, float]:
        local_s = ts_s + self.tz_offset_s
        day_index = math.floor(local_s / SECONDS_PER_DAY)
        weekday = day_index % 7
        hour = (local_s - day_index * SECONDS_PER_DAY) / SECONDS_PER_HOUR
        return weekday, hour

    def is_active(self, ts_s: float) -> bool:
        """Return ``True`` if ``ts_s`` falls within active working hours."""
        weekday, hour = self._local_day_and_hour(ts_s)
        return weekday in self.active_days and (
            self.start_hour <= hour < self.end_hour
        )

    def next_active_s(self, ts_s: float) -> float:
        """Return ``ts_s`` if active, otherwise the next start-of-shift timestamp."""
        if self.is_active(ts_s):
            return ts_s
        local_s = ts_s + self.tz_offset_s
        day_index = math.floor(local_s / SECONDS_PER_DAY)
        hour = (local_s - day_index * SECONDS_PER_DAY) / SECONDS_PER_HOUR

        # Check later today first, then up to 7 days ahead
        for delta_days in range(0, 8):
            cand_day = day_index + delta_days
            weekday = cand_day % 7
            if weekday not in self.active_days:
                continue
            if delta_days == 0 and hour >= self.start_hour:
                continue
            target_local_s = (
                cand_day * SECONDS_PER_DAY + self.start_hour * SECONDS_PER_HOUR
            )
            return target_local_s - self.tz_offset_s
        return ts_s


@dataclass
class ActorState:
    """Persistent state for an :class:`Actor` across workflow steps."""

    session_valid: bool = True
    session_expires_s: float | None = None
    credentials_valid: bool = True
    active: bool = True
    step_index: int = 0
    attributes: dict[str, Any] = field(default_factory=dict)

    def has_valid_session(self, now_s: float) -> bool:
        if not self.session_valid or not self.credentials_valid:
            return False
        if self.session_expires_s is not None and now_s >= self.session_expires_s:
            self.session_valid = False
            return False
        return True

    def invalidate_session(self) -> None:
        self.session_valid = False

    def refresh_session(self, now_s: float, ttl_s: float | None = None) -> bool:
        if not self.credentials_valid:
            self.session_valid = False
            return False
        self.session_valid = True
        self.session_expires_s = (now_s + ttl_s) if ttl_s is not None else None
        return True


StepAction = Callable[
    ["Actor", Environment, TruthLog | None, str | None],
    dict[str, Any] | None,
]
DelayFn = Callable[[SeededRNG, ActorState], float]
CognitiveHook = Callable[
    [ActorState, str, dict[str, Any]],
    dict[str, Any] | None,
]


@dataclass
class WorkflowStep:
    """Single step in an actor's causal multi-step workflow."""

    name: str
    kind: str
    delay_s: float | DelayFn = 0.0
    payload: dict[str, Any] = field(default_factory=dict)
    action: StepAction | None = None
    require_session: bool = False
    cause_label: str | None = None


class Actor:
    """Stateful simulated actor / persona executing causal multi-step workflows."""

    def __init__(
        self,
        actor_id: str,
        *,
        role: str = "user",
        label: str = "benign",
        campaign_id: str | None = None,
        state: ActorState | None = None,
        working_hours: WorkingHours | None = None,
        workflow: Sequence[WorkflowStep] = (),
        rng: SeededRNG | None = None,
        cognitive_hook: CognitiveHook | None = None,
        inflection_events: Iterable[str] | None = None,
    ) -> None:
        self.actor_id = actor_id
        self.role = role
        self.label = label
        self.campaign_id = campaign_id
        self.state = state if state is not None else ActorState()
        self.working_hours = working_hours
        self.workflow: list[WorkflowStep] = list(workflow)
        self.rng = (
            rng
            if rng is not None
            else SeededRNG.derive(f"actor:{actor_id}", 0)
        )
        self.cognitive_hook: CognitiveHook | None = cognitive_hook
        self.inflection_events: set[str] = (
            set(inflection_events) if inflection_events is not None else set()
        )
        self._workflow_runs: int = 0

    def _compute_delay(self, step: WorkflowStep) -> float:
        if callable(step.delay_s):
            return max(0.0, float(step.delay_s(self.rng, self.state)))
        return max(0.0, float(step.delay_s))

    def run_workflow(
        self,
        env: Environment,
        truth_log: TruthLog | None = None,
        *,
        start_delay_s: float = 0.0,
        correlation_id: str | None = None,
        defer_working_hours: bool = True,
    ) -> str:
        """Schedule this actor's multi-step causal workflow on ``env``.

        Returns the ``correlation_id`` shared across all emitted events in this run.
        """
        run_num = self._workflow_runs
        self._workflow_runs += 1
        corr_id = (
            correlation_id
            if correlation_id is not None
            else f"{self.actor_id}:wf:{run_num}"
        )

        if not self.workflow:
            return corr_id

        def _schedule_step(idx: int, parent_event_id: str | None, delay_s: float) -> None:
            target_s = env.now_s + max(0.0, delay_s)
            if defer_working_hours and self.working_hours is not None:
                target_s = self.working_hours.next_active_s(target_s)
            actual_delay = max(0.0, target_s - env.now_s)
            env.schedule(actual_delay, _execute_step, idx, parent_event_id)

        def _execute_step(idx: int, parent_event_id: str | None) -> None:
            if not self.state.active:
                return
            step = self.workflow[idx]
            self.state.step_index = idx

            if step.require_session and not self.state.has_valid_session(env.now_s):
                if truth_log is not None:
                    truth_log.emit(
                        ts_ns=env.now_ns,
                        kind="auth.session_denied",
                        payload={
                            "actor_id": self.actor_id,
                            "step": step.name,
                            "reason": "invalid_session",
                        },
                        cause=Cause(
                            label=step.cause_label or self.label,
                            campaign_id=self.campaign_id,
                            actor_id=self.actor_id,
                            parent_event_id=parent_event_id,
                            correlation_id=corr_id,
                        ),
                    )
                return

            payload = dict(step.payload)
            payload.setdefault("actor_id", self.actor_id)
            payload.setdefault("role", self.role)
            payload.setdefault("step", step.name)

            if step.action is not None:
                extra = step.action(self, env, truth_log, parent_event_id)
                if extra is not None:
                    payload.update(extra)

            # Hybrid Markov-LLM inflection hook: routine steps run deterministically
            # at zero LLM cost; designated inflection events invoke cognitive_hook.
            if self.cognitive_hook is not None and self.inflection_events:
                matched_event: str | None = None
                if step.kind in self.inflection_events:
                    matched_event = step.kind
                elif step.name in self.inflection_events:
                    matched_event = step.name
                if matched_event is not None:
                    decision = self.cognitive_hook(
                        self.state, matched_event, dict(payload)
                    )
                    if decision is not None:
                        decision_copy = dict(decision)
                        payload["cognitive_decision"] = decision_copy
                        self.state.attributes["last_cognitive_decision"] = decision_copy
                        history = self.state.attributes.setdefault(
                            "cognitive_decisions", []
                        )
                        history.append(
                            {
                                "event": matched_event,
                                "step": step.name,
                                "ts_ns": env.now_ns,
                                "decision": decision_copy,
                            }
                        )

            emitted: TruthEvent | None = None
            if truth_log is not None:
                emitted = truth_log.emit(
                    ts_ns=env.now_ns,
                    kind=step.kind,
                    payload=payload,
                    cause=Cause(
                        label=step.cause_label or self.label,
                        campaign_id=self.campaign_id,
                        actor_id=self.actor_id,
                        parent_event_id=parent_event_id,
                        correlation_id=corr_id,
                    ),
                )

            next_parent = emitted.event_id if emitted is not None else parent_event_id
            if idx + 1 < len(self.workflow):
                next_delay = self._compute_delay(self.workflow[idx + 1])
                _schedule_step(idx + 1, next_parent, next_delay)

        first_delay = max(0.0, start_delay_s) + self._compute_delay(self.workflow[0])
        _schedule_step(0, None, first_delay)
        return corr_id


# Alias for Mesa / WorldLoom naming symmetry
Persona = Actor


@dataclass
class _ActorRegistration:
    actor: Actor
    process: NHPPProcess | None = None
    interval_s: float | None = None
    defer_working_hours: bool = True


class Scheduler:
    """Time-driven + working-hours-deferring actor scheduler."""

    def __init__(self, env: Environment, truth_log: TruthLog | None = None) -> None:
        self.env = env
        self.truth_log = truth_log
        self._registrations: list[_ActorRegistration] = []

    def register(
        self,
        actor: Actor,
        *,
        process: NHPPProcess | None = None,
        interval_s: float | None = None,
        defer_working_hours: bool = True,
    ) -> None:
        """Register an actor driven by either an :class:`NHPPProcess` or a
        fixed ``interval_s``."""
        if process is None and interval_s is None:
            raise ValueError("Provide either process or interval_s")
        if interval_s is not None and interval_s <= 0:
            raise ValueError(f"interval_s must be > 0, got {interval_s}")
        self._registrations.append(
            _ActorRegistration(
                actor=actor,
                process=process,
                interval_s=interval_s,
                defer_working_hours=defer_working_hours,
            )
        )

    @property
    def actors(self) -> list[Actor]:
        return [reg.actor for reg in self._registrations]

    def schedule_all(self, until_s: float) -> int:
        """Populate ``self.env`` with workflow activations across ``[now_s, until_s)``.

        Returns the total number of workflow activations scheduled.
        """
        t_start = self.env.now_s
        scheduled = 0

        for reg in self._registrations:
            actor = reg.actor
            rng = self.env.derive_rng(f"scheduler:{actor.actor_id}")

            if reg.process is not None:
                arrivals = reg.process.sample_arrivals(t_start, until_s, rng)
            else:
                assert reg.interval_s is not None
                arrivals = []
                t = t_start
                while t < until_s:
                    arrivals.append(t)
                    t += reg.interval_s

            for ts_s in arrivals:
                fire_s = ts_s
                if reg.defer_working_hours and actor.working_hours is not None:
                    fire_s = actor.working_hours.next_active_s(fire_s)
                if fire_s >= until_s:
                    continue
                delay_s = max(0.0, fire_s - self.env.now_s)
                self.env.schedule(
                    delay_s,
                    actor.run_workflow,
                    self.env,
                    self.truth_log,
                    defer_working_hours=reg.defer_working_hours,
                )
                scheduled += 1

        return scheduled
