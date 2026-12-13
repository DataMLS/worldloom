"""Tests for worldloom.actors (WorkingHours, ActorState, Actor, Scheduler)."""

from __future__ import annotations

import pytest

from worldloom.actors import (
    Actor,
    ActorState,
    Persona,
    Scheduler,
    WorkflowStep,
    WorkingHours,
)
from worldloom.des import Environment, NHPPProcess
from worldloom.truth import TruthLog


def test_working_hours_active_and_rollover() -> None:
    wh = WorkingHours(start_hour=9.0, end_hour=17.0, active_days=(0, 1, 2, 3, 4))
    # Day 0, 08:00 -> inactive, next active at 09:00
    assert not wh.is_active(8 * 3600)
    assert wh.next_active_s(8 * 3600) == pytest.approx(9 * 3600)

    # Day 0, 10:30 -> active
    assert wh.is_active(10.5 * 3600)
    assert wh.next_active_s(10.5 * 3600) == pytest.approx(10.5 * 3600)

    # Day 4 (Friday) 18:00 -> rolls over weekend to Day 7 (Monday) 09:00
    fri_18 = (4 * 24 + 18) * 3600
    mon_09 = (7 * 24 + 9) * 3600
    assert not wh.is_active(fri_18)
    assert wh.next_active_s(fri_18) == pytest.approx(mon_09)


def test_actor_causal_workflow_and_session_enforcement() -> None:
    env = Environment(seed=11)
    truth = TruthLog()

    def login_action(actor: Actor, env: Environment, log, parent_id):
        actor.state.refresh_session(env.now_s, ttl_s=10.0)
        return {"logged_in": True}

    steps = [
        WorkflowStep(name="login", kind="auth.login", delay_s=0.0, action=login_action),
        WorkflowStep(name="query", kind="db.query", delay_s=5.0, require_session=True),
        WorkflowStep(name="late_query", kind="db.query", delay_s=20.0, require_session=True),
    ]
    actor = Actor(
        actor_id="alice",
        role="analyst",
        label="benign",
        state=ActorState(session_valid=False),
        workflow=steps,
    )

    corr_id = actor.run_workflow(env, truth, defer_working_hours=False)
    env.run(until_s=50.0)

    events = truth.query(correlation_id=corr_id)
    assert len(events) == 3
    assert [e.kind for e in events] == ["auth.login", "db.query", "auth.session_denied"]

    # Causal chain links step 3 -> step 2 -> step 1
    chain = truth.causal_chain(events[-1].event_id)
    assert [e.event_id for e in chain] == [e.event_id for e in events]


def test_scheduler_working_hours_deferral() -> None:
    env = Environment(seed=42)
    truth = TruthLog()
    wh = WorkingHours(start_hour=9.0, end_hour=17.0)

    actor = Actor(
        actor_id="bob",
        working_hours=wh,
        workflow=[WorkflowStep(name="ping", kind="http.get", delay_s=0.0)],
    )
    sched = Scheduler(env, truth)
    sched.register(actor, interval_s=3600.0, defer_working_hours=True)
    sched.schedule_all(until_s=24 * 3600.0)
    env.run(until_s=24 * 3600.0)

    assert len(truth) > 0
    for ev in truth:
        ts_s = ev.ts_ns / 1_000_000_000
        assert wh.is_active(ts_s), f"Event fired outside working hours: {ts_s / 3600:.2f}h"


def test_scheduler_with_nhpp_process() -> None:
    env = Environment(seed=7)
    truth = TruthLog()
    actor = Actor(
        actor_id="svc-bot",
        workflow=[WorkflowStep(name="req", kind="api.call", delay_s=0.0)],
    )
    sched = Scheduler(env, truth)
    sched.register(actor, process=NHPPProcess(base_rate=0.5), defer_working_hours=False)
    count = sched.schedule_all(until_s=100.0)
    env.run(until_s=100.0)
    assert count > 20
    assert len(truth) == count


def test_hybrid_markov_llm_cognitive_hook_inflection_only() -> None:
    env = Environment(seed=99)
    truth = TruthLog()
    hook_calls: list[tuple[str, dict]] = []

    def cognitive_hook(state: ActorState, event_kind: str, payload: dict) -> dict:
        hook_calls.append((event_kind, payload))
        if event_kind == "phishing_received":
            state.attributes["alert_level"] = "high"
            return {"action": "report_phishing", "confidence": 0.94}
        return {"action": "retry_later", "confidence": 0.65}

    persona = Persona(
        actor_id="carol",
        role="finance",
        label="benign",
        workflow=[
            WorkflowStep(name="check_mail", kind="mail.list", delay_s=0.0),
            WorkflowStep(
                name="open_suspicious",
                kind="phishing_received",
                delay_s=2.0,
                payload={"sender": "billing@evil.example"},
            ),
            WorkflowStep(name="read_report", kind="doc.view", delay_s=3.0),
            WorkflowStep(
                name="blocked_checkout",
                kind="waf_blocked_user",
                delay_s=4.0,
                payload={"rule_id": "WAF-403"},
            ),
        ],
        cognitive_hook=cognitive_hook,
        inflection_events={"phishing_received", "waf_blocked_user"},
    )

    corr_id = persona.run_workflow(env, truth, defer_working_hours=False)
    env.run(until_s=30.0)

    # Routine steps ('mail.list', 'doc.view') never invoked cognitive_hook
    assert [ev for ev, _ in hook_calls] == ["phishing_received", "waf_blocked_user"]

    events = truth.query(correlation_id=corr_id)
    assert [e.kind for e in events] == [
        "mail.list",
        "phishing_received",
        "doc.view",
        "waf_blocked_user",
    ]

    # Routine events have no cognitive_decision
    assert "cognitive_decision" not in events[0].payload
    assert "cognitive_decision" not in events[2].payload

    # Inflection events record the cognitive_hook decision in TruthLog
    assert events[1].payload["cognitive_decision"] == {
        "action": "report_phishing",
        "confidence": 0.94,
    }
    assert events[3].payload["cognitive_decision"] == {
        "action": "retry_later",
        "confidence": 0.65,
    }

    # Actor state records both in-place hook mutations and decision history
    assert persona.state.attributes["alert_level"] == "high"
    assert persona.state.attributes["last_cognitive_decision"] == {
        "action": "retry_later",
        "confidence": 0.65,
    }
    assert len(persona.state.attributes["cognitive_decisions"]) == 2
    assert persona.state.attributes["cognitive_decisions"][0]["event"] == "phishing_received"
